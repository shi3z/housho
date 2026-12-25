# Architecture

One process, one model instance, one scheduler thread that owns the GPU context.

The model is chosen by the GGUF file (`general.architecture`): the default since 2026-12-25 is Muse Glimmer 1.5 30B
(`MuseGpu`), the earlier Qwen hybrid (`QwenGpu`) is selected by naming its file
([default-model-switch.md](default-model-switch.md)). What follows describes the layers above the `GpuModel`
interface, which are the same for both; the native engine below it is described in
[engine-optimizations.md](engine-optimizations.md).

```
 agents (threads)        Runtime: tools, sandbox, subagents, compaction
        |  generate(ctx, tokens)            | write / search / read
        v                                   v
 Scheduler  <- command queue        MemoryStore (segment log on NVMe + index in RAM)
   logical contexts, forks, prefix snapshots, continuous batching
        |  decode(batch)
        v
 Engine: model weights (loaded once) + one backend context with N sequences
```

## Engine (`src/inference`)

Wraps the backend: one model, one context with `n_seq_max` sequences. It exposes batched decode, logits, and
sequence copy/remove. It knows nothing about agents.

## Scheduler (`src/scheduler`)

- **Logical contexts.** An agent holds a `CtxId`. A context is a chain of reference-counted token spans; a
  fork shares the parent's spans and copies the backend sequence, so creating a child evaluates nothing.
- **Prefix snapshots.** A request may name a prefix length to keep (`cache_prefix`). When the prefill reaches
  that position the sequence is parked as a snapshot (hash of model-specific token ids, verified token by
  token on lookup). Later requests whose prompt starts with the same tokens start from a copy. Snapshots are
  evicted least-recently-used, and first when a decode runs out of KV space.
- **Continuous batching.** Each step takes every decoding context (one token each) and fills the rest of the
  batch with prefill chunks, shared equally between prefilling contexts. Contexts join and leave between
  steps; nothing waits for a batch to "finish". Commands (create, release, generate, cancel, resume) are queued
  and applied at step boundaries, so callers never block the GPU loop.
- **Sampling.** Logits come back to the host once per step; the per-agent scans of the vocabulary run on a few
  threads.
- **Fairness.** Decoding contexts always advance one token per step, so no agent starves another; prefill is
  bounded per step (`prefill_chunk`, `prefill_max`) so that a long prompt cannot stall running decoders.

## Agent runtime (`src/agent`)

Agents are threads that call the scheduler. A turn is: render new messages in the model's chat format, generate,
parse `<tool_call>` blocks, run tools, feed the results back. Tools are native C++ functions:

| Group | Tools |
|---|---|
| Files | `read_file`, `write_file`, `edit_file`, `list_dir` (confined to the workspace) |
| Execution | `run` (Docker container without network, workspace as the only mount) |
| Memory | `mem_search`, `mem_read`, `mem_prev`, `mem_next`, `mem_trace`, `mem_pin`, `mem_release`, `mem_write` |
| Agents | `delegate` (spawn and wait), `spawn_agent`, `join_agent`; `Runtime::send` for messages, `cancel` |
| Working memory | `set_notes` |

Subagents use the same scheduler, memory and tools. A subagent starts either from the shared system-prefix
snapshot plus a brief that points at the parent's timeline address, or as a fork of the parent's context
(`fork_parent`). It inherits the parent's pins (`MEM_FORK`).

**Bounded context.** When an agent's context passes `context_budget` tokens it starts a new one: system prefix
(snapshot hit), objective, notes, pinned segments in full, and the most recent turns. Everything older stays in
the memory store and is reachable by address.

## Persistent virtual context (`src/memory`)

An append-only log of segments on disk. Each segment has a stable address, a kind (user, assistant, tool call,
tool result, plan, decision, file change, error, test result, agent message, note), the writing agent, a
timestamp, a cause (what it answers) and links to its neighbours in that agent's timeline. RAM holds offsets and
an inverted index; text is read from disk on demand.

Retrieval is a loop the model drives, not one retrieve-and-stuff step: search returns addresses with snippets,
the agent reads a hit, walks backwards or forwards, follows the causal trace, and searches again with what it
found.

## Engramer (`AddressPredictor` in `src/agent`)

Optional, per agent (`AgentConfig::engramer`). It learns which addresses were read after which search terms and
bigrams, and adds "addresses read after similar searches" to later search results. The companion experiment
(`shi3z/engrammer`, and the Qwen Virtual Context study that preceded this project) found that injecting logit
residuals answers stored questions but does not generalise to unseen or multi-hop questions, so HOUSHO uses
the Engramer idea only as an address hint and never as an answer source.

## What is deliberately not here

- No second process, no HTTP hop between agents and the model.
- No shared mutable KV between diverged sequences (see [CORRECTNESS.md](CORRECTNESS.md)).
- No rewritten GPU kernels: the backend's kernels are used; the single change is a tile-width cap.
