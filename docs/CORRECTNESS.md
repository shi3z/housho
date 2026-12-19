# Correctness

Every reuse path is compared with a clean context that evaluates the same tokens from nothing. The checks use
teacher forcing (the same continuation is fed to both sides) and compare the top-64 logits at 40 positions.

## What is exact

With identical batch boundaries on both sides, reuse is bit-identical (max |dlogit| = 0.0000):

- a child after `fork` against a clean context with the same tokens;
- the parent after its child diverged;
- a grandchild after its ancestors were released;
- a prompt served from a parked prefix snapshot against the uncached run;
- a prompt with a different prefix is not served from the snapshot.

## What is not exact, and why that is not HOUSHO's doing

The backend's results depend on where a batch is cut. One sequence, alone on the GPU, prefilled in chunks of
different size (`tests/probe_noise.cpp`):

| Prompt | Chunking | mean abs dlogit | max |
|---|---|---:|---:|
| 26 tokens | 64 or larger | 0 | 0 |
| 26 tokens | 7, 1 | 0.13 | ~1.0 |
| 1,032 tokens | 300, 64, 7, 1 | 0.18-0.27 | 0.78-1.19 |

Sequences that decode in the same batch therefore differ from their solo run by the same order (measured mean
0.11-0.31, at most one top-1 change in 40 positions). The tests bound this against the measured floor instead of
pretending it is zero, and add a functional check: 12 forks asked 12 different questions at once produce
exactly the same text as when each runs alone.

## Unified KV is wrong for this model

`kv_unified=1` puts all sequences in one KV buffer, and `seq_cp` then shares cells by reference: this is the
reference-counted, copy-on-write KV page sharing the design asks for. For Qwen3.8 Flash Next it gives wrong
results as soon as two sequences diverge: the block-sparse attention builds its block table by position within
a stream (`llama_memory_hybrid_idx_context::set_input_qsa`, `cur_blk_cells[b*r + (p % r)] = j`), so two
sequences holding different tokens at the same positions overwrite each other's entries. Measured: mean
|dlogit| 0.72, max 6.1, 3 of 40 top-1 tokens changed, and a parent is no longer identical after its child
diverges.

HOUSHO therefore uses one stream per sequence. A fork copies the parent's stream on the GPU and evaluates no
tokens; the scheduler keeps reference counts on the logical token history (shared spans, copy-on-write), not on
KV cells. Mutable KV is never shared between diverged sequences.

## Recurrent state

36 of the 48 layers are gated-delta-net layers with a recurrent state per sequence, and the n-gram embedding
keeps a per-sequence history. These are not attention pages and are never treated as such: they are copied
with the sequence on fork and restored with a snapshot. A snapshot can only be taken at the exact position a
sequence was evaluated to, so a prefix snapshot is parked at the moment the prefill crosses the requested
boundary.

## Kernel change

`patches/0001-...` changes only the tile width (how many columns one CUDA block computes) of the quantised
matmul on the expert path. The arithmetic per output element is unchanged; with `HOUSHO_MMQ_ID_J=8` the whole
suite passes with the same exact/noise split as on the stock backend.

## Memory and agents

`tests/test_memory.cpp` (no GPU): addresses stay valid across reopen, a torn tail from an interrupted append is
cut off without losing earlier segments, causal traces and timelines are walked correctly.

`tests/test_agent.cpp` (with the model): a value written by one agent is found by another through search; a
fact that is no longer in the active context after 13 compactions is recovered from memory; six agents run in
the same batch and write their own files; a delegated result is merged; cancel stops a generation; paths
outside the workspace are refused and the sandbox has no network.

An Engramer address hint is only ever shown as "addresses read after similar searches before": the agent has to
read the segment, the hint itself carries no content.
