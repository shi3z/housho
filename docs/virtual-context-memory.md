# Virtual context memory: positional pages on two tiers

A context's inference state is: attention K/V rows and indexer keys (positional pages, 27 KiB per position), the
recurrent delta-net state (58.6 MiB per sequence, float16), the token window of the per-layer embedding, and the
sampler's generator. The recurrent state already moved between the GPU and pinned host memory
([native-memory-and-agents.md](native-memory-and-agents.md)); the positional pages now do too
(`src/native/cuda/kv.cu`, off unless `HOUSHO_KV_HOST_GIB` is set).

> **2026-12-20.** Under memory pressure through the scheduler this failed (an illegal memory access with the host
> tier, an endless wait without it). The page manager now has explicit page states, an all-or-nothing restore and
> an exact admission of every step, and the scheduler commits memory to a prompt before it starts it. Causes,
> changes and the tests are in [vcm-memory-pressure-p0.md](vcm-memory-pressure-p0.md); where the description
> below differs from that document, that document is current.

## What is implemented

* **Pages with reference counts on two tiers.** A page lives on the GPU, in pinned host memory, or both. Forks
  share pages (copy on write for the page being written). `evict(slot)` copies to the host only the pages that no
  resident sequence still uses, so a shared prefix is transferred once however many sequences share it; a full page
  is immutable and keeps its host copy, so evicting it a second time transfers nothing.
* **Transfers beside inference.** Copies run on a separate non-blocking stream. A copy to the host waits for the
  kernels that wrote the page; the GPU page is reused only after the copy has completed; a copy to the GPU waits for
  kernels that may still read the page's previous content; and the compute stream waits for the copy only when a
  step actually uses the sequence. No sequence can be decoded from a page that is still arriving.
* **Eviction by pressure.** When the GPU pool is empty, allocating a page evicts the least recently used sequence
  that is not part of the current step. The step's room check counts pages that eviction could free and subtracts
  the pages of the step's own sequences that must come back.
* **Prefetch.** When a job arrives for a context (a tool has returned), the scheduler starts bringing its pages
  and recurrent state back at once, beside the running steps.
* The indexer keys are a plane of the same page, the embedding window and sampler state are host data of the
  sequence: all of it moves, or stays, together. A recurrent state is only ever that sequence's own state at that
  exact position; nothing here reuses state across different prefixes.

Not implemented: transferring only the blocks QSA selects (the indexer keys would have to stay on the GPU while K/V
move; selection happens per token inside a step, so a fault would have to interrupt the step), and prefetch by
access history. A page shared with an evicted parent can stay on the GPU after the child copies it on write until
the parent returns (one page per fork).

## Restoring against evaluating the prompt again (`tests/native_kv_tier_check.cpp`)

One context of L tokens; evict (pages and recurrent state), restore, continue; the logits of the continuation are
compared bitwise with those of an undisturbed fork, after an explicit evict/restore and after an eviction forced
by a second context in a pool that cannot hold both.

| Context | Pages moved (MiB) | Evict, first (ms) | Evict again (ms) | Restore (ms) | Prompt evaluation (s) | tok/s | Evaluation / restore | Decode after restore (ms/step) | Logit checks identical |
|---|---|---|---|---|---|---|---|---|---|
| 4,096 | 108.0 | 102.5 | 3.4 | 9.4 | 4.82 | 851 | 514x | 41.6 | 2 of 2 |
| 8,192 | 216.0 | 104.3 | 3.4 | 15.6 | 10.07 | 814 | 644x | 41.8 | 2 of 2 |
| 16,384 | 432.0 | 116.9 | 84.4 | 28.1 | 21.11 | 776 | 752x | 42.0 | 2 of 2 |
| 32,768 | 864.0 | 203.8 | 83.7 | 52.9 | 45.41 | 722 | 858x | 42.5 | 2 of 2 |
| 65,536 | 1728.0 | 369.9 | 83.1 | 102.3 | 111.96 | 585 | 1094x | 44.4 | 2 of 2 |

* The first eviction includes allocating pinned host memory (about 100 ms per 432 MiB chunk). Evicting again,
  with valid host copies, transfers one page and the recurrent state and took 3 to 84 ms (the 84 ms cases include a
  new pinned allocation for the state; not broken down further).
* Restoring moves the pages plus the 58.6 MiB recurrent state over PCIe at roughly 17 GiB/s.
* Decoding costs the same per step at 4,096 and at 65,536 positions (the attention is sparse: a token attends at
  most 2,048 positions plus a tail block). **A long context is not slower to continue; it is only expensive to
  evaluate again.**
* All comparisons are bitwise identical.

Consequence for the agent runtime: dropping and rebuilding a context of 8,000 tokens costs 10 s of GPU time;
keeping it and moving it out of the way costs 16 ms. Compaction is therefore the wrong tool for making room, and
is kept for the one thing it is needed for: a context that reaches the per-sequence limit.
