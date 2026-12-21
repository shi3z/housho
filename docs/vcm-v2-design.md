# Virtual context memory, version 2: three tiers and rotation

Status on 2026-12-21: **implemented on branch `vcm2` and compiled; not run on the GPU yet.** The GPU is occupied by
the registered agent runs, whose binaries (`build-ledger`, `build-btf`) are built from `main` and are not touched by
this branch. Every statement below about behaviour is what the code is written to do; section 6 lists what is to be
measured and section 7 what is known to be missing. No number in this document is a measurement of version 2.

Why: [prefill-amplification.md](prefill-amplification.md). In the 65K load test with 16 contexts, 59 prompt tokens
were evaluated per generated token. None of them was caused by a page leaving the GPU; the load itself rebuilt each
context at its length limit, and the scheduler gave 95 % of GPU time to steps carrying a prompt chunk. Version 2
therefore separates the two limits and gives the scheduler a policy for the case "more contexts than GPU memory".

## 1. Two limits, kept apart

| | logical context length | physical memory |
|---|---|---|
| what it is | positions the model may attend to in one sequence (`--ctx-per-seq`) | GPU pages for positional rows, GPU buffers for recurrent state |
| who acts on it | the agent runtime: compaction, which evaluates a shorter context | the tiers and the scheduler: pages and state move; nothing is evaluated |
| cost | prompt tokens (class "rebuild after compaction") | bytes over PCIe or to the SSD, and waiting |

Rule of version 2: a shortage of physical memory never shortens a context and never causes a token to be evaluated
again. A context that has no room on the GPU waits with everything it has, on a lower tier. One exception remains in
the code and is listed in section 7 (parked prefix snapshots).

## 2. Tiers

| tier | holds | unit | transfer |
|---|---|---|---|
| GPU | pages of the contexts in the running set; recurrent state buffers | page of 64 positions, 1,769,472 bytes | — |
| pinned host memory (`HOUSHO_KV_HOST_GIB`) | pages of waiting contexts; their recurrent state | same page | `cudaMemcpyAsync` on a transfer stream; completion by CUDA events |
| SSD file (`HOUSHO_KV_DISK_GIB`, `HOUSHO_KV_DISK_PATH`) | host pages that have been on the host longest, when host memory is full | same page | `pwrite` / `pread` with `O_DIRECT` from / to the pinned buffer |

* A page moves GPU → host when its sequence is evicted (asynchronously), host → file when the host tier is full
  (oldest host page first, by the time it arrived), file → host → GPU when its sequence is restored.
* A page that returns to the GPU keeps its host copy or its file copy while it is unchanged (full pages never
  change), so evicting it again costs no copy. Under host pressure such duplicate host copies are given up first.
* The file is unlinked right after it is opened: it is scratch space of one process, not a persistent store.
* Ownership during transfers is unchanged from the P0 work ([vcm-memory-pressure-p0.md](vcm-memory-pressure-p0.md)):
  a page in transfer is neither freed, reallocated nor read by a step before its event has completed.
* The file is reserved in full when it is opened, so a full disk is an error at start, not during an eviction.
* File I/O is synchronous on the scheduler thread in this version, and a read from the file first waits for the
  transfer stream; "without waiting" in section 4 holds for contexts whose pages are in host memory. Its duration is measured (`disk_write_s`,
  `disk_read_s`); moving it to a worker thread is justified only if that measurement says so.

## 3. What a waiting context consists of

A context is resumed from four things, and they are only ever moved or kept together, never rebuilt:

| part | where it lives | when the context waits |
|---|---|---|
| positional rows (K, V, sparse index) | page table of the sequence slot | pages on host or file; the table keeps their identity |
| recurrent state of the 36 gated-delta-net layers | one buffer per slot | copied to pinned host memory with the eviction; **host only, no file tier** |
| position (`n_past`, attention window) | engine slot and scheduler context | untouched |
| sampler state (generator, pending sampled token, forced-token index) | scheduler context and job, host memory | untouched |

They are consistent by construction: the scheduler is the only writer, it changes all four in one step, and a
context that waits takes part in no step. There is no partial restore: a context joins a step only when all its
pages and its state are on the GPU (or their copies are awaited by that step). Recurrent state is never taken from
another prefix; it belongs to the slot whose exact history produced it.

Not provided: surviving a process restart. The file tier extends memory, it is not a checkpoint store.

## 4. Scheduler: a running set that rotates

Before (and still the default, `rotate_quantum_s = 0`): every admitted context is in every step. When they do not
all fit, the step sets the largest one aside until some other context ends its turn; who waits and for how long is
not bounded, and the engine evicts by least recent use inside the step, where the copy stalls the step.

With a quantum (`rotate_quantum_tokens`: generated tokens since the context got its place; or `rotate_quantum_s`:
seconds; server and bench options, off by default so that existing experiments are unchanged):

* **Seated** contexts take part in steps. A context arriving with a job is seated if it fits beside the seated ones
  (`Engine::kv_fits`, with the room its turn will need), otherwise it is **parked** at the tail of a queue.
* The seated set runs undisturbed for a quantum. Then, if somebody is parked, the context seated longest leaves —
  and only as many as the head of the queue needs. The others keep generating; nobody is swapped every step.
* Leaving: `Engine::evict` starts the copies to the host; they run on the transfer stream beside the next steps.
* Entering: the scheduler asks `Engine::prefetch_if_free` each step. It starts the copies back as soon as the
  outgoing pages have freed enough room, without evicting anybody and without waiting; the context joins one step
  later. If that has not happened after 2 s it joins anyway and the step waits for its pages (counted as
  `seats_blocking`).
* A context whose turn ends gives up its seat; its next turn queues again. A seated context that the step had to
  set aside because the set outgrew the GPU is parked and evicted instead of waiting for a turn to end.
* Fairness: the queue is first come, first served by the time of parking. Bound: a parked context is served even
  if no seated context has finished its quantum once it has waited `rotate_max_wait_s` (default four quanta).
  With W contexts ahead in the queue the wait is about W quanta at most; the longest wait that occurred is
  reported (`park_wait_max_s`), so the bound is checked, not assumed.

Thrashing is what this replaces: movement per unit of useful work is reported (GiB moved per 1,000 generated
tokens, evictions and restores per 100 steps) and compared with and without rotation on the same cells.

## 5. Measurement added in the engine

| field (`Engine::transfer_report`) | meaning | how |
|---|---|---|
| `xfer_s`, `xfer_batches` | time the transfer stream spent copying | CUDA events before and after each batch on the transfer stream, `cudaEventElapsedTime` |
| `compute_stall_s`, `compute_stalls` | time the compute stream stood still for a transfer | events on the compute stream around `cudaStreamWaitEvent` |
| `host_wait_s`, `host_waits` | time the scheduler thread blocked on a transfer event | wall clock around `cudaEventSynchronize` |
| `bytes_to_host`, `bytes_to_gpu`, state bytes | PCIe volume | counted per copy |
| `bytes_to_disk`, `bytes_from_disk`, `disk_write_s`, `disk_read_s` | file tier volume and time | wall clock around the I/O |

Derived in the bench: PCIe bandwidth = bytes / `xfer_s`; overlap share = 1 − (stall + host wait) / `xfer_s`, the
part of transfer time during which the GPU went on computing; transfer wait share = (stall + host wait) / wall time.

## 6. Tests and load matrix (`scripts/vcm_matrix.sh`)

Short phase, queued after the verification of `build-btf`. Each stage runs only if the one before it passed, and
inside a stage the number of contexts only goes up: the first cell that fails (exit status, error, timeout) ends the
stage and is investigated before anything larger runs.

1. `check`. Randomized stress against an engine that never evicts, bitwise logits and bookkeeping invariants
   after every operation: host tier; file tier; **host memory for one context and a file for half of the slots**
   (both lower tiers run full; four seeds, one with a GPU pool for two contexts); the same tight configuration
   under `compute-sanitizer --tool memcheck`. Tier check at 8K and 32K, partial restore. `vcm_disk_check`: a
   context that went GPU → host → file → host → GPU (pages) and GPU → host → GPU (recurrent state) continues a
   sampled generation with the same tokens (sampler state) and bit-identical logits (KV, recurrent state), and
   evaluates no prompt token for it. A hang shows as a timeout.
2. `tight`. Scheduler-level load, 12 contexts × 32K with a 3 GiB pool, 2 GiB of host memory and the rest on the
   file, invariants checked after every operation: without rotation, with rotation, with compaction.
3. `steady`. 4, 8, 16, 32, 64, 128 contexts × 8K, 32K, 64K, 120 s each, no rotation, no compaction: every prompt
   token is new tool output, so the cost of eviction and restore is undiluted.
4. `rotate`. The overflowing cells (16, 32, 64, 128 × 64K; 64 × 32K) with a quantum of 16, 64 and 256 generated
   tokens, against their `steady` cells: total generation rate, bytes moved, longest wait, spread over agents.
5. `rebuild`. Two cells with compaction at the context limit.

Kept apart in every cell: initial prompt (its own timed phase), prompt tokens after compaction (own class), steady
generation, PCIe transfer time (CUDA events on the transfer stream; file I/O is excluded from it), file write and
read time (wall clock around the I/O), and the end-to-end wall time of the cell, which includes all of them.

Each cell reports: generated tok/s in total and per agent (mean, min, max, agents without a token), prompt tokens
by class (tool output, rebuild after compaction, rebuild after eviction, other), evictions and restores, PCIe
bandwidth, overlap share, GPU idle share, VRAM, available host memory, temperature, clock, throttled samples,
movement per useful work, memory waits, parks, rotations, longest wait. Every cell starts at or below 70 °C (wait of
at most 3 min) and records whether the GPU was throttling, so that cells are not compared across thermal states
unknowingly. Failed and timed-out cells keep their output and exit status.

Long phase, after the short phase has been read: one overflowing cell for hours (`long`), with the same report.

How the setup avoids hours of prompt evaluation: one context is evaluated and timed; each agent gets a fork whose
pages are copied on the GPU (`Engine::privatize`), so all contexts are physically independent. The initial prompt
cost of N agents is reported as N × the measured one and labelled derived.

## 7. Not done

* Nothing here has run on the GPU. Compilation and one independent read of the diff are the only checks so far.
  That read found defects that would have lost page data (a page being copied out could lose its host page to the
  next one when host memory was full) and stopped the scheduler (a rotation that emptied the running set); they
  are fixed in the code, and the fixes are equally unexecuted.
* Parked prefix snapshots: with a host tier their pages leave the GPU like those of any sequence that is not in
  the step, and they are dropped only when no tier has room left. Without a host tier (the configuration of the
  registered agent runs) they are dropped when the pool is short, and a later request evaluates that prefix again.
  The agent runs so far recorded no such drop caused by memory.
* Recurrent state has no file tier. Its host copies are pinned memory per slot.
* File I/O is synchronous.
* `housho-serve --rotate-quantum <s>` and `--rotate-max-wait <s>` exist but no agent run has used them.
* The agent result now splits the prompt tokens of compactions by trigger (`compact_evaluated_stall`,
  `compactions_stall`; the rest is the context budget). Runs made before this change have the event counts only.
* No agent run uses the host tier; the registered comparisons keep their configuration.
