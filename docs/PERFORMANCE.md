# Performance

All numbers on this page were measured on one NVIDIA A100 80GB PCIe (driver 580.95.05, CUDA 12.9) with
Qwen3.8 Flash Next UD-IQ4_XS. Generated tokens are counted; prompt, cached and discarded tokens never are.
The raw records are in `results/`; `scripts/run_benchmarks.sh` reproduces them and `scripts/plot_results.py`
draws the figures.

**The 400 tok/s target is not reached.** The best sustained figures are in the README; this page explains where
the time goes.

## The card throttles

Under sustained load this card reaches 84-85 C in about a minute; NVML then reports a clock throttle reason and
the SM clock falls from 1410 MHz to 900-1150 MHz. The same benchmark is 15-25% slower on the hot card. Every
record therefore carries `gpu_temp_max_c`, `gpu_sm_clock_min_mhz` and `gpu_throttled_fraction`, and the scaling
runs wait for the GPU to cool to 68 C before each measurement (`--cool 68`). Numbers taken on a cool card are
labelled as such; the sustained run is several minutes at 64 agents with no pause.

Earlier records in this repository (`results/scaling_split_*.jsonl`, `*_sustained.jsonl`) were taken without
that control and mix both states; they are kept for the record and not used for the figures.

## Where a decode step goes

`nsys` with `--cuda-graph-trace=node`, steady decode, per step (one token for every agent):

| Kernel | 32 agents, ms | 64 agents, ms | What it is |
|---|---:|---:|---|
| `mul_mat_q` IQ3_S, expert path | 23.2 | 33.8 | MoE expert matrices |
| `mul_mat_q` IQ4_NL, expert path | 17.6 | 31.9 | MoE expert matrices |
| `mul_mat_vec_q` Q8_0 | 8.3 | 16.3 | once per linear-attention layer |
| `mul_mat_q` Q8_0 and its stream-k fix-up | 11.3 | 15.3 | about 400 small matmuls per step |
| `get_rows` (float) | 6.7 | 12.7 | expert selection, embeddings |
| `gated_delta_net` | 4.2 | 8.0 | recurrent layers |
| broadcast binary ops | 3.3 | 4.5 | about 900 launches per step |
| everything else | 18.8 | 28.1 | |
| **all kernels** | **93.4** | **150.6** | |

(Profiles were taken with the tile-width patch active and without temperature control, so the absolute times
include some throttling; the proportions are what matters here.) The quantised matmuls of the MoE experts are
44% of the kernel time at 32 agents. Each token selects 10 of 512 experts in
each of 48 layers; at 32 agents almost every (expert, token) pair is a different expert, so the work is
dominated by decoding the weights of an expert for a single column.

**Estimate, not a measurement:** assuming three 2560x640 matrices per expert at about 4.25 bits per weight, an
expert occupies about 2.6 MB, so 32 tokens touching distinct experts read about 40 GB of weights per step. At the card's memory bandwidth that is a floor
of roughly 20-27 ms per step for the expert path, against 41 ms measured. The remaining headroom in this kernel
is therefore below 2x, and it shrinks as more agents share experts.

## Changes made, with their measured effect

See the README for the before/after numbers of each.

1. **Batch order.** With per-sequence KV the backend evaluates one run of consecutive sequence ids per forward
   pass. Sorting the batch by sequence id took 2 agents from 41 to 83 tok/s.
2. **Non-blocking control path.** Creating 32 agents took 9.3 s when each call waited for a step boundary;
   commands are now queued (1.3 ms).
3. **Expert tile width** (`patches/0001`). The quantised matmul picked its tile width from the number of tokens
   in the batch (32 columns at 32 agents) although an expert sees one or two; the patch caps it at 8.
4. **Parallel sampling.** The per-agent scan of 248,320 logits ran one agent after the other on the scheduler
   thread; it now runs on up to 8 threads.
5. **Sequence id layout.** Contexts take ids from the bottom and parked snapshots from the top; a gap that
   persists (an agent waiting for a tool or a subagent) is closed by moving one sequence, which is a GPU copy.

## What was tried or considered and not done

- **Unified KV with shared cells.** It would make forks free of copies, but it is incorrect for this model
  (see [CORRECTNESS.md](CORRECTNESS.md)).
- **Expanding hot experts to fp16.** The weights already use 60 of 80 GiB; there is no room.
- **CUDA graphs.** Already used by the backend for the steady decode; the profile above is of graph replays.
- **Rewriting kernels.** Not done: the profile says the expert path is within about 2x of its bandwidth floor,
  so a rewrite could not by itself close the gap to 400.
