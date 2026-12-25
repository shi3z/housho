# Kernel switches under agent load: protocol (registered 2026-12-23, before any run)

Question: what the kernel switches of the branch `speed` (saved configuration `speed-switches-20261223`) change when
agents run real tasks, as opposed to pure decoding.

- **Binary**: `housho-serve` of `speed-switches-20261223` for both arms; the only difference is the environment
  (`HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4 HOUSHO_ROUTER_NT=auto HOUSHO_MOE_GROUP_SCAN=1` or none). It is not the
  evaluation binary: these runs are not pooled with any other comparison. No CUDA graph: the engine's graph path is
  measured separately and is not part of this comparison.
- **Tasks**: the eight pilot tasks (tuning tasks). 8 sessions: each once. 16 and 32 sessions: each two and four
  times. 1 session: the first two tasks in sequence. Mode D, thinking budget 512, 20,000 generated tokens per task,
  official task limits and verifier unchanged.
- **Order**: per level, default then switches; levels 8, 16, 32, 1. A level starts below 70 °C. The share of time
  with a thermal limit is reported per run and a pair with different shares is not compared on speed.
- **Reported per run**: generated tok/s over the run, mean and maximum number of sequences decoding per step,
  prompt evaluation time, GPU idle share, time sessions spend waiting for tools, solved, solved per GPU-hour.
  Pure-decode tok/s comes from the profiler runs and is listed beside these, never in their place.
- **What it can show**: agent trajectories are not reproducible across runs, so solved counts of one pair say
  nothing about the switches (they do not change logits). The comparison is of throughput per unit of GPU time at
  comparable load; a difference smaller than the difference between repeated runs of one arm is reported as not
  resolved.
