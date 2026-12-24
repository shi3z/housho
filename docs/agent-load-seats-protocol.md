# Real agent load on 32 state seats with 32 – 256 logical agents (registered 2026-12-24, before any run)

Question: 8 agents keep only 4.97 rows decoding per step and leave the GPU idle 21 % of the time (measured,
`load_default_p8`). With state seats (VCM3) the number of logical agents is no longer bound by the 32 physical
recurrent states. Does running other agents while some wait for tools fill the 32 seats, and what does it cost?

## Setup

* Server: `housho-serve` of branch `vcm3-speed` (state seats + kernel switches), started only after
  `scripts/vcm3_fast.sh` has shown identity of that binary against its reference at 64 / 128 / 256 agents.
  Switches on: `HOUSHO_Q8_NB=auto HOUSHO_GDN_DIRECT=4 HOUSHO_ROUTER_NT=auto HOUSHO_MOE_GROUP_SCAN=1
  HOUSHO_IDX_BUCKET=64 HOUSHO_STREAM=1`; `HOUSHO_STATE_SEATS=32`; KV pool 10 GiB on the GPU, 24 GiB on the host.
  The step graph (`HOUSHO_GRAPH=1`) is a separate condition (`TAG=_graph EXTRA_ENV=HOUSHO_GRAPH=1`), run at the
  levels that completed without it, and only if the graph passed in `vcm3_fast.sh`.
* Tasks: five pilot tasks with 1 CPU and 2 GB each (`large-scale-text-editing`, `mailman`, `dna-assembly`,
  `custom-memory-heap-crash`, `fix-ocaml-gc`); the three heavy ones (two QEMU tasks, one with 4 CPUs / 8 GB) are left
  out because 256 of them do not fit a 24-core, 125 GB host. Each task is attempted k times with k = ceil(N / 5).
  Mode D, `think_budget` 512, `token_budget` 20,000; official time limits and verifiers unchanged.
* Levels: N = 32, 64, 128, 256 concurrent agents, in that order.

Because the task mix differs from the 8-task runs, solved counts of this series are compared only within the series.

## Stop rules

A level starts only if the previous one ended with final statistics from the server, without a server error
(decode failure, id or state-buffer exhaustion, abort), and with the host above 8 GB available memory and 40 GB
free disk at all times. On a stop the cause is looked for before anything larger runs.

## Reported per level

Generated tokens/s over wall time and while the GPU is busy; effective tokens/s (without discarded tokens); mean and
distribution of decoding rows per step; GPU idle share; prefill by kind and rebuild share; state and KV bytes moved,
evictions, reloads; wait distribution (park wait, first token) as far as the server reports it; solved, solved per
GPU-hour and per kWh, missing scores as missing; host load (load average, available memory, containers), tool
execution time per call compared with the 8-agent run (CPU contention of the host lengthens tool waits and is a
property of this machine, not of the engine); VRAM and host RAM peak; temperature, clock, power, throttle share.

Tokens/s of agents that end by the task time limit while waiting are part of the measurement. One run per level:
differences between levels are described, not ranked.

## Host limit found before the series (2026-12-24)

In `load_default_p32` 5 of 32 trials failed before the agent started: "all predefined address pools have been fully
subnetted". Harbor creates one Docker network per trial and the daemon's default pools hold about 30. Levels above 32
agents need `default-address-pools` in the daemon configuration (root, daemon restart). Until then the series runs
the 32-agent level only; the script stops after a level in which a trial had no network, and such trials are
reported as not run, neither solved nor failed.
