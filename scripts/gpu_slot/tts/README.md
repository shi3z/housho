# GPU slots for the test-time scaling evaluation (`tts-eval`)

Not queued by the author of this branch: the integration agent runs them. Protocol (registered before any run):
`docs/test-time-scaling-protocol.md`; design: `docs/test-time-scaling.md`. **Results are development measurements,
never official scores.**

One slot = one batch of tasks under one arm:

    scripts/gpu_slot/tts/e01_B.sh                 # = run_slot.sh e01_B B <4 tasks> 4
    DRY=1 scripts/gpu_slot/tts/e01_B.sh           # CPU dry run: every check below, no GPU, no server, no container
    BIN=<dir with housho-serve of this branch> KV_GIB=48 scripts/gpu_slot/tts/e01_B.sh

`ORDER.txt` is the order (development first; inside a batch the arms rotate). `gen_slots.py` wrote the scripts and
the order from `benchmarks/terminal_bench/tts_sets.json`; stage 2 and repeats are command lines of `run_slot.sh`.

| | |
|---|---|
| Arms | `A` one agent; `B` 4 attempts + verification; `Bself` 4 attempts, selection without verification (development only); `C` solver / verifier; `D` strategy switch; `A16` one agent per task, 16 tasks at once |
| Before the load | waits until the GPU is at 68 C or below (10 s steps, at most 40 minutes; otherwise exit 7 and nothing ran) |
| During the load | GPU temperature, clock, power, utilisation, memory every 10 s -> `<out>/tts_<id>_gpu.csv`; host load, idle CPU, free memory, containers every 28 s -> `tts_<id>_hostload.txt`; `/v1/stats` every 30 s |
| Length | budget per task `TTS_WALL_S` (3,600 s) + at most 1,500 s for environment set-up and the official verification: hard stop after 5,100 s (0.18 x the official task limit of 28,800 s). Image builds are inside this; build the images of a batch beforehand if they are not cached |
| Concurrency | tasks at once x attempts: 4, 16 (B), 16 (A16). More than 16 is refused |
| Server | one `housho-serve` per slot, default model, 48 sequence places, 65,536 positions per sequence, `--snapshots` tasks + 6, `--prefill-chunk 1024`, `HOUSHO_PREFIX_WAIT=1`, `HOUSHO_NATIVE_BATCH=1024`, `HOUSHO_NATIVE_KV_GIB` 48 (`KV_GIB`). Must be the same binary and the same values for every arm of a stage |
| Refuses | a task list that is not wholly in the development set (slot ids `d...`) or wholly in the evaluation set (`e...`); task sets that differ from the registered rule; a budget that does not fit the official limit; an existing result; a running `housho-serve`; a taken port |
| Results | `results/tts/gpu/tts_<id>/`: `summary.json`, `trials.csv`, `slot.json` (arm, tasks, slot time, GPU temperature / clock / power summary, source revision) and Harbor's job directory |

**What may be committed**: `summary.json`, `summary.txt`, `trials.csv`, `slot.json`, `command.txt`, `binary.txt`, the
`_gpu.csv` and `_hostload.txt` files. **Never**: Harbor trial directories (`harbor/<task>__<id>/`, which hold the
verifier's output), session traces, `housho_tts.json` of a trial (it lives in the trial directory). The pre-commit
hook `scripts/check_tracked_results.sh` refuses them.

After the slots of a stage: `python3 scripts/tts_report.py results/tts/gpu --set evaluation` (or `development`).

Things the runner cannot check and the integration agent should:

* `BIN` is a `housho-serve` built from a revision that contains this branch. An older server does not report
  `session_features` in `/v1/stats`; arms B, C and D then refuse to run (every trial ends with an error and no
  session), arm A runs without the snapshot option.
* Disk: every attempt's changes live under `~/.cache/housho-sbx` (`HOUSHO_SBX_STORE`) until its trial ends; 16
  attempts that install packages can take several GiB each.
* `A16` starts 16 task containers at once on a 24-core host; the tasks' own CPU limits add up to more. Host load is
  recorded; a slot with idle CPU near 0 should be reported with that fact.
* The sandbox helper containers (`housho-sbx-...`, privileged, no network) are removed when a trial ends; the slot
  prints how many are left.
* Development-only variations go through `TTS_K`, `TTS_WALL_S` and `TTS_EXTRA` (further `tts` options as JSON
  members, e.g. `TTS_EXTRA='"attempt_share":0.6'`), with a slot id that starts with `d`. The substrate control (one
  agent through the sandbox and merge path): `TTS_K=1 scripts/gpu_slot/tts/run_slot.sh d1_B1self Bself <tasks of d1> 4`.
  Evaluation slots are run without any of these variables.

## Preliminary five-arm stage (protocol addendum 1)

`run_pre.sh <slot id> <arm 1..5> <wall|token> <seed> [T]`: one arm, one seed, one budget definition, the six
development tasks of the addendum at once (24 sessions at most), budget 1,500 s, the whole script inside the shared
queue's 3,600 s. Arms: 1 single agent, 2 independent parallel, 3 flat sharing, 4 hierarchical, 5 hierarchical +
verification + retry. `DRY=1` checks everything on the CPU. It refuses a task that is not a development task, a
budget that does not fit the queue's limit with the longest official verification, more than 26 sessions, a running
`housho-serve`. Raw output goes to `results/tts/gpu/` (ignored by git, never committed); `scripts/tts_pre_report.py`
writes the aggregates to `results/tts/pre/`. Queue wrappers (lane `6`) are written by `gen_pre_queue.sh`.
