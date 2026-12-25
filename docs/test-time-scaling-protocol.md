# Test-time scaling: evaluation protocol

Registered 2026-12-25 on branch `tts-eval`, **before any run** of any arm on the GPU and before any evaluation task
was run by this branch. Design and implementation: [test-time-scaling.md](test-time-scaling.md). Changes after this
commit are added as dated addenda at the end; the text above them is not edited.

**Every number this protocol produces is a development measurement of this project. None is an official
Terminal-Bench score, and none is to be reported as one.**

## 1. Question and arms

With the same GPU (one A100 80 GB), the same model (Muse Glimmer 1.5 30B, the default) and the same wall-clock
budget per task: does spending the compute that a single agent leaves unused on test-time scaling raise the
system's success rate, and on tasks of which difficulty?

| Arm | `tts` option | Tasks at once | Sequences at once |
|---|---|---:|---:|
| A | `{"arm":"A","wall_s":W}` | 4 | 4 |
| B | `{"arm":"B","k":4,"wall_s":W,"select":"verify"}` | 4 | 16 (attempts), then at most 16 (verifiers) |
| C | `{"arm":"C","wall_s":W,"rounds":2}` | 4 | 4 |
| D | `{"arm":"D","wall_s":W,"switches":2}` | 4 | 4 |
| A16 (throughput baseline) | as A | 16 | 16 |

Everything else is identical in all arms: harness mode `D` with the server's defaults (context budget 48,000,
official sampling temperature 1.0 / top_p 0.95 / top_k 64, default reasoning strength), one `housho-serve` per slot
started the same way (`scripts/gpu_slot/tts/run_slot.sh`), `HOUSHO_PREFIX_WAIT=1`, no experience store content,
`max_turns` 500, no token budget. No prompt is tuned per task: the notes of `housho_tts.py` are fixed text with the
task-independent slots described in the design, and `strategies` is off.

## 2. Hard rules

1. Hidden tests are never accessed: no `verifier/` directory, no `test-stdout.txt`, no `ctrf.json`, no `tests/` or
   `solution/` of any task is opened by an arm, by a script of this protocol, or by the people preparing it.
   Verification inside an arm uses only what the agent can see in its task container: the task statement, what is
   in the workspace, checks it writes, running the program. The only thing read from a finished trial is the reward
   Harbor recorded (`result.json`, through `scripts/summarize_harbor_job.py`) and the project's own records.
2. Official task definitions, time limits, resource limits and verifiers are untouched. Harbor enforces the official
   agent time limit (28,800 s for every task of the directory); the arm's budget W is smaller and is the same for
   all arms.
3. Tasks used to make the arms work and tasks used to compare them are disjoint (section 3). After the first
   evaluation slot has run, no option of any arm, no note text and no line of `housho_tts.py` that affects behaviour
   changes; a change restarts the evaluation from zero on tasks not yet used, or is reported as a new experiment.
4. A parallel arm gets N attempts inside one budget, not N budgets: same W per task, same number of tasks on the
   device at once.

## 3. Task sets

Source: `~/git/housho-ext/terminal-bench-4.1.0/tasks` (66 tasks). Rule: `scripts/tts_select_tasks.py`, version
`housho-tts-sets-v1`, which reads only `task.toml` and the size of `instruction.md`; result:
`benchmarks/terminal_bench/tts_sets.json`; every slot checks that the file still equals what the rule gives.

* Excluded by declared metadata (6): `fp8-rmsnorm-gemm`, `jax-speedrun-gpu`, `math-eval-grader` (need a GPU: the one
  GPU is the model server's); `medical-claims-processing` (MCP server; the adapter has no MCP client);
  `kv-live-surgery` (declared healthcheck = a service running from the start, of which no copy can be made);
  `live-database-cutover` (16 CPUs for one task).
* The 8 pilot tasks used to tune the runtime (large-scale-text-editing, mailman, qemu-startup, dna-assembly,
  install-windows-3.11, rstan-to-pystan, custom-memory-heap-crash, fix-ocaml-gc) are never evaluation tasks. They
  are not in this directory (they are Terminal-Bench 2 tasks), so the rule excludes nothing by it; it stays in the rule.
* **Difficulty** is the task's own declared `expert_time_estimate_hours`: short (<= 2 h), medium (> 2, <= 5 h), long
  (> 5 h). The directory declares no other difficulty, and all tasks have the same time limit, so the time limit
  cannot stratify.
* Order inside a stratum: sha256("housho-tts-sets-v1:" + name).
* **Development set (9)**: the tasks of the earlier `smoke` subset (run repeatedly during development) plus the first
  of each stratum's order until the stratum has 3. Short: layout-config-recreation, bun-sourcemap-leak,
  interleaved-vigenere. Medium: wdm-design, roy-polymorph-cn, glycan-ms2-elucidation. Long: takens-embedding-lean,
  ks-solver-cpp, coq-block-bound.
* **Evaluation set (51)**: all other tasks of the pool: 16 short, 19 medium, 16 long. **First 24** (8 per stratum, in
  the order) are run first.

Known and stated: on 2026-12-20 all CPU tasks of the directory were run once with the earlier model in modes B and D
(`results/official_benchmarks/terminal_bench/tb41_cpu_*`). No option of any arm was chosen from those runs, their
outcomes were not looked at for this protocol, and the split does not use them.

## 4. Budgets

* **W = 3,600 s per task** (`wall_s`), from the trial's first session to the end of its last, the same in every
  arm. The official limit (28,800 s) is 8 times that and is not reached. Running at the official limit would cost
  up to 8 GPU hours per batch of 4 tasks; see section 9, decision 1.
* **Equal GPU time**: a slot is one batch of 4 tasks under one arm; the device is occupied for the same time
  whatever the arm (W plus environment set-up and official verification; hard stop at W + 1,500 s). The arms
  differ in how many rows of each forward pass they fill, which is the thing under test. Attributed GPU seconds per
  trial (`gpu_row_share_s`) are reported for every arm.
* **A16** runs the same tasks 16 at once (one sequence each) with the same W: what the single agent solves when the
  device is filled with tasks instead of attempts. It is the reference for solved per GPU-hour.
* Sequences at once never exceed 16. Batches and the rotating order of arms inside a batch (so that no arm always
  runs first on a cool GPU): `scripts/gpu_slot/tts/gen_slots.py`, `ORDER.txt`.
* Random streams: the trial seed is derived from the trial's name; sessions of a trial use fixed offsets from it.
  A repeat is a new trial and so a new seed.

## 5. Stages and GPU time

A slot is at most 1.42 h after the cool-down (1 h of budget + set-up and verification).

| Stage | Tasks | Slots | GPU hours (budget time .. hard stops) | Purpose |
|---|---|---:|---:|---|
| 0 development | 9, arms A B C D, and B with `select=self` on two batches | 14 | 14 .. 20 | make the arms work with the real model: do verifiers follow their note, how often is a verdict readable, do merges and finalisation work, shares of the budget. Options may change here and only here |
| 1 evaluation | first 24, arms A B C D, 1 repeat; A16 | 26 | 26 .. 37 | first estimate; decides whether stage 2 is worth its time |
| 2 evaluation | other 27, arms A B C D, 1 repeat; A16 | 30 | 30 .. 43 | 51 tasks per arm |
| 3 repeats | all 51, arms A and B only (C, D only if stage 1+2 gives a reason), 1 further repeat each time | 26 per repeat (2 arms) | 26 .. 37 per repeat | power for +20 and below |

## 6. How many samples are needed (computed: `scripts/tts_power.py`, output in `results/tts/power.txt`)

Two-sided test at alpha 0.05, 80 % power.

Independent samples per arm (two proportions), and the GPU hours ONE arm needs for them at 1 h per task, 4 at once:

| Baseline success rate | for +10 points | for +20 points |
|---:|---:|---:|
| 0.05 | 141 (35 GPU h) | 49 (12 GPU h) |
| 0.10 | 199 (50 GPU h) | 62 (16 GPU h) |
| 0.25 | 329 (82 GPU h) | 89 (22 GPU h) |
| 0.35 | 376 (94 GPU h) | 96 (24 GPU h) |
| 0.50 | 388 (97 GPU h) | 93 (23 GPU h) |

A comparison needs two arms: for +10 points at a baseline of 0.25-0.5, 660-780 task runs, **165-195 GPU hours for
A against B alone**; for +20 points 180-190 runs, 45-48 GPU hours.

The design that is run compares the same tasks in both arms, which removes the differences between tasks. Power of
the registered test (section 7) in a simulation whose assumptions are in the script (task success probabilities
Beta-distributed around the baseline with most tasks nearly always or nearly never solved; the gain uneven across
tasks; 1,500 simulated experiments, seed 20261225). These figures depend on those assumptions; the table above does not.

| Tasks x repeats (per arm) | GPU h per arm | Baseline | Power at +10 | at +20 | at +30 |
|---|---:|---:|---:|---:|---:|
| 24 x 1 (stage 1) | 6 | 0.10 / 0.25 / 0.40 | 0.05 / 0.05 / 0.05 | 0.30 / 0.22 / 0.17 | 0.64 / 0.49 / 0.34 |
| 51 x 1 (stages 1+2) | 13 | 0.10 / 0.25 / 0.40 | 0.30 / 0.19 / 0.15 | 0.81 / 0.65 / 0.51 | 0.99 / 0.90 / 0.80 |
| 51 x 2 (one repeat more) | 26 | 0.10 / 0.25 / 0.40 | 0.65 / 0.45 / 0.36 | 0.98 / 0.91 / 0.80 | 1.00 / 0.99 / 0.97 |
| 51 x 3 | 38 | 0.10 / 0.25 / 0.40 | 0.82 / 0.64 / 0.47 | 1.00 / 0.98 / 0.94 | 1.00 / 1.00 / 0.99 |
| 51 x 4 | 51 | 0.10 / 0.25 / 0.40 | 0.91 / 0.77 / 0.63 | 1.00 / 1.00 / 0.97 | 1.00 / 1.00 / 1.00 |

What can be concluded at each point, honestly:

* **After stage 1** (24 tasks, about 26-37 GPU hours for all arms): only a difference of roughly +35 points or more
  would be detected reliably. Anything smaller is "not detectable", which is not "no effect". Stage 1 can show that
  an arm is broken or harmful by a wide margin, and it gives the baseline rate that every later number depends on.
* **After stages 1+2** (51 tasks, 56-80 GPU hours in all): +20 points is detected with a power of 0.5-0.8 under the
  simulation's assumptions (by the independent-samples bound: only about +22 to +27); +10 is not.
* **+20 points with at least 80 % power**: 51 x 2 per arm, i.e. stages 1+2 plus one repeat of A and B: 82-117 GPU
  hours in all.
* **+10 points**: 51 x 4 per arm reaches 0.63-0.91 under the simulation's assumptions and needs 102 GPU hours of
  budget time for A and B alone (about 145 with set-up); the assumption-free bound is 165-195 GPU hours. With 51
  tasks there is no cheap way to this: more repeats of the same tasks help only as far as tasks are not always or
  never solved.
* If the baseline is near zero on these tasks (they are written for 8-hour budgets and estimated at 0.75-60 expert
  hours; the 4 of 8 of the pilot was on other, easier tasks), success rates are a floor measurement and the result
  that can be had is the list of tasks an arm solves that the single agent never does (section 7, table 3).

## 7. What is reported, and the decision rule

`scripts/tts_report.py results/tts/gpu` prints, for the evaluation set only (development slots never enter):

1. Per arm: tasks, trials, solved, success rate (mean over tasks of the per-task rate) with a 95 % interval from
   resampling tasks; solved / trials per difficulty stratum; device hours of its slots; **solved per GPU-hour**
   twice: per device-hour of the slots (the GPU was occupied for it) and per attributed GPU-hour (the ledger's
   `gpu_row_share_s`); generated tokens per trial; fallbacks; trials without a recorded reward (counted as not solved).
2. Against A on the same tasks: difference of per-task success rates, 95 % interval, two-sided sign-flip permutation
   test over tasks; Holm correction over the three registered comparisons B, C, D. A16 and `select=self` are descriptive.
3. **Difficulty of what becomes solvable**: the tasks an arm solved at least once that A never solved, and the
   reverse, each with its declared expert hours and stratum; the largest declared expert hours among an arm's
   solved tasks.
4. For B, from the arm's own records: share of verifier verdicts that were readable; how often the merged candidate
   had verdict PASS / unknown / FAIL and the success rate in each group (calibration of the verifier against the
   official outcome, computable only for the merged candidate); how often candidates differed.

Decision rule, fixed now:

* **Primary**: B against A, success rate, 51 evaluation tasks. "Test-time scaling raises the system's success rate
  under an equal budget" is stated only if the Holm-corrected p is below 0.05 and the interval of the difference
  lies above 0. The mirror statement ("lowers") by the same rule. Otherwise the statement is: "no difference
  detectable with n tasks x r repeats; differences smaller than about X points could not have been seen", with X
  from section 6 for the sample actually run and the observed baseline.
* A difference that shows only in one stratum, or only in the list of table 3, is reported as an observation to be
  tested on new tasks, not as a result.
* **Solved per GPU-hour**: B is said to be worth its compute only if its solved per device-hour is at least that of
  A16. If B has the higher success rate and A16 the higher solved per device-hour, both are stated: more attempts
  solve more of a fixed set of tasks; more tasks solve more per hour.
* **Stopping**: stage 2 is run unless stage 1 shows an arm at least 30 points below A (that arm is dropped and the
  reason stated). Stage 3 is run for A and B if the interval after stage 2 still includes both 0 and +20.
* Excluded data: a slot whose server failed, whose hard stop cut trials, or during which the GPU was throttled for
  more than a fifth of its samples (83 C or above) is repeated as a whole and reported as repeated; nothing is
  dropped trial by trial. A fallback (no sandboxes, running state) counts as the arm's result (intention to treat)
  and is listed.

## 8. Slots

`scripts/gpu_slot/tts/` ([README](../scripts/gpu_slot/tts/README.md)). Not queued by the author of this branch: the
integration agent runs them. Each waits for 68 C, samples temperature / clock / power / utilisation every 10 s and
host load every 28 s, runs at most 16 sequences, stops at W + 1,500 s, and has a CPU dry run (`DRY=1`).

## 9. Decisions for the owner (none is taken here)

1. **W.** 3,600 s is registered. The official limit is 28,800 s for every task; at that limit one repeat of 51 tasks
   in two arms is up to 204 GPU hours. A shorter W (1,800 s) halves every figure of section 5 and probably lowers
   the baseline towards the floor.
2. **How far to go.** Stage 0 + 1 is about 40-57 GPU hours and can only show very large effects. A statement about
   +20 points needs about 82-117 GPU hours; about +10 points, 165 or more.
3. **Equal GPU, strict form.** As registered, arms have equal device time and equal task concurrency, and B fills
   more rows. If "equal GPU budget" is to mean equal attributed GPU seconds per task, `gpu_budget_s` is set to the
   median `gpu_row_share_s` of A's trials (measured in stage 0) for every arm; B then gets the same GPU seconds as
   one agent, split over 4 attempts, and the question becomes a different, harder one for B.
4. **Task source.** These 51 tasks may be near the floor for a 30B model in one hour. An evaluation set from the
   Terminal-Bench 2 pool (the pilot's source, with its own official time limits) may put the baseline where
   differences are measurable; the same rule can produce it. The 8 pilot tasks stay excluded.
5. **Network of the sandboxes** (`net=shared` registered): attempts can download as a single agent can, and share
   local ports. `net=none` isolates fully and takes downloads away from B and D only.
