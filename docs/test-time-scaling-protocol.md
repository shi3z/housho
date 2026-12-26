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

---

# Addendum 1 (2026-12-26, before any run on the GPU): five arms, two budget definitions, a preliminary stage

Written on the owner's instruction of 2026-12-26 and committed **before the first GPU slot of this branch**. The text
above is kept as registered; where this addendum and the text above differ **for the runs of this addendum**, the
addendum holds. Stages 0-3 above have not been run and are not started by this addendum; the 51 evaluation tasks
are not touched until the owner sets the GPU-hour budget (section A9).

**Every number of this addendum is a PRELIMINARY development measurement on DEVELOPMENT tasks. None is an official
Terminal-Bench score, none is part of the evaluation, and none decides between the arms.**

## A1. The five arms, and how they map onto the implementation

Same GPU, same model (Muse Glimmer 1.5 30B, default numerical path), same binary, same server settings, the same
six tasks at once in every arm, official sampling (temperature 1.0, top_p 0.95, top_k 64: the model file's values,
nothing is set by the harness), default reasoning strength, harness mode `D` with the server's defaults.

| Arm | Name | `tts` option (besides budget and seed) | Sessions per task |
|---|---|---|---|
| 1 | single agent | `{"arm":"A"}` | 1 |
| 2 | independent parallel agents | `{"arm":"B","k":4,"task_snapshot":false,"select":"self","attempt_share":0.92,"verify_share":0.03}` | 4 attempts, nothing shared but the system prompt every session of the server has |
| 3 | flat-sharing agents | `{"arm":"F","k":4,"select":"self","attempt_share":0.92,"verify_share":0.03}` | 1 scout, then 4 attempts that all start from system prompt + request + the scout's report (one shared level) |
| 4 | hierarchical cooperative agents | `{"arm":"H","k":4,"groups":2,"select":"self","attempt_share":0.92,"verify_share":0.03}` | 1 scout (root level), 2 leads (one plan per group: second level), 4 workers (2 per group) that start from root + their group's plan |
| 5 | hierarchical + independent verification + retry | `{"arm":"H","k":4,"groups":2,"select":"verify","retry":1,"attempt_share":0.62,"verify_share":0.18,"retry_share":0.15}` | as 4, then up to 4 verifier sessions (one per group of identical candidates), cross-run check suites, at most one judge, at most one retry session |

* Arms 2, 3 and 4 commit one candidate by the same rule, which generates nothing (`select=self`: ended by itself,
  then agreement, then fewer tokens, then the lower number). So 2 -> 3 adds one shared survey, 3 -> 4 adds the group
  level (a lead's plan for one of two fixed lines of attack), 4 -> 5 adds independent verification and one retry.
  The differences between neighbouring arms are these and nothing else; the time shares are the ones in the table.
* **Sharing** uses the engine as it is: a shared level is a user message between the request and the session's
  private note (session option `shared_notes`, new, default off); the session declares its snapshot boundary after
  its last shared level; a session whose levels are parked starts from that snapshot (K/V pages shared, copy on
  write). A group's snapshot is made by a context that started from the root's snapshot, which was made by one that
  started from the request's: a fork of a fork. No scheduler code was changed. The scheduler's single flight acts
  on contexts that start empty; a session of a task starts from the system prompt's snapshot and is therefore not
  held back by it. The orchestrator opens the first session of a level alone and its siblings when it has generated
  its first token (at most 120 s later).
* **Fixed text only.** The scout's, the leads' and the workers' notes are fixed text in `housho_tts.py`; the two
  lines of attack are entries 1 and 2 of the list `STRATEGIES`, which was committed on 2026-12-25 before any task
  was run. Nothing is tuned to a task. What is carried between sessions is text the sessions of the SAME trial wrote
  (report, plan, the arm's own verifier's failure lines) or, for a scout stopped before its report, its commands and
  the head of their outputs.
* **Independent verification (arm 5) is the agents' own.** A verifier session has what an agent in the task's
  container has: the task statement, the candidate's files, the right to write and run its own checks. The official
  verifier runs after the trial's last session has ended, outside the orchestrator; nothing of it (reward, output,
  files) is read by any session, and there is no code path by which it could be. Rule 1 of section 2 holds unchanged.
* The scout and the leads work in sandboxes of their own that are dropped; attempts and workers in a sandbox each;
  the container holds only the chosen candidate, merged at the end (as arm B above). Without sandboxes, or with
  running state in the container at the start, arms 2-5 run as one attempt in the container and the trial is
  reported as a fallback.
* At most 6 x 4 = 24 sessions generate at once (limit of the owner: 26).

## A2. Tasks of the preliminary stage

Six of the nine development tasks of section 3, two per difficulty stratum, by this rule (declared metadata only):
in each stratum, the first two tasks of the registered order whose declared official verifier limit
(`task.toml`: `verifier.timeout_sec`) is at most 1,200 s. Reason: a slot must fit in the shared queue's 3,600 s per
script without cutting an official verification (600 s cool-down + 150 s start + 1,500 s budget + the longest
verifier limit). The rule excludes `takens-embedding-lean` (1,800 s).

| Stratum (declared expert hours) | Tasks |
|---|---|
| short (<= 2 h) | layout-config-recreation (2 h), bun-sourcemap-leak (1.5 h) |
| medium (> 2, <= 5 h) | wdm-design (4 h), roy-polymorph-cn (3 h) |
| long (> 5 h) | ks-solver-cpp (10 h), coq-block-bound (16 h) |

The other three development tasks (interleaved-vigenere, glycan-ms2-elucidation, takens-embedding-lean) are used
only for the plumbing check (A6). No evaluation task and none of the 8 pilot tasks is used.

## A3. The two budget definitions (run separately, reported in separate tables, never merged)

**(W) Equal wall-clock budget.** Every arm: `wall_s` = 1,500 s per task from the trial's first session to the end of
its last (scout, leads, attempts, verification, retry, merge), six tasks at once on the one GPU, no token bound.
1,500 s instead of the 3,600 s of section 4 because of the queue's limit per script; it is 5.2 % of the official
limit of 28,800 s, which Harbor enforces unchanged and which is never reached. A parallel arm gets its sessions
inside the one budget (rule 4 of section 2). What an arm buys with the rows a single agent leaves unused shows here
as more generated tokens in the same time; that number is reported next to the success rate.

**(T) Equal token budget.** Every arm: the same `token_budget` T = generated tokens of ALL sessions of a trial
together (scout, leads, attempts, verifiers, judge, retry, finalising session), enforced by the orchestrator's
grants (tested: sessions running at once cannot overdraw together; a session may pass its grant by at most 16
tokens), plus the same wall-clock cap of 1,500 s as a safety bound. T is fixed by this rule before any (T) run:
**T = 0.75 x the median of the generated tokens of arm 1's six trials in the first (W) slot of arm 1, rounded down
to a multiple of 500.** The rule uses a cost of the baseline, not an outcome of any arm; 0.75 so that the token
bound and not the wall clock ends most single-agent trials. In (T) the caps of the helper sessions scale with T:
scout 0.12 T, each lead 0.05 T, each verifier 0.06 T (in (W) they are 4,000 / 1,500 / 12,000 tokens).
Each (T) trial is classified by how it ended: by itself, at the token budget, at the wall-clock cap. Trials ended
by the wall-clock cap are reported per arm (they are not "equal token" observations).
Prompt rows evaluated and prompt tokens taken from snapshots are reported per arm but are not part of T: T equalises
what the agents may generate, and the tables show what each scheme additionally paid in prompt rows.

(T) separates the scheme from the extra compute: in (W) a parallel arm generates more tokens than the single agent;
in (T) it does not. A gain in (W) that disappears in (T) is compute, not the scheme.

## A4. Seeds, order, amount

* Seeds: `tts` option `seed` = 1101, then 2202 (3303 reserved), the same base for every task and arm of a block;
  the sessions of a trial use fixed offsets from it (attempt i: + 1,000,003 x i, so arm 1's session and attempt 1 of
  the parallel arms have the same stream at the start).
* A block = five slots (one per arm) of one budget definition and one seed. Order of the blocks and rotation of
  the arms inside them (no arm always first, none always after the same neighbour):

  | Block | Budget | Seed | Arm order |
  |---|---|---|---|
  | P1 | W | 1101 | 1 2 3 4 5 |
  | P2 | T | 1101 | 2 3 4 5 1 |
  | P3 | W | 2202 | 3 4 5 1 2 |
  | P4 | T | 2202 | 4 5 1 2 3 |

* Budget of the preliminary stage: roughly 8-10 GPU-hours, counted as the whole time of the slot scripts (cool-down
  included). A block is queued only if the time used so far plus the block's time by arithmetic from the blocks
  already run stays within 10 hours. Blocks are run whole or not at all; an incomplete block is reported as incomplete.
* One slot = one script in the shared queue (lane `6`), at most 3,600 s, started at <= 68 C (waits at most 600 s;
  not started above 72 C), one `housho-serve` per slot: binary built from this branch, 48 sequence places, 65,536
  positions per sequence, 20 snapshot places, `--prefill-chunk 1024`, `HOUSHO_PREFIX_WAIT=1`,
  `HOUSHO_NATIVE_BATCH=1024`, `HOUSHO_NATIVE_KV_GIB=48`; the same in every slot. Runner:
  `scripts/gpu_slot/tts/run_pre.sh <id> <arm 1..5> <wall|token> <seed> [T]`.
* The binary is built from this branch and differs from the `muse-int` builds: these runs are not compared with
  any earlier real-agent run.

## A5. What is reported

Per arm and budget definition, per seed and summed over seeds (`scripts/tts_pre_report.py`):

1. **Solved / attempted.** Solved: Harbor recorded a reward of 1 for the trial. Attempted: trials with a recorded
   reward. **A trial without a recorded reward is missing, not failed**: it is listed with its cause and is in
   neither number (this replaces, for the tables of this addendum, "counts as not solved" of section 7).
2. **Wall clock**: the trial's own time (first session to the end of the last), mean; the slot's time.
3. **Generated tokens** per trial (all sessions), by role; prompt rows evaluated; prompt tokens from snapshots.
4. **Successes per GPU-hour**, three figures side by side: solved / device hours (the slot from the server's start
   to the end of the official verification: the GPU was reserved for it), solved / script hours (cool-down
   included), solved / attributed GPU-hours (the ledger's `gpu_row_share_s` of the trials' sessions). In (T)
   additionally solved per million generated tokens.
5. **Difficulty of what becomes solvable**: solved / attempted per stratum of declared expert hours; the tasks an
   arm solved at least once that arm 1 never solved (and the reverse) with their declared hours; the largest
   declared hours among an arm's solved tasks. Difficulty is the benchmark's own declared estimate, fixed before
   this experiment; nothing is derived from verifier output, and no task is called hard because an arm failed it.
6. The arms' own records: fallbacks, how sessions ended, whether scouts and leads produced a report / plan,
   verdicts of arm 5's verifiers (readable share; solved by verdict of the merged candidate), retries, sandbox
   operations that failed.
7. Conditions of every slot: GPU temperature before the cool-down, at the start, maximum and steady-state mean;
   clock (minimum, mean under load, steady-state mean); power; peak VRAM; share of samples at or above 83 C; host
   load. The GPU throttles near 85 C; no safety mechanism is touched.

## A6. Stop rules

* Before P1: one **plumbing check** on the GPU (`tts_p0`): arm 5 (the longest path) on two development tasks that
  are not among the six (interleaved-vigenere, glycan-ms2-elucidation), budget 900 s. It shows whether sandboxes
  work with Harbor's containers, whether the shared levels are taken from snapshots on the native engine, and
  whether the records are written. Its trials enter no table. If code that affects behaviour has to change after
  it, the change is committed before P1 and listed in the results.
* After the first slot of P1 the lane waits for its result before the rest of the stage is queued.
* **Anomalies that stop the lane until the cause is known**: a server error, NaN or "KV cache is full" in the
  server log; a trial that ended with a harness exception; a sandbox operation that failed; a fallback; a slot cut
  by its own limit; containers or sandbox helpers left behind; host CPU idle near 0; a session count above 24.
* A slot with the GPU at or above 83 C in more than a fifth of its samples is reported as throttled (the measured
  clock is given); in this stage it is not repeated by itself, because every arm runs under the same load pattern
  only approximately (the arms fill different numbers of rows): the clock is part of what "same GPU, same wall
  clock" means for a user, and it is reported per arm.
* No option, note text or line of `housho_tts.py` that affects behaviour changes inside a block. A change between
  blocks is committed, listed, and the blocks before it are reported separately.

## A7. What this stage can and cannot show (stated in advance)

Six tasks x at most two seeds: at most 12 trials per arm and budget definition, on tasks written for an 8-hour
limit and run with 25 minutes. This stage can show whether each arm works with the real model, what each costs
(tokens by role, time shares, sandbox and selection overhead), how often scouts, leads and verifiers do what their
note asks, and roughly where the baseline lies. **It cannot rank the arms.** A difference of one or two solved of
12 is inside what a repeat of the same arm gives. No conclusion is drawn from a single run. A small sample that
shows no difference is NOT evidence that the arms are equally capable; this sentence is printed with every table.
A higher token throughput or a shorter wall clock is not a higher ability: only solved tasks count as success.
If no arm solves any of the six tasks, the result is a floor measurement and says so.

## A8. Full evaluation with five arms (NOT started; arithmetic only)

The design of sections 3-7 stands with the five arms in place of A-D: the same 51 evaluation tasks, the same
strata, the same paired test (per-task success rates against arm 1, sign-flip permutation, Holm over the four
comparisons 2, 3, 4, 5 against 1), and in addition the three neighbour comparisons 3-2, 4-3, 5-4 as descriptive.
Arithmetic at the preliminary's settings (6 tasks at once, 1,500 s, a slot about 0.6-0.9 h; to be replaced by the
measured slot time): 51 tasks = 9 slots per arm, seed and budget definition, i.e. 45 slots for five arms; (W) and
(T) together 90 slots per seed, about 55-80 GPU-hours per seed. Power as in section 6: 51 tasks x 1 seed detects
about +20 points with a power of 0.5-0.8 under that section's assumptions, +10 not; 51 x 2 seeds about +20 with
0.8-0.98. These are computations, not measurements.

## A9. Decisions that remain with the owner

1. **GPU-hour budget of the evaluation** on the 51 tasks, and with it: number of seeds (each seed of both budget
   definitions is about 55-80 GPU-hours by the arithmetic of A8), and whether (T) is run for all five arms or
   only for the arms that differ in (W).
2. **Budget per task.** 1,500 s is forced by the shared queue's 3,600 s per script; the registered 3,600 s (or the
   official 28,800 s) needs slots outside that queue or a longer limit per script. A longer budget raises the
   baseline and the cost in proportion.
3. **Tasks at once and k.** Registered above: 4 tasks x k 4 (16 sessions). This addendum: 6 x 4 (24, under the limit
   of 26). The comparison needs one value for all arms.
4. **The token budget T** of the evaluation: the rule of A3 (0.75 x the single agent's median) or a fixed number.
5. **Arm 5's time shares** (0.62 / 0.18 / 0.15) and the cheap selection of arms 2-4: kept as they are for the
   evaluation, or revised once from the development results before any evaluation task is run.
6. Decisions 3 (strict equal GPU seconds), 4 (task source) and 5 (network of the sandboxes) of section 9 are still open.

## Addendum 1a (2026-12-26 02:15, after the plumbing check `tts_p0`, before the first slot of P1)

The plumbing check ran (arm 5, two development tasks outside the six, 900 s; binary sha256 `2b71f414...c7d605`,
source `f4ecea8`): no server error, no failed sandbox operation (0 of 38), no fallback, no container left, rewards
recorded for both trials, shared levels taken from snapshots on the native engine (second lead and all workers
started from the root level), one readable verifier verdict (FAIL with four failure lines), one retry started. Its
trials enter no table. What it showed about the helper sessions, and what is changed because of it, **once, here,
before any slot of P1** (A6):

* Both scouts were stopped by their time share before writing a report (3,523 and 3,675 generated tokens in 134 s);
  the registered substitute (their commands and the head of their outputs) became the root level. Unchanged in
  design; the scout's token cap in (W) is raised from 4,000 to **6,000** so that at 1,500 s its time share (225 s),
  not the cap, is what ends it.
* All four leads spent their 1,500 tokens on looking at the environment and wrote no plan, so no group level
  existed. The lead's note now forbids commands ("Do not run any command: what the scout reported above is what
  you know about the environment. Write the plan now, in one message.") and its cap in (W) is **2,500** tokens.
  The text is generic and names no task.
* Caps in (T): scout **0.15 T**, each lead **0.08 T** (were 0.12 T and 0.05 T), each verifier 0.06 T as before.

Nothing else changes. Whether leads now write plans is reported per arm (A5, item 6); a group without a plan works
from the root level with its line of attack as a note, as registered.

## Addendum 1b (2026-12-26 04:20, after the arm 2 slot of P1; an anomaly, its cause, and what is done)

**Anomaly (stop rule of A6: a fallback).** In slot `P1_W_s1101_arm2`, the trial of `wdm-design` ran as ONE attempt in
the container (`fallback: live_state: sh`) instead of four attempts in sandboxes. The lane was stopped (the three
slots behind it were taken out of the queue) until the cause was known.

**Cause (reproduced on the CPU with the task's image).** The image's entry point is `tini --`; Harbor starts the
container with `sh -c "sleep infinity"`. PID 1 is then tini and the keep-alive shell is PID 7. The existing rule
for "running state that a sandbox could not copy" accepted a keep-alive shell only as PID 1, so the keep-alive
itself was taken for running state. Nothing of the task was running. The other five tasks are not affected (their
attempts ran in sandboxes in the same slot).

**Fix.** `branch_sandbox.IDLE` also accepts a shell whose whole command is the keep-alive
(`sh -c sleep ...`); a shell that runs anything else is still running state (checked: `tests/tts_test.py`,
`tests/sandbox_isolation_test.py` 36 of 36, and the real image: no running state, sandbox created).
This is harness code that affects arms 2-5 on one task. Arm 1 uses no sandbox and is not affected, so its slot of P1
stands. **The arm 2 slot of P1 is repeated as a whole** (`P1_W_s1101_arm2r`) on the fixed code; the first one is
kept, listed as superseded with its numbers, and enters no table (the rule of section 7: nothing is dropped trial by
trial). Arms 3, 4, 5 of P1 run after the fix.

**T (rule of A3), computed from the arm 1 slot of P1** (generated tokens of its six trials: 20,475 / 21,263 /
21,617 / 22,824 / 23,388 / 23,701; median 22,220.5; x 0.75 = 16,665): **T = 16,500** generated tokens per task.
Helper caps in (T): scout 2,475, each lead 1,320, each verifier 990.


---

# Addendum 2 (2026-12-26, after block P1, before any run of arms 4b or 5b): the owner's refinement

Owner's refinement of 2026-12-26 (through the coordinator, translated): the compute saved by hierarchical sharing
should go into independent hypothesis exploration, verification, rebuttal and retry; compare, at an equal
wall-clock budget, the success rate of the single agent with that of hierarchical cooperative agents, and at an
equal token budget to isolate the effect of the scheme; official sampling; no access to hidden tests. The rules do
not change. Arms 1-5 keep their definitions and their runs; what is new is registered here as arms **4b** and **5b**.

## What block P1 showed about the roles (measured, one run per arm, seed 1101, (W); tables in the results)

* No arm solved any of the six tasks (0 of 6 in each of arms 1, 2, 3, 4): at 1,500 s these tasks are at the floor
  for this model. Success rates cannot separate the arms at this budget; what the remaining slots can show is
  whether the roles work and what they cost.
* **The hierarchy of arm 4 had no second level.** All 12 leads generated their whole allowance in ONE turn without a
  command (2,246-2,500 tokens in 122-151 s at the default reasoning strength) and ended without a final message: 0
  plans of 12. Arm 4 as run is therefore the scout's root level plus a fixed line of attack per group, after 150 s
  of lead time that produced nothing. Arm 5 had the same leads: 0 plans of 12.
* **The verification of arm 5 produced no verdict.** 11 verifier sessions ran (5 of 6 trials had a candidate); all 11
  were stopped at the end of their time share (270 s) after 2,923-3,006 generated tokens, about 11 tokens per second
  per session with up to 18 sessions generating; none reached a verdict line, so every candidate was `unknown`, no
  retry had anything to act on (0 retries) and the judge on ties never had time to start. In the plumbing check a
  verifier alone on the GPU needed 4,029 tokens and 138 s for a readable verdict. Arm 5 as run is therefore arm 4
  with 38 % of the budget spent on helpers that returned nothing. This is a property of the budget and the model's
  generation rate under load, not a statement about the scheme.
* Scouts: 3 of 6 wrote a report within their share (arm 4; arm 3: 3 of 6); the others left their commands as the
  root level, as registered.

## Arms 4b and 5b

| Arm | `tts` option (besides budget and seed) | Roles |
|---|---|---|
| 4b | arm 4 + `"lead_reasoning":"low"` | scout; 2 leads (plan writers); 4 workers = hypothesis explorers, 2 per line of attack |
| 5b | `{"arm":"H","k":4,"groups":2,"lead_reasoning":"low","select":"verify","retry":1,"rebut":true,"scout_share":0.12,"plan_share":0.08,"attempt_share":0.45,"verify_share":0.25,"rebut_share":0.13,"retry_share":0.13}` | as 4b, then verifiers (one per group of identical candidates, cross-run suites, a judge on ties), then ONE **critic** (rebuttal), then at most one retry |

* `lead_reasoning` (new option, default empty = unchanged): the session option `reasoning` of the LEAD sessions only
  is set to `low` (the model's own template setting; the sampling parameters are untouched and official). Reason:
  measured above. Every other session keeps the server's default strength.
* **Critic (new role, `rebut`, default off).** One session with a fresh context in a copy of its own of the chosen
  candidate's sandbox. It is given the candidate's changed paths, diff and closing report and the arm's own
  verifier's verdict and failure lines, and is told to argue against whichever side is wrong: test each failure the
  verifier listed (is it a requirement of the task statement, is it really not met?) or, after a PASS, look for a
  requirement the verifier missed; a claim it did not test is not a defect. It ends with `REBUTTAL: HOLDS` or
  `REBUTTAL: DEFECTS` and `DEFECTS:` lines. Effect: DEFECTS with lines -> the candidate counts as failed with THESE
  defects, also against a PASS; HOLDS -> accepted, also against the verifier's failures (no retry); unreadable or not
  ended -> the verifier's verdict stands. The retry is told the defects that survived. Like the verifier, the
  critic sees only what an agent in the task's container can see; nothing of the official verifier reaches it.
* Where the compute goes in 5b, by its time shares of the one budget of 1,500 s: scout to 0.12 (180 s), leads to
  0.20 (120 s), the four explorers to 0.45 (375 s), verification to 0.70 (375 s: by arithmetic from the measured
  11 tokens per second and 4,029 tokens, what a verifier needs under load), rebuttal to 0.83 (195 s, one session
  per task), retry to 0.96 (195 s), merge in the rest. The explorers get a quarter of the budget; this is what
  spending the budget on five kinds of role means at 1,500 s, and it is stated before the run.
* Token caps: in (W) scout 6,000, lead 2,500, verifier / judge / critic 12,000 each; in (T) 0.15 T, 0.08 T, 0.06 T.

## Remaining preliminary budget: arm 1 against 4b and 5b

Used so far (slot logs): 0.29 h for the plumbing check and 2.60 h for the six slots of P1 including the repeat.
Blocks P2-P4 of A4 are **replaced** by these (priority of the owner: single agent against hierarchical), both budget
definitions in separate tables as before; arms 2, 3, 4, 5 keep their single (W) run of P1 and are descriptive:

| Block | Budget | Seed | Arms, in this order |
|---|---|---|---|
| Q1 | W | 1101 | 5b, 4b (completes seed 1101 next to P1's arm 1) |
| Q2 | T = 16,500 | 1101 | 4b, 5b, 1 |
| Q3 | W | 2202 | 5b, 1, 4b |
| Q4 | T = 16,500 | 2202 | 1, 4b, 5b: only if the 10 hours allow it AND Q2 was not a floor in every arm |

**Known in advance about (T), by arithmetic:** T = 16,500 is three quarters of what ONE agent generates in 1,500 s.
In 5b it has to pay a scout (2,475), two leads (2,640), four explorers (0.45 of the rest: about 1,280 each), up to
four verifiers and a critic (990 each) and a retry. In the plumbing check a verifier needed 4,029 tokens to reach a
verdict. So in (T) most of 5b's verifiers and its critic will be cut before a verdict, and its explorers get a few
turns each. A (T) comparison in which every role of 5b can work needs T near what 5b generates in (W) (about
40,000), which a single agent cannot generate inside a slot of the shared queue (it would need about 2,700 s). (T) at
16,500 is run as registered and is expected to be a floor measurement for 5b; whether to run (T) at a larger T
outside the queue's limit is a decision for the owner (A9, items 2 and 4).

What this can show is unchanged (A7): with the baseline at 0 of 6, the remaining slots measure whether the roles
function with the real model (plans written, readable verdicts, rebuttals, retries merged), their cost, and
whether anything at all becomes solvable. They do not rank the arms.

# Addendum 3 (2026-12-26 11:30, before any run on the pilot set by this branch): the comparison is redesigned

**Why, stated plainly.** Every arm of the preliminary stage was at the floor: 0 solved of 6 in each of the eight
counted slots on the six Terminal-Bench 4.1 development tasks at 1,500 s (48 trials; arm 1, 2, 3, 4, 5, 4b, 5b at
seed 1101, one superseded slot apart). A comparison at the floor ranks nothing. The owner (2026-12-26) therefore
redesigned the evaluation: no further large comparison while all arms are at 0 of 6; first find, on development
tasks only, a budget and difficulty at which the SINGLE agent succeeds at roughly 30-70 %; replace the fixed
many-agent arms as the main candidate by ADAPTIVE FORK. This redesign FOLLOWS floor results; it was not planned
before them, and nothing run before it is reinterpreted.

**Cancelled.** The six queued slots of Q2 (T = 16,500, seed 1101: arms 4b, 5b, 1) and Q3 (W, seed 2202: arms 5b,
1, 4b) were withdrawn from the queue before they started; none ran. Q4 was never queued. T = 16,500 is below what
the single agent generated while solving nothing, and Q3 would have repeated the floor.

## C1. Existing evidence used (no GPU spent)

The 8 pilot tasks (Terminal-Bench 2.0; `tts_sets.json`: `pilot_tasks_never_used_for_evaluation`; none is a
Terminal-Bench 4.1 task, none is in the evaluation set) were run before by other branches with the same model, the
official sampling and the single agent (mode D): 15 runs, 152 trials, 8 or 16 agents at once, Harbor's official
agent limits (900-3,600 s). From their trial summaries (`trials.csv`: reward, agent seconds, ledger tokens; no
verifier output, no trace was opened), MEASURED THERE, pooled over runs that differ in engine settings and
concurrency (so: orientation, not a baseline):

| task | official agent limit s | solved / trials | solved within 1,200 s | 1,500 s | 1,800 s |
|---|---|---|---|---|---|
| custom-memory-heap-crash | 1,800 | 13 / 19 | 4 | 10 | 12 |
| fix-ocaml-gc | 3,600 | 16 / 19 | 2 | 5 | 14 |
| rstan-to-pystan | 1,800 | 15 / 19 | 5 | 10 | 14 |
| mailman | 1,800 | 11 / 19 | 0 | 0 | 6 |
| large-scale-text-editing | 1,200 | 3 / 19 | 1 | 3 | 3 |
| dna-assembly | 1,800 | 0 / 19 | | | |
| install-windows-3.11 | 3,600 | 0 / 19 | | | |
| qemu-startup | 900 | 0 / 19 | | | |

Solved trials generated 6,768-19,153 tokens (medians per task) under a session token budget of 20,000. Solved
trials end late: half of them after 1,200-1,790 s. A budget of 1,500 s split among roles, as in the five-arm
stage, was too short for these tasks too; this is consistent with the floor seen there (not a proof of its cause).

## C2. Calibration set and budget (fixed before the run)

* **Set**: the pilot tasks whose official agent limit is at least 1,800 s (a rule on declared metadata, not on
  results): mailman, dna-assembly, install-windows-3.11, rstan-to-pystan, custom-memory-heap-crash, fix-ocaml-gc.
  Six tasks at once. Two of them were never solved before (0 / 19 each): they stay in, as the place where "a task
  becomes solvable" could show. Difficulty strata: the declared `difficulty` (medium: mailman, rstan-to-pystan,
  custom-memory-heap-crash; hard: dna-assembly, install-windows-3.11, fix-ocaml-gc).
* **Budget W0 = 1,700 s** per trial: the largest budget that ends 100 s before the smallest official agent limit of
  the set, so that the arm's own budget, not Harbor's limit, ends the trial. Official limits, resources and
  verifiers are unchanged. The declared verifier limits (1,800-3,600 s) cannot fit in a queue slot; 600 s are
  allowed for verification (the earlier runs finished within that). A verification still running when the slot
  stops itself leaves the reward MISSING, which is reported as missing and never as 0.
* **Session options**: those of the earlier pilot runs except their token bound: mode D,
  `context_budget` = `context_budget_max` = 48,000, `compact_target` 0.25, `stable_prefix`. Official sampling, seed
  1101. Server as in the earlier stages (48 sequences, batch 1,024, K/V 48 GiB, `HOUSHO_PREFIX_WAIT=1`).
* **Slot C1**: arm 1 (single agent), W0, seed 1101.
* **Reading it.** The single agent is not told its budget and nothing in arm 1 depends on it, so cutting the run at
  a smaller budget is exact for arm 1: solved within w = solved AND trial wall <= w (ARITHMETIC from the measured
  run). Grid w in {1,100, 1,400, 1,700} s. **W\*** = the grid value at which the single agent solves 2, 3 or 4 of
  the 6 (33-67 %); if several, the one nearest to 3 of 6, ties to the larger. If the run solves 5 or 6 at every
  grid value: W\* = 1,100 and the ceiling is stated. If it solves 0 or 1 at 1,700 s: the single agent is at or near
  the floor here as well; no comparison slot is queued and the owner is told (longer budgets do not fit the official
  limits of four of the six tasks). The same cut gives T\* (generated tokens) and G\* (attributed GPU seconds,
  `gpu_row_share_s`): the medians over the six trials of what arm 1 had used at W\* (rounded down to 500 tokens,
  10 s), so that the three budget conditions meet at arm 1's own operating point.
* Six trials are six trials: the chosen W\* can be off by a grid step, and arm 1's rate in the run that chose W\*
  is biased toward the band (it was selected on). A second seed of arm 1 is therefore part of the comparison.

## C3. The arms of the redesigned comparison (design level; exact parameters in addendum 3a before any run of C or D)

| Arm | What |
|---|---|
| A | single agent (as arm 1) |
| B | fixed hierarchical cooperation: arm 4b of addendum 2, unchanged |
| C | Adaptive Fork: the single agent; its inference state is forked only on a trigger |
| D | C + independent verification of the finished work |

Three budget conditions, never pooled: (W) equal wall clock W\*, (T) equal generated tokens T\*, (G) equal
attributed GPU seconds G\*. Reported per arm and condition: solved / attempted with missing apart, by stratum,
solved per GPU-hour, generated tokens of solved trials, total prompt rows evaluated, number of forks, tokens and
GPU seconds spent in branches that were not adopted. Remaining GPU time of the preliminary stage after C1: about
5 hours of the 10; what does not fit is listed as not run.

Speed and ability stay apart: the up to ~5x on the synthetic cooperative workload came from large shared prefixes;
on independent real agents single flight changed nothing that was measured (pair 1: 6 / 16 against 6 / 16 solved,
rows evaluated again 30.4 % against 24.9 % from compaction, which single flight does not touch).

# Addendum 3a (2026-12-26 11:30, before any GPU run of Adaptive Fork): arms C and D exactly, plumbing check, blocks

## What Adaptive Fork is here

The single agent of arm A, unchanged, with session options that let the runtime fork its INFERENCE STATE at a turn
boundary when a trigger fires. Everything after the trigger is the existing budgeted thought fork
([budgeted-thought-fork.md](budgeted-thought-fork.md); never run on the GPU with this model before): a context fork
per branch (shared attention pages, a copy of the recurrent state; nothing is evaluated again), one hypothesis with
its check per branch, each branch in a branch sandbox of its own (`branch_sandbox.py`: file system, processes,
IPC), checkpoints with successive halving inside a hard token bound, adoption of ONE branch (its sandbox becomes
the environment and the agent continues in THAT branch's context) or findings only. K/V of two histories are never
combined: there is no such operation in the engine; what returns from a branch that is not adopted is text
(findings) and a patch.

Added for this arm (session option `adaptive_fork`, off by default; prompts byte-identical to both golden files
with it off):

| Trigger | Signal (no model call) | Owner's case |
|---|---|---|
| `same_failure` | the last 3 failing commands failed identically (exit status and last output line) | the same failure repeats |
| `unknown_cause` | 5 commands failed since the agent's last passing check, or 8 turns without progress ended in a failure | the cause cannot be identified |
| `approaches` | the agent ends a message with the line `FORK: approaches` | several promising approaches |
| `decompose` | `FORK: decompose` | independent sub-problems |
| `verify` | `FORK: verify`; in arm D also by the runtime when the agent declares the work finished | independent verification |

* The marker is explained to the agent in ONE paragraph of the system prompt (generic; it names no task, tool or
  language). Whether this model ever writes it is not known; the two harness signals do not depend on it.
* Extra model calls for the decision: none. After a harness trigger the fork's plan is one short generation from a
  copy of the agent's state (at most 270 tokens: 3 lines `<hypothesis> || CHECK: <check>`); when the agent names two
  or more alternatives itself, no plan is generated.
* Different hypotheses, never copies: a fork needs at least two usable plan lines, one per branch; otherwise no fork.
* `decompose`: one part per branch, no branch is adopted; every part returns as a patch for the agent to apply.
* Concentration and pruning: successive halving at checkpoints (rule evaluator: own check passed, files changed,
  checks run, repeated errors; never the amount of text); new here: when one attempt ends with its own check
  passing, the others are told to end at their next turn boundary.
* Cost gates: at most 2 forks per session, at least 6 turns and one new failure apart; no fork unless the bound
  has room for a first checkpoint and a report for two branches, the server has free contexts, every branch can
  have a sandbox, and the environment has no running state a copy would lack (each refusal is counted).
* Independent verification (arm D, `af_verify` = 1): when the agent ends the request, ONE checker agent with an
  EMPTY context (system prompt + request; nothing of the agent's reasoning or state) checks the work in a sandbox
  made from the environment as it then is; at most 5,000 generated tokens. Only `VERDICT` and `FAILURES` lines
  return, as a message to the agent, which continues in its own state; a PASS or an unreadable verdict ends the
  request. The official verifier is not involved and none of its output is visible to any agent.

Parameters (fixed): 3 branches, first checkpoint 2,000 generated tokens, evaluator `rule`, fork bound = 0.5 x T\*
generated tokens for all forks of a trial together (plan, branches, reports), branch sandboxes with the
environment's network (as the arms of addendum 1), `af_same_error` 3, `af_fail_streak` 5, `af_stall` 8,
`af_max_forks` 2, `af_gap_turns` 6. Everything else as arm A on the calibration set.

Budgets tracked separately per trial, from the server's ledger: wall clock, generated tokens (lead, plan,
branches, checker), prompt rows evaluated, attributed GPU seconds (`gpu_row_share_s`); per fork: reason, branches,
tokens and GPU seconds of branches that were not adopted ("wasted": their findings may still have been used).

CPU checks before this addendum: `tests/af_mock_e2e.py` 45 of 45 (real server on the scripted engine, real
sandboxes: off / no trigger / trigger after the third identical failure / three different hypotheses in three
sandboxes / environment untouched while branches run / one adoption with the branch's own state / pruning / cost
gate / limits / decompose without adoption / empty-context checker / token grant bounds lead and branches
together); `tests/tts_test.py` 115 of 115; `tests/tts_mock_e2e.py` 29 of 29; `agent_prompt_golden` identical for
both models; `serve_mock_test.sh` all passed; `sandbox_isolation_test.py` 36 of 36. The scripted engine says
nothing about what the model does with a fork.

## Binary

Arms A, B, C, D of blocks E run on ONE binary: built from this commit, SHA-256
`faa9ea9ac89ce4e8b95ba8ea821fccbf777a7d5f36b0fb5e897b7b30a429441e`. The calibration slot C1 (queued before the
fork existed) runs on the earlier binary `2b71f414...`; for arm A the two differ only in code behind options that
are off (prompt goldens identical). The harness files of C1 carried the uncommitted, tested pass-through for forks
inside a session (unused by arm A).

## X0: plumbing check (in no table)

Arm D on the two pilot tasks that are NOT in the calibration set (large-scale-text-editing, qemu-startup), 700 s,
seed 7, with the trigger thresholds lowered so that the first failing command forks (`af_same_error` 1,
`af_fail_streak` 1, `af_gap_turns` 1) and T\* = 20,000 as a stand-in. Purpose: does a context fork, a branch in a
sandbox, an adoption and an empty-context checker work on the native engine with the real model, without server
errors or leftovers. Nothing is tuned on it; a defect found is fixed and X0 repeated before any block E.

## Blocks E (after C1 has fixed W\*, T\*, G\*; in this order, until the 10 GPU-hours of the preliminary stage are used)

| Block | Budget | Seed | Arms, in this order |
|---|---|---|---|
| E1 | W\* | 1101 | C, D, B (arm A: the calibration run, cut at W\* if W\* < 1,700 s, ARITHMETIC then) |
| E2 | W\* | 2202 | A, C |
| E3 | T\* | 1101 | C (arm A at T\*: the calibration run cut at T\* generated tokens, ARITHMETIC) |
| E4 | G\* | 1101 | C (arm A at G\*: cut at G\* attributed GPU seconds, ARITHMETIC) |

Arm B is arm 4b of addendum 2 with its registered shares, on the calibration set and its session options; a task
with running state makes it fall back to one attempt (recorded). What is not reached is listed as not run. With 6
tasks per slot and at most 2 seeds, a difference of one or two solved tasks between arms is within what seeds
alone produce; the blocks can show whether forks happen, what they cost and whether anything changes, not a
ranking.

# Addendum 3b (2026-12-26 13:05, after the calibration and the plumbing check, before any slot of blocks E)

**Calibration (C1, measured, one run, seed 1101):** the single agent solved 4 of 6 at 1,700 s (within 1,100 s: 1,
within 1,400 s: 4; ARITHMETIC cuts of the same run). By the rule of C2: W\* = 1,700 s, T\* = 15,000 generated
tokens, G\* = 280 attributed GPU seconds; arm A cut at T\* or at G\*: 3 of 6 (ARITHMETIC).

**Plumbing check X0 (measured; in no table):** 2 tasks, 700 s, thresholds lowered. No server error line, no sandbox
operation failed, no helper left. One trial forked once (`same_failure`): 3 branches, each inheriting 6,179 tokens
of the agent's state without evaluating them, 2 checkpoints, 2 branches eliminated, bound of 10,000 generated
tokens used completely in 248 s, no branch adopted (findings returned); a second trigger was refused for lack of
budget (counted). The other trial met no failing command and did not fork. Neither session reached its end inside
700 s, so the independent check did NOT run on the GPU in X0: its first run on the GPU is arm D's slot itself.
Both rewards 0 (not a result of the comparison).

**One change before blocks E, with its reason.** Addendum 3a set the forks' bound to 0.5 x T\*. With T\* = 15,000
that is 7,500 tokens: after the plan and the reports each of 3 branches would get about 2,000 tokens, exactly one
checkpoint, so that successive halving could never concentrate anything. Under the wall-clock and GPU budgets the
bound is therefore **1.0 x T\* = 15,000** generated tokens for all forks of a trial together; under the token
budget it stays 0.5 x T\* (there the trial's grant T\* bounds lead and forks together), and it is stated in advance
that (T) leaves the fork one checkpoint per branch. Nothing else changes. The reason is arithmetic on T\* and the
plumbing tasks, which are not in the comparison set; no task of the comparison has been run with a fork.

Also fixed before blocks E (record only, no behaviour): the per-role and per-branch costs in the trial record are
now read from the ledger's scheduler accounts (they were written as 0 in X0); `tests/af_mock_e2e.py` 46 of 46.

GPU time used so far by this stage: 4.50 h (plumbing p0 0.29, eight slots of P1 / Q1 3.45, C1 0.52, X0 0.23).

# Addendum 3c (2026-12-26 18:15, after block E1, before any run of arm C2 or of seed 2202)

**Block E1 (measured, W\* = 1,700 s, seed 1101, one run per arm; arm A is the calibration run):** A 4 of 6, B 0 of 6,
C 2 of 6, D 2 of 6. Arm C made NO fork and saw no trigger in its six trials: it ran as the single agent with one
more paragraph in the system prompt and a copy of its state kept during every turn. Arm D forked once in six
trials (`unknown_cause`: 3 branches, 14,999 generated tokens, none adopted) and ran its independent check twice
(both PASS; 558 s of wall clock for the two together, during which the agent waited). So E1 does not compare
forking with not forking; it shows that with the registered thresholds a fork is rare on these tasks (1 in 12
trials), and it cannot say whether 2 of 6 against 4 of 6 is the variation between runs or a cost of the option
itself (prompt paragraph, per-turn state copy, the checker's wall time in D).

Therefore, for the remaining GPU time (about 3.8 of the 10 hours), in this order of priority:

| Block | Budget | Seed | Arm | Why |
|---|---|---|---|---|
| F1 | W\* | 2202 | A, then C2 | how much arm A varies between seeds; C2 beside it |
| F2 | W\* | 1101 | C2 | beside A, C, D of E1 |
| F3 | T\* = 15,000 | 1101 | C2 | equal generated tokens (arm A: ARITHMETIC cut, 3 of 6) |
| F4 | G\* = 280 s | 1101 | C2 | equal attributed GPU seconds (arm A: ARITHMETIC cut, 3 of 6) |

**Arm C2** = arm C with two changes, both made AFTER seeing E1 on these development tasks and therefore
exploratory (stated as such in every table):

1. The agent's state is copied only when a fork is due. A harness signal is known before the turn; a fork the agent
   asks for with a `FORK:` line is made from the state AFTER that message (the message is kept; it must be a message
   without tool calls). In arm C the state before every turn was copied and released again, which is not "fork
   only when needed" and may cost time. `tests/af_mock_e2e.py` now checks that the server's count of context forks
   does not move while no fork is due (48 of 48).
2. More sensitive harness signals: identical failure 2 times (was 3), 3 failures since the last passing check
   (was 5), 6 turns without progress ending in a failure (was 8). Everything else as arm C (3 branches, first
   checkpoint 2,000, bound 1.0 x T\* under W and G, 0.5 x T\* under T, at most 2 forks, 6 turns apart).

The record additionally holds what the signals saw (failing commands, longest run of identical failures). Binary
for F1-F4, both arms: SHA-256 `155323554a5b2fbb24465bbe68ac460ca2eb95ef283eb43c35421d0e0ea9f802` (prompt goldens
identical with the option off). The registered second seed of arm C (E2) and E3 / E4 with arm C are NOT run: arm
C2 takes their place; arm D is not repeated. No prompt text was changed.

What this can show: whether forks then happen, what they cost, whether adopted branches occur, and how far arm
A's own result moves between two seeds. With 6 trials per slot it cannot rank the arms.

# Addendum 3d (2026-12-27, after blocks F1-F4; a record of deviations, no new runs)

* Blocks F1-F4 ran as registered in 3c (five slots, exit 0, no anomaly by the automatic checks).
* Found afterwards: the result counters of sessions stopped from outside (wall clock, GPU budget) are not recorded
  (the harness reads the session while it still runs). They are treated as MISSING; fork counts, branches, tokens
  and GPU seconds come from the server's ledger, which is complete. The aggregate script was corrected after the
  runs; no measured value changed, three forks moved from "0 forks" to "fork, outcome not recorded". The E1
  statement "arm C saw no trigger" holds only as "arm C made no fork" (ledger: 0 branches in all six trials).
* One slot (F4) reached 86 C for at least one sample (others 85 C). Slots E1 arm B and F2 started below 68 C,
  F3 at 68 C without waiting: start temperatures are not equal across slots; all ran throttled at 84 C steady.
* Three binaries appear in the wall-clock table (A seed 1101; B, C, D; A seed 2202 and C2).
