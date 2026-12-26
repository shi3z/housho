# Test-time scaling: what exists, the arms, what was added, what was measured so far

Status 2026-12-27, branch `tts-eval`. Section 9.3 holds the results of the redesigned comparison (arms A-D and the revised arm C2, PRELIMINARY). Sections 1-6 are the state of 2026-12-25, **before anything had run on the
GPU**; sections 7-9 (2026-12-26) add the five-arm comparison asked for by the owner and a PRELIMINARY stage on
development tasks that did run on the GPU. In sections 1-6 everything stated as working was shown on the CPU: the scripted engine (`housho-serve-mock`), a scripted server, real branch sandboxes in throw-away
containers. No statement below is about the model's ability. The evaluation is registered separately:
[test-time-scaling-protocol.md](test-time-scaling-protocol.md).

The question. The cooperative fork workload showed up to ~5x less wall time per assignment through shared prefixes.
That is processing speed. Does spending the freed compute at test time (several attempts, verification, a change of
approach) raise what the system can solve, on the same GPU in the same wall-clock time?

## 1. Inventory: what the harness already has

| Piece | Where | What it is | Use for this question |
|---|---|---|---|
| Session | `src/server/serve.cpp` (`POST /v1/sessions`) | one Runtime, one memory directory, its own contexts; all sessions decode through the one scheduler. Options are the `AgentConfig` fields | every attempt, verifier and judge below is a session |
| Harbor trial -> session -> container | `benchmarks/harness/housho_harbor.py` | one trial = ONE session = ONE task container. The adapter relays every command and file operation to `environment.exec`; nothing of the task is on the host | unchanged without `tts`; with `tts` one trial = several sessions (section 3) |
| Workers and plans | `agents` != 1 sets `can_spawn`: the lead posts tasks (`spawn`, `fork`, `join`, `yield`, `send`, file locks, task board; `Runtime::plan/stage/commit`) | cooperating agents in ONE workspace, file ownership per task, results handed back to the lead | division of labour inside one solution, not independent solutions: workers share the workspace and cannot each hold a different candidate |
| Thought fork | `thought_branches`, `branch_diversify`, `branch_adopt_state`, `branch_share_state`, `verifier_search` (`Runtime::thought_fork`) | at the first file change of a request the turn is dropped and the inference state before it is forked into n branches (K/V pages shared, recurrent state copied); each finishes the request in a copy of the workspace; the best is adopted | closest relative of arm B, but it forks in the middle of a trajectory, inside one session, and its selection is the branches' own evidence only (below) |
| Budgeted thought fork | `btf*` (`Runtime::budgeted_fork`, [budgeted-thought-fork.md](budgeted-thought-fork.md)) | hypothesis branches under successive halving inside a share of the task's token budget; rule or generated ("semantic") evaluation; findings returned whether adopted or not | a search inside a stuck trajectory; never run on the GPU |
| Branch sandboxes | `benchmarks/harness/sbx_core.py`, `branch_sandbox.py` ([branch-isolation.md](branch-isolation.md)) | per branch: OverlayFS root over the container's root (copy-on-write of the WHOLE file system at the same absolute paths), own mount / PID / IPC namespace, network none or the container's, the container's cgroup and capability set. Operations: `probe`, `create`, `exec`, `ps`, `diff` (changed paths + unified diff), `adopt` (the upper layer is merged into the container after the branch's processes are killed), `drop` | the isolation of attempts. Running processes are NOT copied: with running state in the container there is no fork (existing rule, kept) |
| Directory copies | `Runtime::branch_dir` (`cp -a` of the workspace inside the one container) | the thought fork's copies without `branch_isolation`: isolation by a sentence in the prompt (33 of 71 branches wrote to the lead's workspace in the AIR run) | not used |
| Stall handling | `stall_turns`, `stall_append`; `adaptive_runtime` ladder (`air_stall`) | after n turns without a file change or a new test outcome the context is rebuilt (or a notice appended); AIR escalates hint -> long thinking -> fork | arm D's trigger reads the runtime's own stall verdicts; it does not add a detector |
| Memory tools | `mem_*`, working memory, file pages, experience store (`exp_*`) | the archive of ONE session; the experience store across tasks (read-only or off in evaluation) | unchanged; attempts do not share memory (a session each) |
| Ledger | `GET /v1/ledger/<id>`, `<data>/ledger/*.json` | per session: generated tokens, prompt tokens evaluated / taken from a snapshot, rows, `gpu_row_share_s` (forward passes divided among their rows: sums to the busy time), `gpu_step_s`, by agent | the accounting of every arm is the sum of its sessions' ledger records; nothing is counted twice or estimated |
| Budgets | session options `token_budget`, `time_budget_s`, `tool_budget` (`Runtime::set_budget`) | checked at turn boundaries; a turn's `max_tokens` is cut to what is left (at most 16 tokens over) | used as they are |
| Prefix sharing | `GenParams::cache_prefix`, `Scheduler::try_reuse`, `HOUSHO_PREFIX_WAIT=1` ([muse-duplication-census.md](muse-duplication-census.md) section 8) | a new context starts from the longest parked snapshot that is a whole prefix of its prompt; with the prefix wait, contexts that declare the same boundary wait for the first to park it (single flight). The agent runtime declared ONE boundary: the system prompt | sessions of one task shared only the system prompt; the request was evaluated by every session (section 3 adds the second boundary) |

**Can several attempts of one trial share one task container?** Not as they are: a container has one file system,
one process tree, one loopback. The existing answers are (a) directory copies with a prompt instruction, shown not to
isolate, and (b) branch sandboxes, which do: every attempt gets the container's whole root copy-on-write, so `/app`,
`/tmp`, `/etc` are its own at the same paths, with its own processes and IPC. Exactly: a sandbox is created from the
container's root as it is at that moment (lower layer = the live root; nothing may write to the container while
sandboxes derived from it are in use); what cannot be copied is running state (a service, a VM): `probe` lists it and
the caller does not fork. Until this branch a sandbox could only be made from the container, not from another
sandbox, so a verifier could not get a private copy of a candidate.

**How is a final answer chosen and submitted when there are several candidates?** There is no submission step in
this benchmark: the official verifier inspects the container after the agent has ended, so "submitting" a candidate
means making the container hold it (`adopt`). The existing selections: the thought fork takes the branch that is
"verified, then finished by itself, then fewer failing tests, then fewer tokens", where verified means the branch's
OWN last test run exited 0 (or `verify_command`, which no registered condition sets for Harbor); the budgeted fork
adopts a branch that ended with its own test passing, else the best by its rule or semantic score. Both rely on the
candidate's evidence about itself. Neither has an independent check, a comparison between candidates or an
agreement count. That is the gap for arm B.

## 2. Budget: what "same GPU, same wall clock" means here

A trial has ONE budget, whatever the arm does inside it:

* **Wall clock**: `wall_s` seconds from the trial's first session to the end of its last (attempts, verification,
  merge and finalisation included). The official time limit of the task is not changed; `wall_s` is chosen below
  it and the slot script refuses a budget that does not fit.
* **GPU**: the device is occupied by the same number of TASKS at once in every arm (4 in the protocol). An arm with k
  attempts runs k x 4 sequences in the same passes, not k times as long and not on a second GPU. A single agent
  leaves most of every forward pass unused (the measured throughput rose from one agent to 60-74 tok/s over wall at
  8-16 agents): the rows that arm B's attempts add are the "freed compute". What each trial really consumed is
  reported as `gpu_row_share_s` (attributed GPU seconds) next to the device time of the slot.
* Optional hard bounds, enforced by the orchestrator and tested: `token_budget` (generated tokens of ALL sessions of
  the trial together; tokens are granted to a session before it starts and settled when it ends, so sessions running
  at once cannot overdraw together) and `gpu_budget_s` (attributed GPU seconds of all sessions together, polled every
  `poll_s`; the overshoot is at most one polling period per running session). The protocol's primary comparison
  bounds wall clock and task concurrency; a strict equal-GPU-seconds variant is a decision for the owner (protocol,
  section 9).

Solved per GPU-hour is therefore reported against the single agent at its own best use of the device as well (arm
A16: 16 single agents at once), because per device-hour 4 tasks with 4 attempts each compete with 16 tasks with one.

## 3. The four arms

All arms are a harness option, off by default: `--ak mode=D --ak tts='{"arm":"B","k":4,"wall_s":3600}'`
(`scripts/run_terminal_bench.sh`: `TTS=...`). The mode's session options are used unchanged for every session.
Without `tts` the adapter does not import the module and sends the options it sent before (tested).

Common to all sessions of a trial: the same system prompt and the same request; what a session is told apart from
the task is `attempt_note`, a second user message directly after the request (new session option). With
`task_snapshot` (new session option) the first session declares its snapshot boundary after the request, so every
later session of the trial starts from system prompt + request and evaluates only its note. A different random
stream per session: `seed` = trial seed + a fixed multiple of the session's number (without it, sessions of one task
would all use the stream of agent 1, turn n). The trial seed is derived from the trial's name, so repeats differ.

| | A baseline | B parallel search | C generator / verifier | D strategy switch |
|---|---|---|---|---|
| Sessions | 1, in the container | k attempts at once, each in a sandbox made from the untouched container; then up to k verifiers (one per group of identical candidates), each in a COPY of its candidate's sandbox; at most one judge; at most one finalising session | solver in the container; verifier in a fresh copy of the container; on FAIL with concrete failures a further solver session in the container, told the failures; at most `rounds` (2) further solver sessions | attempt 1 in a sandbox; when stopped, attempt 2 in a NEW sandbox made from the untouched container, told what failed and to take a materially different approach; at most `switches` (2) restarts; the attempt that finishes is merged |
| Time | all of `wall_s` | attempts until 0.70 `wall_s`; selection until 0.92; merge and finalisation in the rest | each solver may use what is left minus one verification (0.15 `wall_s`); no further round with less than `min_attempt_s` left | an attempt that is not the last may use `slice` (0.5) of the time that is left; the last all of it (to 0.97) |
| Tokens (if bounded) | all | attempts share 0.70 of the budget equally (unused tokens return to the trial); verifiers at most `verifier_tokens` each, from what is left | as they come, within the trial's budget | each attempt but the last half of what is left |
| Shared by K/V prefix | system prompt (as before) | system prompt + request for every session after the first (snapshot, single flight with `HOUSHO_PREFIX_WAIT=1`); each attempt pays its whole trajectory, each verifier its note (the candidate's diff) and its own work | same; the further solver starts from system prompt + request, NOT from the first solver's context (sessions cannot be continued over HTTP) | same; the restart is from the snapshot after the request by construction, never from the failed trajectory |
| Isolation | - | sandboxes: file system, processes, IPC per attempt. Network: the container's (`net=shared`, default here), so that an attempt can do what a single agent can (downloads); local ports are then shared between attempts | the verifier cannot change the solver's files; with the shared network it can reach services the solver left running (it has to judge them) and could disturb them | as B, one attempt at a time |
| What reaches the container | everything, as always | only the chosen sandbox, merged at the end (`adopt`: files only; its processes are ended first). If the merged work had processes running, one short session in the container is told which and restarts what the task needs | the solver's work directly (no merge) | the finished attempt's sandbox, as B |
| Fallback | - | no sandboxes (not a local Docker container, helper fails) or running state in the container at the start: ONE attempt in the container, recorded as `fallback` | no sandboxes: solver without verification, recorded | as B |

What the prefix sharing is worth here, stated plainly: the request of a Terminal-Bench 4.1 task is 80-1,600 tokens
(instruction files of 319-6,463 bytes). Sharing it saves each further session that many prompt tokens once, well
under a second of GPU time, against trajectories of tens of thousands of tokens. The ~5x of the cooperative
workload came from large shared prefixes; independent attempts share almost nothing after the request. **Extra
attempts cost their whole suffix.** What makes them affordable is not sharing but the unused rows of the batch.

### Selection in arm B (the crux), exactly

Input: k attempts in k sandboxes. Nothing below uses a hidden test, a verifier directory, a test log or a solution;
a verifier session has what an agent working on the task has: the task statement, the candidate's files in its
environment, and the right to write and run its own checks.

1. **Candidates.** For each attempt: the sandbox's diff (paths added / modified / deleted anywhere in the file
   system, unified diff of text files), without caches and temporary files (`/tmp`, `/var/cache`, `__pycache__`,
   `node_modules`, ...); content hashes of changed non-text files. An attempt that changed nothing is not a
   candidate. No candidate: nothing is merged.
2. **Groups.** Candidates with the same signature (paths, kinds, sizes, text diffs, content hashes) are one group;
   its size is the candidate's *agreement*. One representative per group is verified (the first that ended by
   itself).
3. **Independent verification** (`select=verify`, default). Per representative one verifier session with a fresh
   context, in a sandbox that is a copy of the candidate's (new operation `create --from`; a candidate with more
   than `copy_max_mb` of changes is verified in place). Its note: it is not asked to do the task and must not fix
   anything; the candidate's changed paths, diff (cut at `patch_chars`) and closing report, the report marked as a
   claim; derive from the task statement alone what must hold; write and run its own checks under `check_dir`;
   leave an executable `run.sh` that repeats them; end with `VERDICT: PASS|FAIL` and `FAILURES:`. Parsing is
   strict: only the last verdict line counts; no verdict line, a session that did not end by itself, or PASS with
   listed failures is `unknown`, never PASS.
4. **Cross-verification** (`cross`, default on). Every verifier's `run.sh` is run on a fresh copy of EVERY
   candidate (no generation: commands only; suites are carried between sandboxes as a tar archive). (a) A PASS whose
   own suite fails on a clean copy of its candidate becomes `inconsistent` (= unknown). (b) A suite that passes on
   its own candidate is evidence about the others: `cross_pass` / `cross_fail` per candidate.
5. **Rank**, lexicographic, deterministic: verdict (PASS 2, unknown / inconsistent 1, FAIL 0); cross passes minus
   cross fails; ended by itself; agreement; fewer generated tokens; lower attempt number.
6. **Judge.** Only if the top candidates tie on the first two components: one session with a fresh context in a
   sandbox of the untouched container sees the task, the tied candidates' diffs, reports and verdicts, and ends with
   `CHOICE: n`. No readable choice: the rank stands.
7. The first of the rank is merged, also when its verdict is FAIL (there is no penalty for a wrong submission in
   this benchmark; the verdict is recorded as `chosen_verdict`).

Controls: `select=self` (steps 1, 2, 5 without verdicts: ended by itself, then agreement; generates nothing) and
`select=judge` (one comparative judging pass over all candidates, no execution).

### Known failure modes (not solved, only bounded or made visible)

* **Majority of wrong candidates.** Agreement is only the fourth key. With `select=self` a wrong majority wins
  (tested: it does); with verification a single verified candidate beats it (tested). If all verifiers are equally
  wrong, the majority still wins.
* **Verifier hallucinating success.** PASS without a suite, or with a suite that checks nothing, cannot be told
  from a real PASS by the verdict alone. Bounded by: the suite must pass on a clean copy (catches a PASS that
  contradicts its own checks), other verifiers' suites vote on the candidate (catches an empty suite if another
  verifier wrote a real one), and the verifier never sees its candidate's trajectory, only its result. Not caught:
  all verifiers writing weak suites; a verifier that derives the same misreading of the task as the solver (same
  model, same statement).
* **Suites that test one layout.** A suite written for candidate i may fail on a correct candidate j that chose
  other file names; cross failures then punish a valid alternative. Bounded only by counting suites that pass on
  their own candidate; the weight of cross evidence against verdicts is a development-set decision.
* **Verifier as a second solver.** A verifier may "repair" its private copy and report PASS; the repair is thrown
  away with the copy, the merged candidate is the unrepaired one. Its suite, run on a clean copy, catches part of this.
* **Substrate loss.** B and D merge files, not processes. A task whose result is a running service depends on the
  finalising session restarting it. A does not have this risk. The development stage measures it (A through the
  sandbox path, `{"arm":"B","k":1,"select":"self"}`, against A).
* **Shared network.** With `net=shared` two attempts binding the same local port collide; with `net=none` attempts
  cannot download what a single agent could. Neither is free.
* **Budget cuts.** In B every attempt runs at 1/k of the batch and stops at 0.70 of the wall budget: a task that a
  single agent solves late in its budget can be lost. In D the first attempt may be cut at half the time although
  it was on its way. These are the costs the comparison is about.
* **C's second solver starts cold.** It gets the request, the workspace as the first solver left it and the
  failures, not the first solver's context. A persistent session over HTTP (the runtime has `Runtime::ask`) would
  keep it; not built.
* **D's summary is not generated.** What failed is taken from the stopped session without a model call: how it
  ended, its first commands, its last failing commands, the runtime's error list, the paths it had changed. It can
  miss why the approach was wrong.

## 4. What was added

| Addition | Where | Default |
|---|---|---|
| Session option `attempt_note` (second user message after the request; kept with the request across compaction) | `AgentConfig::attempt_note`, `src/agent/agent.cpp`, `src/server/serve.cpp` | empty = off |
| Session option `task_snapshot` (snapshot boundary after the request on the first turn; the old boundary is kept if the tokenizer merges across the message boundary) | `AgentConfig::task_snapshot` | off |
| `stalls`, `stall_appends` in the ledger's per-agent counters (live) | `build_ledger` | additive |
| `session_features` in `/v1/stats` (`attempt_note`, `task_snapshot`): arms B, C, D refuse to run on a server that would silently ignore a note | `serve.cpp`, `Tts.run` | additive |
| Sandbox from a sandbox: `create <pid> <dir> --from <dir>` copies the other sandbox's upper layer (files, deletions, opaque directories, owners, modes, times; not processes) | `sbx_core.py`, `Sandboxes.create(k, base=)` | unused unless asked |
| `run_session_async(..., on_open=, watch=, poll_wait=)` | `housho_client.py` | unchanged without them |
| The arms, budgets, selection, accounting | `benchmarks/harness/housho_tts.py` | not imported without `tts` |
| Adapter option `tts` (JSON); per-trial record `housho_tts.json` | `housho_harbor.py` | off |
| `TTS=...` and `list:a,b,c` in `scripts/run_terminal_bench.sh` | | off |
| Task sets, power, report, slots | `scripts/tts_select_tasks.py`, `tts_power.py`, `tts_report.py`, `scripts/gpu_slot/tts/` | |

`tts` options (all in `housho_tts.DEFAULTS`): `arm`, `k`, `wall_s`, `token_budget`, `gpu_budget_s`, `seed`,
`attempt_share`, `verify_share`, `select`, `cross`, `strategies` (attempts 2..k get one of eight fixed generic lines
of attack that name no task, tool or language; off by default: seeds only), `rounds`, `verify_reserve`, `switches`,
`stall_limit`, `slice`, `min_attempt_s`, `net`, `finalize`, `finalize_tokens`, `verifier_tokens`, `task_snapshot`,
`patch_chars`, `copy_max_mb`, `cross_timeout_s`, `check_dir`, `poll_s`. An unknown option is an error.

Per-trial record (`housho-tts-1`): arm, configuration, seed, fallback; budget (wall, tokens, GPU seconds: budget,
used, every stop with its cause); per session role, sandbox, status, what stopped it, granted tokens, generated
tokens, prompt rows evaluated, tokens taken from a snapshot, rows, `gpu_row_share_s`, `gpu_step_s`, turns, tool
calls; totals and per-role sums; attempts, verification rounds, switches; the selection (candidates with signature,
agreement, verdict, failures, cross counts, rank key; the suite matrix; the judge; the choice and its reason);
sandbox operations. No transcript and no diff is stored in it.

## 5. Tests (CPU; 2026-12-25)

| Test | What ran | Result |
|---|---|---|
| `build/agent_prompt_golden` with the Muse file and with the Qwen file | every prompt the runtime builds, byte for byte, options off | identical to both golden files |
| `tests/tts_test.py` | the orchestration against a scripted server; sandboxes as directory copies; every command really runs where it was routed | 75 of 75 on 2026-12-25; 115 of 115 with sections 7-8 (`results/tts/tts_test.json`) |
| `tests/tts_mock_e2e.py` | the real server on the scripted engine, the real sandboxes in `python:3.12-slim` containers | 20 of 20 on 2026-12-25; 29 of 29 with sections 7-8 (`results/tts/tts_mock_e2e.json`) |
| `scripts/serve_mock_test.sh`, `tests/sandbox_isolation_test.py` (existing) | after the changes to the server, the client and `sbx_core.py` | 8 of 8 checks, 36 of 36 |
| `scripts/tts_report.py --selftest`, `DRY=1` of the slot scripts | arithmetic on synthetic rows; the slots' checks | ok |

What the two new tests show, by group: options off (the adapter sends exactly the mode's options and never loads
the module; a second session of a request starts from the system prompt's snapshot only); the options (the note is
in the model's context after the request; an older server is refused by the arms that need notes; the next session with the same request starts from system prompt +
request); isolation (two attempts write different content to the same path, each verifier reads its own
candidate's; the container is untouched until the merge and then holds only the chosen attempt's files); selection
(verified candidate against a wrong majority; the cheap rule follows the majority; a PASS contradicted by its own
suite; an empty suite outvoted by another verifier's; tie to the judge; unreadable judge to the rank); budgets
(tokens, wall clock, GPU seconds, nothing starts without budget; the real server stops at its grant); C (failures
reach the next solver, bounded rounds, unreadable verdict is not PASS); D (stopped at two stall verdicts, restart
from the untouched environment with the summary, bounded switches, time slice); accounting (the record's sums equal
the server's ledger records, two runs give the same numbers).

## 6. Not verified

* Nothing ran on the GPU: no arm has met the model. Whether Muse Glimmer follows the verifier's note (does not fix,
  leaves `run.sh`, ends with the verdict lines) is unknown; if it rarely does, most verdicts are `unknown` and
  selection degrades to the rank's later keys. The development stage of the protocol exists to find this out.
* `task_snapshot` on the native engine: the mechanism is the existing snapshot path (the stable-prefix rebuild
  already declares a second boundary), tested on the scripted engine only. With 4 tasks at once the server needs a
  snapshot place per task (`--snapshots` 10 in the slots); the eviction order under more tasks than places was not
  examined.
* The sandboxes with Harbor's own compose containers in a real trial (stated as untested in branch-isolation.md
  too); `net=shared` on images with their own network setup; the cost of `create --from` for candidates of several
  GiB (upper layers are copied file by file); disk use of 16 upper layers under `~/.cache/housho-sbx`.
* 16 task containers at once for A16 on this host (24 cores) with the tasks' CPU limits.
* The stall trigger of D needs a mode with `stall_turns` > 0 (mode D: 12); how often Muse sessions reach two stall
  verdicts inside the budget is not known.

## 7. Five arms: independent, flat sharing, hierarchical (added 2026-12-26)

The owner's comparison has five arms. They are configurations of the same orchestrator; two arms (`F`, `H`) and one
session option were added, no agent framework.

| Arm of the comparison | `tts` option | What its sessions share |
|---|---|---|
| 1 single agent | `A` | - |
| 2 independent parallel agents | `B`, k = 4, `task_snapshot` off, `select=self` | the system prompt (as every session of the server) |
| 3 flat sharing | `F`, k = 4 | system prompt + request + ONE scout's report: every attempt starts from the snapshot behind the report |
| 4 hierarchical cooperation | `H`, k = 4, `groups` = 2 | level 1 as arm 3; level 2 per group: + the group lead's plan; the two workers of a group start from the snapshot behind their plan |
| 5 hierarchical + independent verification + retry | `H`, `select=verify`, `retry=1` | as 4; each candidate is checked by a verifier session in a COPY of its sandbox (the arm's own check: nothing of the official verifier reaches any session); a failed chosen candidate gets one retry session in a copy, told the failures |
| 4b | 4 with `lead_reasoning=low` | as 4 (registered after arm 4's leads wrote no plan, see section 8) |
| 5b | 4b + verification + `rebut` + retry | as 5; plus ONE critic session in a further copy of the chosen candidate, told to argue against the verifier's verdict whichever way it went (`REBUTTAL: HOLDS / DEFECTS`); confirmed defects go to the retry, a rebutted FAIL is accepted without retry |

Mechanism, all existing engine paths: a level is a session option `shared_notes` (list of user messages after the
request; `AgentConfig::shared_notes`, 4 lines in `agent.cpp`, parsed in `serve.cpp`, announced in
`session_features`). The first session of a level declares its snapshot boundary after the last shared note; the
scheduler's existing longest-parked-prefix reuse (`try_reuse`) gives every later session of the level the K/V of
system prompt + request + notes. With the options off the prompts are byte-identical to both golden files.

Two things found while building it:

* **Single flight does not cover a level.** `HOUSHO_PREFIX_WAIT=1` holds back only sequences whose context starts
  empty. A session that starts from the system prompt's snapshot is not held, so k sessions of a new level opened
  together would each evaluate the shared notes themselves. The orchestrator therefore opens the first session of a
  level alone and the others when its ledger shows generated tokens (`_staggered`; at most `level_wait_s`).
  The engine was not changed.
* **A keep-alive shell under `tini` was taken for running state** (found by a GPU slot, see anomalies in section 8):
  the idle rule of `branch_sandbox.py` now also treats `sh -c sleep ...` / `tail -f /dev/null` as idle.

Roles and where the compute goes in 5b (time shares of the one budget, registered in addendum 2 before its first
run): scout until 0.12, two leads until 0.20, four explorers until 0.45, up to four verifiers until 0.70, the critic
until 0.83, the retry until 0.96, merge in the rest.

What sharing saves here, measured in the preliminary stage: see "Prompt rows / trial" in section 8. The shared
levels are a scout report of at most 6,000 characters and a plan; they are small against trajectories of
8,000-10,000 generated tokens per explorer. As stated in section 3, extra sessions are paid for by unused rows of
the batch, not by the shared prefix.

## 8. Preliminary five-arm stage on Terminal-Bench 4.1 development tasks (GPU, 2026-12-26): every arm at the floor

PRELIMINARY development measurements, not official scores; protocol addenda 1, 1a, 1b, 2 (all registered before the
runs they cover). Six development tasks at once (2 short, 2 medium, 2 long by declared expert hours), ONE budget of
1,500 s wall clock per trial, seed 1101, official sampling (1.0 / 0.95 / 64), one run per arm. MEASURED:

| Arm | Solved / attempted | Missing | Trial wall s (mean) | Generated tokens / trial | Prompt rows / trial | Device h | Solved / GPU-h |
|---|---|---|---|---|---|---|---|
| 1 single | 0 / 6 | 0 | 1,443 | 22,211 | 33,274 | 0.43 | 0 |
| 2 independent (k 4) | 0 / 6 | 0 | 1,382 | 43,254 | 55,963 | 0.40 | 0 |
| 3 flat sharing (k 4) | 0 / 6 | 0 | 1,383 | 37,322 | 59,696 | 0.40 | 0 |
| 4 hierarchical (k 4, 2 groups) | 0 / 6 | 0 | 1,381 | 40,356 | 50,926 | 0.40 | 0 |
| 5 hierarchical + verify + retry | 0 / 6 | 0 | 1,158 | 34,534 | 47,963 | 0.35 | 0 |
| 4b (leads at low reasoning) | 0 / 6 | 0 | 1,382 | 39,551 | 56,068 | 0.40 | 0 |
| 5b (+ critic, shares from the measured verifier cost) | 0 / 6 | 0 | 877 | 27,382 | 46,341 | 0.41 | 0 |

48 trials with the superseded slot, 42 counted: 0 solved. **Nothing can be ranked at a floor**, and 0 of 6 against
0 of 6 is not evidence that the arms are equally capable. The equal-token comparison of this stage (T = 16,500)
was registered and then WITHDRAWN before it ran (addendum 3): it would have added floor results.

What the stage did measure (MEASURED, single runs):

* **Throughput is not success.** The four-session arms generated 1.7-1.9 times the single agent's tokens in the
  same wall time on the same GPU and solved the same number of tasks: none.
* **Roles as built did not function inside 1,500 s.** Scouts ended with a report in 3-4 of 6 trials. Leads wrote
  0 plans of 12 in arms 4 and 5 (they spent their cap of 2,500 tokens reasoning), 4 of 12 at low reasoning
  strength (4b, 5b). Arm 5's 11 verifier sessions were all cut by their time share before a verdict (about 11
  tokens per second per session with 18 sessions generating); in 5b, with a wider verification share, 1 of 5
  verdicts was readable, the critic confirmed defects once, one retry ran and was not merged; in 4 of 6 trials of
  5b no explorer had changed anything in its 375 s and the trial ended after 676 s of its 1,500 s.
* **Sharing saved little here.** Shared levels are a report of at most 6,000 characters and a plan; trajectories
  are 8,000-10,000 generated tokens per explorer plus their tool output.

Conditions of every slot (MEASURED): start at 68 C after 61-131 s of cool-down from 75-83 C (cold), 85 C maximum,
84 C steady; SM clock 1,410 MHz at the start, mean under load 1,062-1,104 MHz, steady 1,057-1,130 MHz, minimum
525-735 MHz (thermally throttled for nearly the whole slot: 117-148 of 118-149 samples under load at 83 C or
more); 177-182 W under load; peak VRAM 59,137 MiB; 0 server error lines; 0 sandbox operations failed; no helper
container left. Figures: `figures/tts_pre_solved.png`, `tts_pre_tokens.png`, `tts_pre_conditions.png`; numbers:
`results/tts/pre/`.

Anomalies: (1) in arm 2's first slot one task ran as a single attempt in the container because the keep-alive
shell under `tini` was taken for running state; lane stopped, cause reproduced on the CPU, idle rule fixed, slot
repeated (the first is in no table); (2) one arm 1 trial ended "stopped (output limit)"; (3) leads without plans
and verifiers without verdicts, above.

## 9. Redesign after the floor (2026-12-26): calibration, Adaptive Fork

The owner's redesign follows the floor results above (it was not planned before them): no further large comparison
at 0 of 6; first a budget and difficulty at which the single agent succeeds at 30-70 %; then the single agent as
the base, forked only when needed. Protocol addenda 3, 3a, 3b.

### 9.1 Calibration (existing evidence, then one slot)

Existing runs of other branches on the 8 pilot tasks (Terminal-Bench 2.0, development only; 152 trials in 15 runs
with differing engine settings) had the single agent at 32 % within 1,800 s over all 8 tasks, 52 % over the five
tasks ever solved, and solved trials ended late (most after 1,200 s). The calibration set is the six pilot tasks
whose official agent limit is at least 1,800 s; budget 1,700 s (100 s inside the smallest official limit); six
tasks at once; the session options of the earlier pilot runs without their token bound.

MEASURED (slot C1, seed 1101, one run): **4 of 6 solved** (medium 3 of 3, hard 1 of 3); the solved trials ended
after 1,004-1,374 s having generated 8,394-16,002 tokens. Cuts of the same run (ARITHMETIC, exact for wall clock
because the agent is not told its budget): 1 of 6 within 1,100 s, 4 of 6 within 1,400 s. By the registered rule
W\* = 1,700 s, T\* = 15,000 generated tokens, G\* = 280 attributed GPU seconds; arm A cut at T\* or G\*: 3 of 6.
One run of six trials: the true rate may well lie outside 30-70 %.

### 9.2 Adaptive Fork: what it is

The single agent, with session option `adaptive_fork` (default off; with it off prompts are byte-identical to the
golden files). On a trigger the runtime forks the agent's inference state at the turn boundary, using the existing
budgeted fork ([budgeted-thought-fork.md](budgeted-thought-fork.md)):

| Requirement | How it is met | Reused / new |
|---|---|---|
| fork the inference state, not the prompt | context fork: shared attention pages, a copy of the recurrent state; branches inherit the agent's tokens without evaluating them | reused (`Scheduler::create(from)`) |
| triggers without judge calls | identical failure 3 times (exit status + last output line); 5 failures since the last passing check, or 8 turns without progress ending in a failure; the agent's own `FORK: approaches / decompose / verify` line | new (`Agent::run`, about 60 lines) |
| different hypotheses per branch | plan of `<hypothesis> || CHECK: <check>` lines: one generation of at most 270 tokens from a copy of the agent's state, or the agent's own lines (then no generation); fewer than two usable lines: no fork | reused; agent-supplied lines new |
| concentrate / prune | checkpoints with successive halving inside a hard token bound; an attempt that ends with its own check passing ends the others at their next turn boundary | reused; early end new |
| never combine K/V of two histories | ONE branch is adopted (its sandbox becomes the environment, the agent continues in that branch's context) or none (findings and patches return as text); `decompose` never adopts | reused; decompose new |
| file isolation | every branch in a branch sandbox (OverlayFS copy of the environment, own processes and IPC); no fork without one or with running state | reused |
| independent verification | a checker agent with an EMPTY context in a sandbox copy of the finished work; only verdict and failure lines return to the agent | new (`Runtime::independent_check`) |
| budgets tracked apart | wall clock, generated tokens, prompt rows, attributed GPU seconds per trial from the server's ledger; per branch generated tokens and GPU seconds, adopted or not | reused ledger; record new |

Known limits, stated before any result: the triggers see only command failures (a wrong approach that fails
silently never forks); the marker depends on the model choosing to write it; branch checks are the agent's own
commands (the rule evaluator cannot tell a meaningful check from `true`); while branches or the checker run, the
agent itself waits, so a fork costs wall time even when its rows are free; tasks with running state never fork.

CPU tests: `tests/af_mock_e2e.py` 48 of 48 (46 of 46 for the binary of arms C and D) (the real server on the scripted engine, real sandboxes). Plumbing
check on the GPU (X0, 2 other pilot tasks, 700 s, thresholds lowered, in no table): one fork of 3 branches on the
native engine, each inheriting 6,179 tokens, 2 checkpoints, 2 eliminated, 10,000 generated tokens in 248 s, none
adopted; no server error, no failed sandbox operation; the independent check did not get to run there.

### 9.3 Results of the redesigned comparison (GPU, 2026-12-26/27, PRELIMINARY)

Six pilot development tasks (3 medium, 3 hard), six trials at once, official sampling, one run of six trials per
row. MEASURED unless marked. Rewards come from the official verifier after the agent has ended; nothing of it
reaches an agent. The three budget conditions are separate tables and must not be merged. Full aggregates:
[results/tts/af/summary.md](../results/tts/af/summary.md), figure `figures/tts_af_solved.png`.

**Equal wall clock, W\* = 1,700 s**

| Arm | Seed | Solved / attempted | medium | hard | Trial wall s (mean) | Generated tokens | Generated per solved trial | Prompt rows | Device h | Solved / device h | Attributed GPU h | Solved / attributed GPU h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A single agent | 1101 | 4 / 6 | 3 / 3 | 1 / 3 | 1,377 | 90,389 | 12,416 | 375,893 | 0.48 | 8.25 | 0.471 | 8.5 |
| A single agent | 2202 | 4 / 6 | 3 / 3 | 1 / 3 | 1,470 | 98,521 | 14,412 | 396,778 | 0.57 | 7.06 | 0.471 | 8.5 |
| B fixed hierarchy (4b) | 1101 | 0 / 6 | 0 / 3 | 0 / 3 | 1,594 | 169,194 | n/a | 603,586 | 0.48 | 0.00 | 0.456 | 0.0 |
| C Adaptive Fork | 1101 | 2 / 6 | 2 / 3 | 0 / 3 | 1,609 | 84,969 | 18,509 | 292,431 | 0.50 | 4.03 | 0.471 | 4.2 |
| D Adaptive Fork + independent check | 1101 | 2 / 6 | 2 / 3 | 0 / 3 | 1,648 | 83,526 | 20,012 | 322,565 | 0.50 | 4.02 | 0.471 | 4.2 |
| C2 Adaptive Fork, revised (exploratory) | 1101 | 2 / 6 | 2 / 3 | 0 / 3 | 1,498 | 95,524 | 17,232 | 350,052 | 0.50 | 4.02 | 0.471 | 4.2 |
| C2 Adaptive Fork, revised (exploratory) | 2202 | 4 / 6 | 3 / 3 | 1 / 3 | 1,398 | 86,965 | 12,619 | 343,196 | 0.59 | 6.75 | 0.471 | 8.5 |

Device hours include the time until the last container ended and differ between slots for that reason; attributed
GPU hours are equal because six trials share the device for the same 1,700 s. ARITHMETIC over the two seeds:
A 8 of 12, C2 6 of 12.

**Equal generated tokens, T\* = 15,000 (seed 1101)**

| Arm | Solved / attempted | medium | hard | Trial wall s (mean) | Generated tokens | Generated per solved trial | Prompt rows | Solved / device h | Solved / attributed GPU h |
|---|---|---|---|---|---|---|---|---|---|
| A single agent: ARITHMETIC, the measured W\* run cut at 15,000 | 3 / 6 | | | | | | | | |
| C2 (fork bound 0.5 x T\*) | 3 / 6 | 2 / 3 | 1 / 3 | 1,206 | 82,094 | 13,440 | 297,177 | 5.13 | 6.5 |

**Equal attributed GPU seconds, G\* = 280 s (seed 1101)**

| Arm | Solved / attempted | medium | hard | Trial wall s (mean) | Generated tokens | Generated per solved trial | Prompt rows | Solved / device h | Solved / attributed GPU h |
|---|---|---|---|---|---|---|---|---|---|
| A single agent: ARITHMETIC, the measured W\* run cut at 280 s | 3 / 6 | | | | | | | | |
| C2 | 2 / 6 | 1 / 3 | 1 / 3 | 1,272 | 76,938 | 10,086 | 335,941 | 4.20 | 4.5 |

Arm A was not run under T\* or G\*; its rows are cuts of another run and are not a like-for-like measurement.

**Forks, and what they cost**

| Slot | Forks (trials) | Trigger | Branches | Adopted | Findings only | Outcome not recorded | Generated in forks | Not adopted: tokens / GPU s | Outcome not recorded: tokens / GPU s | Solved with / without a fork |
|---|---|---|---|---|---|---|---|---|---|---|
| C, W\*, 1101 | 0 | - | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 2 |
| D, W\*, 1101 | 1 (1) | unknown_cause | 3 | 0 | 1 | 0 | 14,999 | 14,747 / 288 | 0 / 0 | 1 / 1 |
| C2, W\*, 1101 | 2 (2) | unknown_cause 1, not recorded 1 | 6 | 1 | 0 | 1 | 14,669 | 5,137 / 80 | 7,130 / 110 | 1 / 1 |
| C2, W\*, 2202 | 0 | - | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 4 |
| C2, T\*, 1101 | 3 (3) | unknown_cause 2, not recorded 1 | 9 | 1 | 1 | 1 | 16,318 | 7,237 / 120 | 7,498 / 156 | 2 / 1 |
| C2, G\*, 1101 | 1 (1) | not recorded | 3 | 0 | 0 | 1 | 9,426 | 0 / 0 | 9,426 / 106 | 0 / 2 |

Seven forks in 36 Adaptive Fork trials (0 of 6 with the registered thresholds of arm C, 1 of 6 in D, 6 of 24 with
the lower thresholds of C2); two branches adopted, both in rstan-to-pystan, a task arm A also solved in both of its
runs. No fork was asked for by the agent (`FORK:` line: 0 in every session whose counters exist), no identical
failure repeated (longest run 1), no fork was refused for budget, isolation or running state in the sessions whose
counters exist. Independent checks (arm D only): 2, both PASS, 4,358 generated tokens, 558 s of wall clock during
which the agent waited; neither changed an outcome (both trials were solved).

**Missing counters (found after the runs; a defect of the record, not of the runs).** A session stopped from
outside (wall clock, GPU budget: 23 of the 36 Adaptive Fork trials) is read by the harness while it still runs,
and its result then holds no counters. Triggers, failing commands seen, refusals, adoption and checks are
therefore MISSING for those trials, not zero; the first version of the aggregate printed them as zeros and has
been corrected (`scripts/tts_af_report.py`). The server's ledger is complete for every trial, so the number of
forks, their branches, tokens and GPU seconds above are complete; for three forks (column "outcome not recorded")
it is not known whether a branch was adopted or whether the fork was cut by the stop. Consequence: "failing
commands the triggers saw" (1 to 6 per slot) covers only the 13 sessions that ended by themselves or by the token
budget, and a trigger that was due and refused in a stopped session would not be visible. The fix (the harness
asks for the result after the stop) is not made here because no GPU time is left to use it.

**Conditions.** Every slot: 0 server log lines with an error, no failed sandbox operation, no fallback, no missing
reward, exit 0. GPU: start at 68 C after cool-down (two slots started colder: 56 C and 40 C; one at 68 C without
waiting), maximum 85 C (86 C in the G\* slot), steady 84 C, 155-168 of 159-170 samples under load at or above
83 C, i.e. the whole comparison ran in the throttled steady state; clock under load 1,032-1,160 MHz of 1,410; about
180 W; peak memory 59,137 MiB. Binaries: arm A seed 1101 `2b71f414...`; B, C, D `faa9ea9a...`; arm A seed 2202 and
all C2 `15532355...` (prompts byte-identical with the option off, but three binaries are in the wall-clock table).

**What this shows, and what it does not.**

* MEASURED: the single agent solved 4 of 6 at both seeds (the same four tasks). The fixed hierarchy solved 0 of 6
  with 1.9 times the generated tokens and 1.6 times the prompt rows. No Adaptive Fork run solved more than the
  single agent under any budget; no task was solved by an Adaptive Fork arm that the single agent did not solve;
  the two hardest tasks (dna-assembly, install-windows-3.11) were solved by nobody (0 of 9 slots).
* MEASURED: at these settings forks are rare, and when they happen 60-100 % of their tokens go to branches that
  are not adopted or whose outcome is unknown.
* NOT shown: that Adaptive Fork is worse than the single agent. C never forked and still solved 2 of 6 where A
  solved 4 of 6, and C2 gave 2 of 6 and 4 of 6 at two seeds: runs of six trials differ by this much without any
  fork, so no ordering of A, C, D, C2 follows. Equally NOT shown: that they are equal.
* NOT shown: any gain in what can be solved from spending shared-prefix savings on forks. HYPOTHESES for why: the
  harness signals rarely fire because the agent's failures are mostly not failing commands with a visible exit
  status (unverified: the counters are missing for most sessions); the agent never writes the marker; on the two
  unsolved tasks the limit is not the choice among approaches; a fork makes the agent wait (200 s for 7,539 tokens
  in the one fork with a full record) inside a 1,700 s budget.
* Speed is not ability: on the synthetic cooperative workload shared prefixes cut wall time per assignment several
  times over; on independent real agents the measured effect of sharing was small (single flight on/off, pair 1:
  6 of 16 against 6 of 16 solved), and here the system that shares most (B) solved least.

**GPU time used by this work:** about 8.8 of the 10 hours (script time, cool-down included): five-arm stage 3.7,
calibration 0.52, plumbing 0.23, E1 1.55, F1-F4 2.79.

**Not run:** the 51 evaluation tasks; stages 0-3 of the original protocol; P2-P4; Q2-Q4 (withdrawn); arms A, B, D
under T\* and G\*; arm B, C, D at a second seed (E2-E4 replaced by F1-F4, addendum 3c); arm 5/5b on the pilot
set; any run with the counters of stopped sessions recorded.

**Decisions left to the owner:** GPU hours and number of seeds for a comparison that can rank arms (with 6 trials
and 4 of 6 against 2 of 6 between identical-behaving runs, several tens of trials per arm are needed); whether to
pursue Adaptive Fork at all before the trigger problem is understood (first step: record counters for stopped
sessions and measure how often each signal is near its threshold, CPU and one slot); trigger thresholds and the
fork bound; whether the marker paragraph in the system prompt is acceptable given that it was never used; budget
per task against the 60-minute slot limit; source of harder development tasks on which the single agent is at
30-70 % for reasons a fork could address; a strict equal-GPU variant in which arm A is actually run under G\*;
network of branch sandboxes.
