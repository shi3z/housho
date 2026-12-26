# Single-flight prefix grid (`HOUSHO_PREFIX_WAIT=1`), GPU, 2026-12-25

`grid.csv` is made by `scripts/singleflight_grid_table.py` from the slot logs `../slot_logs/3zzb3_int_singleflight_grid_a.sh.log`
(harness system prompt 3,160 tokens; 2K), `3zzb4_..._grid_b` (8K, 16K), `3zzb5_..._grid_c` (32K). Test:
`tests/prefix_wait_test.cpp --only-sweep`, n contexts submitted at once, each = common prefix + its own suffix of
64-68 tokens, 16 tokens generated, GREEDY (a numerical identity check, not agent sampling). All values MEASURED
unless the column says otherwise.

**Thermal state of these runs: temperature known, clock NOT known.** Every block started at <= 68 C and ended at
83 C. The logs sample `clocks.sm` only before a block and after its process has ended, when the GPU is idle: the
1,410 MHz in every sample says nothing about the clock DURING the block, and no throttle reason was recorded. Other
runs of this GPU with samples during load show 600-1,250 MHz at 83-84 C, so throttling inside the longer blocks is
likely but was not measured in those logs; within one block the first run after cooling is the fastest (see the
32K one-context cell below, where the clock during load WAS sampled). Scripts from `3zzb5z` on sample during load.

**Which system prompt.** `harness` (3,160 tokens) is the agent runtime's system prompt with the `AgentConfig`
defaults: remote workspace, reasoning strength xhigh, memory tools, and `can_spawn` = true (the tools and
instructions for posting plans to workers are declared). The 2,415 tokens of the census, of `3zza` and of every
Terminal-Bench run are the same prompt as a server session with `agents` = 1 renders it (`can_spawn` = false; the
benchmark adapter's sessions; everything else default) - verified on the tokenizer: 2,415 against 3,160.

**32K, one context: 50.8 s with the switch on, 40.3 s off in grid c - thermal state, not the wait path
(MEASURED, `3zzb5z`).** In grid c the off run came first, right after cooling, and the on run second in the same
hot process. Measured again with one arm per process, each started at 68 C, order off, on, on, off: time to first
token 40.38 / 40.37 / 40.62 / 40.38 s for the identical 32,832 rows. The switch adds nothing
with one context. The same log shows the clock DURING load: 1,410 MHz only at the start, 1,230-1,365 MHz from 74 C
on with throttle reason 0x4 (software power cap), and 0x20 (software thermal slowdown) once 84-85 C is reached
after about 35 s. So every block of the grid longer than about half a minute ran partly thermally throttled.

**Startup prefix precomputation and snapshot persistence: NOT built (decision 2026-12-25).** Measured: the first
agent's time to first token with the 3,160-token prompt is 2.113 s, of which about 2.0 s is the prefix (2,415
tokens: about 1.5 s, interpolated between the 2,048- and the 3,160-token cells); with single flight N agents starting together pay it once (8 agents 2.5 s, 32: 6.1 s, 256:
24.4 s until all started, the rest being their own suffix rows). Precomputing after model load would save that 1.5-2
s once per server start (and once per day, when the date in the prompt changes), against a model load of about a
minute; persisting the snapshot to disk would save the same 2 s and would need checks of model weights hash,
tokenizer, K/V format and precision, page layout, positions and engine build, rejecting on any mismatch. The effect
is too small for the risk; neither is implemented. The prompt also depends on the session's options, which the
server only knows when a session is created.

| column | meaning |
|---|---|
| `prefix`, `prefix_tokens` | `harness` = the agent runtime's system prompt with default options, else the length; tokens of the common prefix |
| `n` | contexts submitted at once |
| `uncached_run` | which switch-OFF run exists for the cell: `full` = all n contexts; `first_K` = only the first K contexts of the same load (time and rows of the full uncached run are NOT measured for this cell); `none` |
| `submitted` | prompt tokens submitted by the n contexts (logical) |
| `evaluated` | prompt rows the GPU evaluated with the switch on (physical) |
| `prefix_evaluations` | (evaluated - suffix tokens) / prefix tokens: how often the common prefix was constructed (1.0 in every cell) |
| `base_kind`, `base_rows` | `measured`: rows of the full switch-off run; `arithmetic`: = `submitted` (no full switch-off run) |
| `waits`, `hits`, `takeovers`, `timeouts` | contexts that waited for the construction / were served by its snapshot / became creator after the creator left / gave up waiting |
| `ttft_p50`, `ttft_p95`, `ttft_max`, `wall` | seconds from submission to first generated token with the switch on (`ttft_max` = time until all contexts started); `wall` = until all 16 tokens of every context |
| `base_n`, `base_ttft_p50`, `base_ttft_max`, `base_wall` | the switch-off run that exists: its number of contexts and its times. With `uncached_run` = `first_K` these are times of K contexts, NOT of n |
| `equal` | every reply of the switch-on run equals the switch-off run's (all n when `full`, the first K otherwise) |
| `kv_positions`, `base_kv_positions` | positions of K/V in use while all contexts are alive, switch on / full switch-off run (empty without one) |
| `global_gb`, `global_saved_gb`, `global_share` | global-layer pool: bytes in use, bytes not allocated because pages are shared, share ratio = saved / (in use + saved); `local_*` the same for the sliding-layer pool |

Earlier run `3zza` (prefix 2,415): cases (creator cancelled / released / paused, time-out, no snapshot, one token
different, offset, nested) pass; 8 and 32 contexts equal to uncached; its 128-context cell is INVALID (the
switch-off run passed the test's 120 s deadline) and is not in this table.

## Checks for the default (2026-12-25; logs `3zzba`, `3zzbb`, `3zzbc`, `3zzbcc` in `../slot_logs/`)

| check | result |
|---|---|
| memory pressure: ring + host tier, waiters present while pages are evicted (`3zzba`, two pool sizes) | pass: 15 waits, 15 hits, 0 takeovers / timeouts, replies equal, engine evictions 142 in the smaller pool |
| 128 contexts with a FULL uncached run (the cell that was invalid in `3zza`) | pass: 10,860 of 317,565 rows evaluated, 127 waits = 127 hits, all started after 12.2 s (uncached: 285.5 s), replies equal |
| 256 / 512 / 1,024 contexts, harness prefix 2,415 (`3zzbc`) | pass: 19,309 / 36,204 / 69,997 rows of 0.64 / 1.27 / 2.54 M submitted; every waiter a hit; all started after 13.8 / 26.6 / 55.9 s |
| 64K common prefix, fixed bound of 60 s (`3zzbb`) | **FAIL**: the creator needs 135 s for 64,000 tokens; after 60 s the 7 waiters gave up and all 8 evaluated the prefix in parallel; the 600 s deadline passed |
| 64K common prefix with `HOUSHO_PREFIX_WAIT_PROGRESS=1` (`3zzbcc`, binary v23) | pass: 8 contexts 64,525 of 512,525 rows, 7 hits, wait 153 s, all started after 156 s; 64 contexts 68,222 of 4,100,222 rows, 63 hits, all started after 173 s; replies equal to the uncached context; 54.5 GB of global K/V not allocated at 64 |
| creator evicted while waiters wait | cannot be forced deterministically; covered by the pressure case (evictions while waiting) and the pause / cancel / release cases of `3zza` |
| sharing scope (CPU, scripted engine) | pass: one construction per scope, a snapshot of another scope refused (`scope_denied`) |

Consequence of the 64K failure: the bound of a wait now counts from the creator's last evaluated pass
(`HOUSHO_PREFIX_WAIT_PROGRESS`), so a long prefix that is advancing is waited for and only a creator that stands
still is given up on after `HOUSHO_PREFIX_WAIT_MAX_S` (60).

**Default since 2026-12-25 (tag `muse-singleflight-default-20261225`)**: for Muse Glimmer `HOUSHO_PREFIX_WAIT` and
`HOUSHO_PREFIX_WAIT_PROGRESS` are ON; `=0` switches each off. The old model's default is unchanged (off). CPU checks
on the default build: prefix_wait_test (scripted) ALL PASS, agent_tier_test, sched_policy_test, serve_mock_test,
chat_format_test 106 / 106, agent prompt goldens of both models IDENTICAL. Not yet measured: on / off in real agent
load at 8 and 16 agents under the official sampling (runs `3zzbd`, `3zzbe` against the queued on-runs).

## Ownership of a prefix in flight (2026-12-26, commit 25c9dad)

What the code guaranteed already, and the evidence:

| requirement | before 25c9dad | evidence |
|---|---|---|
| at most one creator per prefix | yes: `in_flight` holds one entry per (scope, tokens, length), rebuilt every pass on the scheduler thread | every single-flight case: prefix evaluated once (`3zzba`-`3zzbcc`, CPU list) |
| transitions are atomic | yes: one thread decides inside one pass; no lock is released between "creator gone" and "next creator entered" | code: `Scheduler::step()`, hold loop |
| creator cancelled / released / paused / out of memory: the right moves to exactly one waiter | yes (oldest waiter, same pass) | CPU and GPU cases "creator cancelled / released / paused": takeovers 1 |
| ... and the others wait for the NEW creator's progress | NO: they compared their wait with the new creator's submission time and all gave up at once | GPU `3zzbe4`: takeovers 1, time-outs 14; fixed in 2cb4292+ (`3zzbf1z2`: time-outs 0) |
| a long prefix that advances is never given up on | yes since the progress bound (`3zzbcc`, 64K) | CPU case "creator advances, bound 5 passes" |
| creator stands still (admitted, no progress): safe hand-over | NO: every waiter timed out and evaluated the prefix alone | CPU case "creator STANDS STILL": old behaviour 15 time-outs |
| late notification from a former creator | partly: a snapshot is matched by tokens and scope, so one parked late is valid; a park FAILURE of a former creator switched sharing off for 5 s | code |
| all waiters cancel: no unneeded computation | yes: the creator evaluates the prefix for its own job; with it cancelled too, nothing is left to run | CPU case: 576 rows of a 1,024-row prefix, then nothing |

Added (no new table or thread; three fields per context, one counter map):

- hand-over: a creator that did not advance for `HOUSHO_PREFIX_WAIT_MAX_S` is deposed and exactly ONE waiter (the
  first to notice) becomes the creator; the others keep waiting, measured against it (`prefix_wait_handovers`);
- epoch: `pfx_epoch_` counts the creators of a prefix; a park failure reported by a former creator is ignored
  (`prefix_wait_stale_reports`);
- progress is stamped only by an evaluated pass or by becoming the creator (`pfx_progress`, no longer `touch`);
- test tools: `HOUSHO_PREFIX_WAIT_VCLOCK=1` (the bound counts passes), `Scheduler::test_stall()` (injected stall),
  `HOUSHO_PREFIX_WAIT_TEST_OLD=1` (the old behaviour, to show the tests catch it).

Deterministic CPU reproduction (`build/prefix_wait_test_mock <gguf> --n 16`, three runs each, identical):

| case (16 contexts, prefix 1,024, bound 5 passes) | old behaviour | 25c9dad |
|---|---|---|
| creator cancelled after the waiters waited longer than the bound | takeovers 1, time-outs 14, 16,686 rows, 0 from a snapshot: FAIL | takeovers 1, time-outs 0: pass |
| creator stands still | hand-overs 0, time-outs 15, 17,182 rows: FAIL | hand-overs 1, time-outs 0, 14 from the new creator's snapshot: pass |
| whole list | FAILED (6 checks) | ALL PASS |

GPU regression of this build (binary v27 = 25c9dad, 2026-12-26; logs `3zzbf2a`, `3zzbf2a1` in `../slot_logs/`):

| part | result |
|---|---|
| case list, defaults, strict page table + poison, 128 rows per pass (`3zzbf2a1`) | ALL PASS. Creator cancelled after the bound: takeovers 1, time-outs 0, 14 of 15 from the new creator's snapshot, 4,813 rows. Creator stands still: hand-overs 1, time-outs 0, 14 from the snapshot. All cancelled: evaluation stopped at 1,408 of 2,415 prefix rows |
| the same with the old behaviour (`HOUSHO_PREFIX_WAIT_TEST_OLD=1`) | FAILED (11 checks) as expected: creator cancelled - takeovers 1, time-outs 14, 38,623 rows; creator stands still - hand-overs 0, time-outs 15, 39,694 rows |
| memory pressure, ring + host tier, 2 GiB pool (`3zzbf2a`) | pass: 62,989 rows against 99,214, wall 7.0 s against 37.5 s, 15 waits / 15 hits, no time-out, replies equal |
| 64K common prefix x 8, nothing set (`3zzbf2a`) | pass: prefix evaluated once (64,525 of 512,525 rows), 7 waits / 7 hits, no time-out, replies equal, all started after 151.9 s |
| CPU on the same tree | prefix_wait_test ALL PASS, chat_format_test 106 / 106, prompt goldens of both models IDENTICAL (281,788 and 365,662 bytes), agent_tier_test, sched_policy_test, serve_mock_test |

Note on `3zzbf2a`: its first two parts ran with 1,024 rows per pass, where the creator finishes the 2,415-token prefix
in 3 passes (the prefill chunk only applies when decoding rows are present), so the cancel and the stall arrived
after the prefix was parked and 4 virtual-clock checks failed without exercising a hand-over; `3zzbf2a1` repeats
them with 128 rows per pass. A set-up flaw of the test, not a wrong result.

**Tag `muse-singleflight-ownership-20261226`** = 25c9dad (new; `muse-singleflight-default-20261225` is not moved and
still names the commit with the takeover fault).

## Real agents, single flight on against off: pair design (registered 2026-12-26 08:16, before the on-runs)

DEVELOPMENT measurements, not official scores. 16 agents, the 8 pilot tasks x 2, official sampling, context budget
48,000, server binary `bin_serve13` for every run (it has the fixed 60 s bound, not the progress bound), the same
launcher command, options and hard wall limit (3,240 s) as `muse_sf_p16_off` (run 2026-12-25, 6 / 16 solved, 10
agent time-outs). The launcher has no seed option: the sampler seeds are whatever the server draws, so "same seed"
is NOT controlled and run-to-run variation is part of every difference. Three pairs planned, order off1 (done),
on1, on2, off2, off3, on3 (slots `3zzbf1z3`, `3zzbf2c`, `3zzbf2c1`, `3zzbf2c2`, `3zzbf2c3`; queue order after renaming on1, off2, off3, on3, on2); the number actually run
is stated with the result.

Reported per run and per arm (mean and range): solved, agent time-outs, completion time of the trials, share of
prompt rows evaluated again, generated tokens, solved per GPU-hour, wait of a request for its first pass. Two
comparisons, kept apart: (W) equal wall-clock budget = the runs as they are; (T) equal generated-token budget =
trials finished by the time the run had generated the smaller of the two arms' totals (arithmetic from the
30 s statistics samples and the trial end times). Time-outs get a breakdown of where the wall time went
(`scripts/time_budget.py`). Speed and solved counts are separate axes: a difference in solved tasks between small
samples is not read as a difference in reasoning ability, and no difference is not evidence of equality.

### Results: all 6 planned runs = 3 pairs (2026-12-26 22:25; logs `3zzbe`, `3zzbf1z3`, `3zzbf2c`, `3zzbf2c1`-`3zzbf2c3`)

DEVELOPMENT measurements, not official scores. Order as run: off 1, on 1, off 2, off 3, on 3, on 2.

(W) equal wall-clock budget, as run:

| run | solved | agent time-outs | wall s | generated | prompt rows | evaluated again | reused from snapshots | solved / GPU-h | tok/s wall | ms/step | agent time mean / p50 s | wait for a pass per trial s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| off 1 | 6 / 16 | 10 | 2,418 | 174,038 | 655,841 | 30.4 % | 74,009 | 13.73 | 72.0 | 101.4 | 1,642 / 1,801 | 0.3 |
| on 1 | 6 / 16 | 9 | 2,478 | 182,590 | 630,641 | 24.9 % | 77,214 | 13.30 | 73.7 | 94.4 | 1,645 / 1,738 | 0.3 |
| off 2 | 6 / 16 | 9 | 2,548 | 171,731 | 633,122 | 25.0 % | 72,963 | 13.39 | 67.4 | 106.3 | 1,714 / 1,802 | 0.2 |
| off 3 | 3 / 16 | 11 | 3,042 | 193,003 | 727,842 | 27.7 % | 82,961 | 6.24 | 63.4 | 108.5 | 1,822 / 1,800 | 0.3 |
| on 3 | 5 / 16 | 10 | 2,431 | 183,976 | 674,953 | 31.0 % | 87,481 | 11.28 | 75.7 | 99.5 | 1,600 / 1,800 | 0.3 |
| on 2 | 7 / 16 | 9 | 2,289 | 189,119 | 593,045 | 23.8 % | 71,145 | 15.99 | 82.6 | 94.5 | 1,608 / 1,773 | 0.2 |
| off, mean (range) of 3 | 5.0 (3-6) | 10.0 (9-11) | 2,670 (2,418-3,042) | 179,591 | | 27.7 % (25.0-30.4) | | 11.1 (6.2-13.7) | | | | |
| on, mean (range) of 3 | 6.0 (5-7) | 9.3 (9-10) | 2,399 (2,289-2,478) | 185,228 | | 26.6 % (23.8-31.0) | | 13.5 (11.3-16.0) | | | | |

(T) equal generated-token budget (ARITHMETIC from the 30 s samples, T = 171,731 tokens, the smallest total; a
trial counts when its agent had ended by then): off 1 after 2,312 s, 15 ended, 6 solved; on 1 after 1,971 s, 14
ended, 6 solved; off 2 at its end, 16 ended, 6 solved; off 3 after 2,128 s, 12 ended, 2 solved; on 3 after 1,950 s,
14 ended, 5 solved; on 2 after 1,760 s, 8 ended, 4 solved (7 by its end). (The figure first written here for on 1, 2,185 s, subtracted the first sample from the counter
and was wrong.)

No server error, no prefix-wait time-out, no anomaly flag in any run. Off 3 has 304 s after the last step
(verifier, teardown) against 31-40 s in the others, which is most of its longer wall: it is the verifier phase of
`fix-ocaml-gc` (293-357 s whenever that task is solved, read from the harness's phase times), which in off 3 was
the last trial to end. The ranges of the arms
overlap in every column (solved 3-6 against 5-7; time-outs 9-11 against 9-10; rows evaluated again 25.0-30.4 % against 23.8-31.0 %): these
runs do not separate single flight on from off in independent real agents. That is the expected size: every agent
has one common level, the system prompt, already served by the parked snapshot with single flight off; the
unseeded sampling moves solved counts by more than the switch could. A small sample showing no difference is not
evidence that the arms are equal.

Where the wall time of the off run went (10 of 16 agents timed out; `scripts/time_budget.py`): decode-only steps
1,161.7 s = 48.0 % (MEASURED); new prompt rows, almost all tool output, 880.6 s = 36.4 % (DERIVED by row share);
rows evaluated again after compaction 280.6 s = 11.6 % (DERIVED); GPU idle with every agent waiting for a tool
27.8 s = 1.2 %; idle blocked by seats or memory 0.0 s; planning 0.2 s. The GPU was busy 96.9 % of the wall, and
solved trials took 1,699 s on average against the 1,800 s agent limit: at 16 agents the time-outs are a throughput
limit (decode and tool-output prefill), not waiting, memory or scheduling. On-run: 49.4 % / 35.4 % / 8.9 %.
