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
