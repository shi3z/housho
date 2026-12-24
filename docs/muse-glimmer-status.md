# Muse Glimmer 1.5 30B (Q4_K) on HOUSHO: status of branch `muse-int`

One passively cooled A100 80 GB (throttles above ~83 C, clock 1,410 -> 555..1,250 MHz): tables say COLD or STEADY-STATE
HOT. ONE run each unless stated. Logs `results/muse-int/`, slot scripts `scripts/gpu_slot/int/`.

## 1. What works
- `muse-int` = `muse` + merges of `muse-tc` (tensor-core linears), `muse-attn` (fast attention), `muse-diag`,
  `sched-dev`, `muse-kv` (ring K/V), `muse-sched` (default-off scheduler policies). Builds; CPU tests pass
  (chat_format_test 106/106, sampler_test, native_q4k_test, agent_prompt_golden muse + chatml, muse_config_check,
  Muse tokenizer check, serve_mock_test, native_chat_template_test 12/12, sched_policy_test after the last merge).
- Old model untouched: bit identity (tokens and logits hashes, 159.4 tok/s) and engine identity (32 agent turns) pass
  (re-run after the `muse-sched` merge: `3q1` same hashes, 159.6 tok/s; `3q2` 32 agent turns identical).
- Muse: fork / copy-on-write / eviction + restore, chunk and batch invariance bit-identical; 159-token greedy sample
  equal to the scalar family's. Scheduler, `housho-serve`, Harbor agent and trace replay run Muse through `GpuModel`.

## 2. Default configuration and switches

| switch | default | other values |
|---|---|---|
| `HOUSHO_MUSE_GEMM` / `HOUSHO_MUSE_TC_LAYOUT` | `tc` / `tile` | `scalar` (first implementation) / `stored`, `both` |
| `HOUSHO_MUSE_ATTN` | `fast` | `ref` (reference kernel), `flash` (experimental, not validated here) |
| `HOUSHO_MUSE_ATTN_WS_MB` | 272 (score workspace) | larger for many rows x long contexts, see 4.2 |
| `HOUSHO_MUSE_KV_RING` | 1: sliding layers keep the window only (13,312 B per position beyond it) | 0: one pool, 53,248 B per position (also when a disk tier is configured) |
| `HOUSHO_MUSE_KV_F32` | 0 | 1: float32 K/V, diagnosis only (reference attention, one pool) |
| `HOUSHO_MUSE_KV_CHECK`, `HOUSHO_KV_POISON` | 0 | 1: page-table check + read counters before every step / freed pages = NaN |
| `HOUSHO_DECODE_BATCH` (alias `HOUSHO_DECODE_ROWS_MAX`) | 0 | cap on decoding rows per step; other policies: `docs/muse-scheduler.md` |

tc + fast is the default because it passed section 3. The ring became the default on 2026-12-25 after every identity
check of section 3 passed (validation re-run on that default, `3r0`: passed, logits byte-identical to ring off). `HOUSHO_PREFIX_WAIT=1` (default 0): agents
submitted together wait for the shared-prefix snapshot. `HOUSHO_MUSE_ATTN_WS_MB=auto`: workspace from the configuration.
Step-graph capture (`HOUSHO_GRAPH`) is NOT wired for `MuseGpu`; nothing was built: not verified.

## 3. Numerical status against reference B (limits unchanged; run `30_int_core`, tc + fast, FP16 K/V)

| prompt | mean abs dlogit (limit 0.015) | max abs dlogit (limit) | top-1 (limit 99.5 %) | verdict |
|---|---:|---:|---:|---|
| short, 34 tokens | 0.00104 | 0.0053 (0.05) | 100 % | pass |
| chat, 957 tokens | 0.00354 | 0.176 (0.5) | 99.8955 % (1 flip, margin 0.0005) | pass |
| long, 2,675 tokens | 0.00583 | **0.488 at position 2,078 (0.5)** | 99.9626 % (1 flip, margin 0.0005) | **at the limit: treated as failing** |

- tc + fast is byte-identical to tc + reference attention on all three prompts. The long-prompt maximum counts as
  failing until a K/V precision fix is tested. Diagnosis (`muse-diag`,
  `results/muse_glimmer/diag_long2675_report*.txt`): FP16 storage of K and V is the cause (CPU emulation: max 0.75
  with FP16 K/V, 0.06..0.15 with the candidate storages). **The fix is proposed, not implemented, untested.**
- Ring with tc + fast, page-table check and poison on (`33`-`35c`, `3i`): 7,270 / 7,270 positions bit-identical ring
  off / on; matrix (forks, snapshots, copy-on-write, eviction to host and restore) 21,120 positions, 0 different, no
  leak; stress 4,000 operations 0 different; three negative controls fail as required; 5,700 greedy steps across
  window crossings identical; **all 52 layers to 65,536 positions: 96 / 96 logits hashes and greedy tokens equal to
  the clean ring-off run, no NaN**; replay of 4 sessions x 12 turns with compactions identical; server checks with
  the ring (smoke, session, 4 concurrent greedy sessions, seeds, fork) pass.
- "Reads only in-window pages" (measured, `3i`): from the device page tables before every step, the most pages one
  row read in one sliding layer was 33 = 2,162,688 B (bound 33; a step above it is refused); a sequence held at most
  48 local pages (33 + a 1,024-row chunk); the local pool had 84 pages (215 MB) in total for the 65,536-position
  sequence, so older local K/V does not exist on the GPU (992 pages freed, 977 reused). Not a mask over loaded data.
- Global and local pools are separate `KvManager` objects; forks share pages by reference in both. Per-pool numbers
  (bytes, shared / private pages, sharing savings, trims, host transfers and waits) are in `/v1/stats` `memory.kv_pools`.
- Cancel / stop / pause and resume (`3p0`, `tests/sched_resume_check.cpp`): token limit, callback stop, cancel while
  decoding, cancel during the prompt, pause: history equal to prompt + uninterrupted reference (1,900 + 400 tokens,
  across position 2,048, 6 background contexts) in all 5 cases, ring off and ring on.
- Ring + host tier under the scheduler (`3p1`, 40 agents x 4K, 3 GiB GPU pool + 6 GiB host, page-table check, poison):
  same hash as the GPU-only run, with auto-eviction (222 evictions, 156 restores) and with rotation every 64
  tokens (377 / 365); 7.1 GB to the host, 10.6-24.6 GB back; generated tok/s 64.8 -> 61.8 -> 60.4 (hot).

## 4. Measurements
### 4.1 One-matrix microbenchmark (`muse-tc`, not repeated): `ffn_up` 138 TFLOPS at 1,024 tokens, 0.062 ms at 1
### 4.2 Synthetic whole-model decode grid, COLD (`36a`, `37a`-`37f`; 8 steps per cell, each started at <= 68 C)
Aggregate tok/s (ms per step); `*` = the clock dropped during the cell. FORKS of one sequence:

| context | 1 | 8 | 16 | 32 | 64 | 128 |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 37 (27) | 264 (30) | 395 (41) | 547 (59) | 909 (70) | 1,074 (119*) |
| 8,192 | 33 (30) | 235 (34) | 349 (46) | 474 (67) | 767 (83) | 902 (142*) |
| 32,768 | 24 (41) | 164 (49) | 240 (67) | 304 (105) | 468 (137) | 433 (295) |
| 65,536 | 18 (56) | 117 (68) | 169 (95) | 206 (156) | 199 (321) | 266 (480) |

DISTINCT sequences (59 GiB pool; `r` = ring ON because it does not fit without; `x` = excluded beforehand):

| context | 1 | 8 | 16 | 32 | 64 | 128 |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 37 (27) | 264 (30) | 393 (41) | 557 (57) | 896 (71*) | 1,069 (120*) |
| 8,192 | 33 (30) | 234 (34) | 346 (46) | 479 (67) | 758 (84*) | 886 (144*) |
| 32,768 | 24 (41) | 164 (49) | 238 (67) | 306 (105); r 305 | r 457 (140*) | x (63 GiB with the ring, 210 without) |
| 65,536 | 18 (56) | 116 (69) | 167 (96); r 167 | r 206 (155) | r 192 (334) | x (420 GiB without the ring) |

Distinct = forks within 2 % (sharing saves memory, not time). VRAM peak 24.5 GiB (forks), 76.7 GiB (59 GiB pool).
Components at 64 forks, ms per step: linears 39.6, RMSNorm 3.9, f16 prep + SiLU 3.2, head 1.7, host 1.3, sliding-layer
attention 14.9 at every context; the 13 full layers 5.0 / 18.1 / 71.4 / 256.1 at 2K / 8K / 32K / 65K. 1 x 2,048: 14.4
linears, 1.1 + 3.4 attention, 4.0 RMSNorm.
Anomaly and cause: 128 x 32,768 and 64 / 128 x 65,536 are slow because their scores exceed the 272 MiB workspace
and the step falls back to the streaming kernel. With `HOUSHO_MUSE_ATTN_WS_MB=1100` (`37f`): 433 -> 545, 199 -> 308,
266 -> 356 tok/s. Default unchanged: logits equality of the two kernels at these sizes was not checked.
### 4.3 Synthetic prefill, one sequence (`36b`; slightly throttled, 1,290..1,395 MHz), tok/s

| chunk rows | at position 0 | at 8,192 | at 32,768 |
|---:|---:|---:|---:|
| 256 / 512 | 1,595 / 1,656 | 1,005 / 1,004 | 516 / 523 |
| 1,024 / 2,048 | 1,699 / 1,627 | 1,042 / 996 | 549 / 541 |

Filling 0 -> 65,536 took 138.6 s (473 tok/s, hot at the end).

### 4.4 Sustained synthetic decode (`38`): 64 distinct sequences, 360 s without pause, context 2,048 -> 5,721

| 30-s window | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tok/s | 876 | 746 | 669 | 645 | 631 | 644 | 616 | 606 | 622 | 603 | 592 |

COLD peak of this cell 896 tok/s (1,410 MHz, 68 C); STEADY-STATE HOT 592..650 tok/s (83-84 C, 915..1,200 MHz) from
the second minute on; overall 652.6.

### 4.5 Trace replay (`39a`-`39c`, `3h`): synthetic load with the SHAPE of recorded agents, scheduler + engine
Trace `load_default_p32` (27 sessions of the OLD model's agents; greedy; first 840 s of the load only). All runs
STEADY-STATE HOT (83-85 C, clock 555..1,200 MHz, throttled fraction 0.95..1.0).

| sessions | ring | generated tok/s wall | prompt rows/s | decoding rows per step | ms/step | TTFT p50 / p95 s | step-time shares decode / new prefill / rebuild | errors |
|---|---|---:|---:|---:|---:|---:|---|---:|
| 27 | off | 129.7 | 502 | 22.3 | 166 | 1.9 / 37.5 | 37 % / 43 % / 20 % | 0 |
| 27 | ON | 133.0 | 515 | 22.7 | 165 | 1.8 / 37.1 | - | 0 |
| 54 | ON | 158.1 | 533 | 47.3 | 264 | 2.2 / 45.5 | 31 % / 56 % / 13 % | 0 |
| 108 | ON | 187.1 | 565 | 85.3 | 297 | 5.0 / 91.7 | 34 % / 66 % / 0 % | 0 |

Fit t = a + b D + c P ms (D decoding rows, P prompt rows; hot; contexts 2k..25k mixed in): all steps (a, b, c) =
(-18.6, 3.90, 1.21), (-34.7, 2.88, 1.16), (8.2, 1.99, 1.06) for 27 / 54 / 108 sessions (R2 0.93..0.96); pure-decode
steps (a, b) = (32.3, 1.49), (34.5, 1.23), (32.8, 1.42). So about 33 ms + 1.2..1.5 ms per decoding row + 1.1..1.2 ms
per prompt row: a 1,024-row prompt chunk costs ~1.1 s during which every decoder waits. Prefill bounds the load.

### 4.6 Real agents (development measurements, NOT official scores; one run each; STEADY-STATE HOT, 84 C)
Terminal-Bench 2.0 pilot tasks through Harbor, official task definitions / limits / verifiers unchanged, official
sampling (1.0 / 0.95 / 64), default reasoning effort; protocol of the old model's load comparison (mode D, 20,000
generated tokens per session, context budget 12,000 = agent default, ring off, 48 GiB pool).

| | Muse, 8 agents | old model, 8 | Muse, 16 agents | old model, 16 |
|---|---:|---:|---:|---:|
| generated tokens/s over wall (while busy) | 67.8 (71.3) | 51.3 (65.2) | 71.5 (73.0) | 70.7 (79.3) |
| solved | 3 of 8 | 2 of 8 | 2 of 16 | 5 of 16 |
| solved per GPU-hour (summariser's GPU-busy hours) | 8.74 | 4.13 | 4.48 | 8.99 |
| decoding rows per step; prompt rows per generated token | 5.55; 5.03 | 4.97; 2.83 | 9.84; 5.90 | 9.33; 3.27 |
| wall shares: decode / new prefill / re-prefill / idle | 45 / 25 / 25 / 5 % | idle 21 % | 37 / 33 / 28 / 2 % | idle 11 % |
| reasoning share; reasoning tokens per turn mean / p50 / p90 / max | 52.5 %; 195 / 30 / 529 / 4,000 | | 47.2 %; 161 / 34 / 416 / 4,000 | |
| visible + tool-call tokens per turn mean / p50; server errors | 176 / 146; 0 | | 181 / 137; 0 | |

- 16 agents gave no more throughput than 8: 61 % of the wall time was prefill (mixed steps of 1.14 s with every
  decoder waiting), each agent got half the rate, and 12 of 16 sessions hit their time limit.
- Cause of the re-prefill: 45 of 61 (8 agents) and 79 of 104 (16) compactions came from the 12,000-token budget.
- Anomaly: the first 8-agent attempt reached a foreign program on port 8189 (probe accepted HTTP 404); fixed (`curl -f`).

### 4.7 Stall rebuild (A) against `stall_append` (B), real agents (`docs/muse-stall-append-protocol.md`)
Two pairs (A1 B1, B2 A2). 8 pilot tasks, 8 concurrent, context budget 48,000. All STEADY-STATE HOT (84 C).

| | A1 | B1 | B2 | A2 | (4.6: budget 12,000) |
|---|---:|---:|---:|---:|---:|
| solved of 8 (the same four tasks in all four runs) | 4 | 4 | 4 | 4 | 3 |
| generated tokens/s over wall | 61.0 | 59.8 | 63.1 | 62.9 | 67.8 |
| prompt rows evaluated again: share of rows; of wall time | 28.9 %; 7.2 % | 17.1 %; 4.1 % | 17.5 %; 4.2 % | 25.6 %; 7.8 % | 54.4 %; 25.4 % |
| solved per GPU-hour (per GPU-busy hour) | 9.98 (7.81) | 11.05 (8.50) | 10.64 (8.31) | 10.55 (7.81) | 8.74 (5.90) |
| stalls / appended; compactions stall + budget | 8 / 0; 8 + 2 | 10 / 10; 0 + 4 | 12 / 12; 0 + 4 | 8 / 0; 8 + 2 | 16 / 0; 16 + 45 |
| sessions ended by the task time limit | 2 | 2 | 2 | 3 | 2 |

- Rule fixed in advance, both pairs: B's repeated-prefill share is 17.1 % and 17.5 % (limit 10 %): the rule is NOT met
  in either pair; tokens/s over wall is below A in pair 1 and above in pair 2; solved per GPU-hour is not below A in
  both. `stall_append` is therefore NOT taken forward. Stalls per session 1.0 / 1.0 (A), 1.2 / 1.5 (B). Two pairs of
  8 tasks do not establish a difference in solving ability.
- The larger effect is the budget: 48,000 instead of the 12,000 default (`AgentConfig::context_budget`, an old-model
  setting) cut re-prefill from 25 % to 7 % of wall (not a controlled pair).
- Host load (A2, first run recorded): loadavg mean 2.4, max 8.0; CPU idle 92 % of 24 cores.

### 4.8 256 logical agents x 8K contexts, GPU-resident (`3j`; SYNTHETIC load of invented shape, greedy)
Scheduler + engine, ring ON, no host tier, 58 GiB pool, at most 128 decoding rows per step, all agents started at
once (first prompt 6,214 tokens, then 8 turns of 200 generated + 50 tool tokens). STEADY-STATE HOT (660..885 MHz).
- ACCOMMODATED (measured): 256 agents, 0 errors, 0 memory waits, no eviction, process memory 64.1 GiB. Peak K/V by
  capacity arithmetic: 256 x (127 global + 33 local pages) = 49.3 GiB (no peak-page counter yet).
- RAN AT A PRACTICAL SPEED: NO. 158.7 generated tok/s over 2,518 s = 0.65 tok/s per agent (p50); 210 of 256 agents
  finished inside the 2,500 s limit; TTFT p95 1,316 s. Cause: 76 % of the step time was prompt rows (1.67 M rows at
  664 rows/s; all first prompts at once, the shared prefix not yet a snapshot) and every step mixed ~900 prompt rows
  with the decoders (1.2 s per step). After the prompts the decode phase ran at ~517 tok/s (128 rows, hot).

## 5. Status of the targets and open items (2026-12-25 06:30; later results: `results/muse-int/slot_logs/`)
- **Targets, by measurement only.** Pure decode 400 / 600 / 800 tok/s: met COLD at 2K-8K (909 / 767 at 64 rows,
  1,074 / 902 at 128), 468 at 32K; HOT 592-650 at 64 x 2K-6K (800 not met), 517 at 128 x 8K; 65K: 199-356 (not met).
  Prefill 1,000 / 2,000: 1,595-1,699 cold at position 0, ~1,000 at 8K, 520-550 at 32K; 2,000 not met. Real agent
  load 200 / 300 / 400: NOT met (59-74 tok/s with 8-16 agents; 130-187 in trace replay, 205 in the 256 x 8K run).
  Re-prefill < 5 % of wall: 4.1-7.8 % at budget 48,000 with 8 agents, 10.8 % with 16. 256 x 8K GPU-resident:
  accommodated; 204.7 tok/s hot with the prefix wait (0.82 per agent). 512 / 1,024 agents: not yet run.
- **Prompt rows per second, two different quantities.** (a) Per wall second of a whole run (table 4.5 and the
  RESULT lines): 502-565 in the 27-108-session replays, 562-689 in the 256 x 8K runs. (b) Per second charged to
  prompt rows (step time x prompt rows / rows of the step): real agents 678 / 694 at budget 12,000, 581 / 524 at
  48,000; fitted 1.06-1.21 ms per prompt row hot = 830-940 rows/s. An earlier text here gave "660-890 (replays)":
  that mixed (a) of two short pre-check runs with (b) and is withdrawn. Why (b) is half the cold bench is being
  measured (`HOUSHO_MUSE_STEP_STATS`, slots `3zzb1`, `3zzb2`, budget sweep): not yet known.
- **Real agents after the budget change (development measurements).** Budget 32,000, 8 agents (`3r`, ring off):
  58.9 tok/s, 2 of 8, 35.5 % of prompt rows again (12.4 % of wall). 16 agents at 48,000 with the prefix wait (`3u`):
  74.0 tok/s wall, 4 of 16 solved (2 at 12,000), solved per GPU-hour 9.16 (4.48), prefill 47 % of wall (61 %), but
  11 of 16 agent time-outs (12 before): each agent gets 6.8 generated tok/s (p50), not enough for the tasks'
  1,800 s. The time-out share has not dropped, so the 32-agent stage is not started (rule of the load series).
- **Shared prefix (measured).** Real agents: 2,415 of the 2,501-2,854 first-prompt tokens are served from the
  snapshot. Simultaneous starts: `HOUSHO_PREFIX_WAIT=1` (single flight) - GPU identity pair equal (hash
  2573084d0fbef319, prompt rows 99,664 -> 67,384); 256 x 8K (`3s`): 158.7 -> 204.7 tok/s, 256 of 256 agents finished
  (210), 255 of 256 started from the snapshot. Creator cancel / release / pause, time-out, no-snapshot and negative
  keys: CPU test `prefix_wait_test_mock` passes; GPU cases and the 8-1,024 sweep queued (`3zza`, `3zzb`).
- **Added since, default off, CPU-tested only:** agent tiers (`HOUSHO_AGENT_TIERS`, states in `/v1/stats`),
  per-step statistics and a CUDA graph probe (`HOUSHO_MUSE_STEP_STATS`), context budget protocol
  (`docs/muse-context-budget-protocol.md`). `net-pool` is merged (opt-in `HOUSHO_NET_POOL`), not yet used by a run.
- **Not verified / queued.** Workspace kernel equality (`3v`), scheduler replays (`3w1`-`3w3`), 512 x 8K with the
  host tier (`3z`), budget sweep 16K-61K, tiers A/B, checks on merged main (old-model identity, bare defaults).
  Long-prompt max is at the limit, K/V precision fix untested. Not started: `flash` attention, K/V precision
  switch, reasoning-strength comparison, uncapped 256 agents, real agents above 16.
