# Muse Glimmer 1.5 30B (Q4_K) on HOUSHO: status of branch `muse-int`

Hardware: one passively cooled A100 80 GB. It throttles above ~83 C (clock 1,410 -> 700..1,250 MHz), so every table
says whether a number is a cool short run or a sustained (throttled) one. All numbers are ONE run unless stated.
Logs: `results/muse-int/slot_logs/`, scripts: `scripts/gpu_slot/int/`.

## 1. What works

- `muse-int` = `muse` + merges of `muse-tc` (tensor-core linears), `muse-attn` (fast attention), `muse-diag`
  (precision diagnosis), `sched-dev` (scheduler / server counters), `muse-kv` (ring K/V for the sliding layers).
- Everything builds; CPU tests pass (chat_format_test 106/106, sampler_test, native_q4k_test, agent_prompt_golden for
  muse and chatml, muse_config_check, tokenizer check for Muse, serve_mock_test, native_chat_template_test 12/12).
- Old model (QwenGpu) untouched: bit identity (tokens and logits hashes equal, 159.4 tok/s) and engine identity
  (32 agent turns) pass on this branch.
- Muse: fork / copy-on-write / eviction + restore, chunk invariance and batch invariance are bit-identical; the
  159-token greedy sample equals the scalar family's.
- Scheduler, `housho-serve`, the Harbor agent and trace replay run Muse through the model-agnostic `GpuModel` interface
  (`io_stats`, `kv_slot_bytes`, `kv_pools_json` added so that accounting does not assume one K/V pool).

## 2. Default configuration and switches

| switch | default | other values |
|---|---|---|
| `HOUSHO_MUSE_GEMM` | `tc` (tensor-core Q4_K linears) | `scalar` (first implementation, reference for the sample) |
| `HOUSHO_MUSE_TC_LAYOUT` | `tile` | `stored`, `both` |
| `HOUSHO_MUSE_ATTN` | `fast` | `ref` (reference kernel), `flash` (experimental, not validated here) |
| `HOUSHO_MUSE_ATTN_WS_MB` | 272 (score workspace of the split kernels) | larger for many rows x long contexts, see 4.2 |
| `HOUSHO_MUSE_NORM` | `separate` | `fused` |
| `HOUSHO_MUSE_KV_RING` | 0 (one pool, 53,248 B per position) | 1: sliding layers keep the window only (13,312 B per position beyond it) |
| `HOUSHO_MUSE_KV_F32` | 0 | 1: float32 K/V, diagnosis only (reference attention, one pool) |
| `HOUSHO_MUSE_KV_CHECK`, `HOUSHO_KV_POISON` | 0 | 1: page-table check before every step / freed pages poisoned (tests) |
| `HOUSHO_NATIVE_KV_GIB`, `HOUSHO_NATIVE_BATCH` | - | K/V pool size, rows per step |

tc + fast became the default because the combination passed the validation of section 3. The ring stays OFF by
default: it passed every identity test below, but only with the tiers (host / disk) unused.

## 3. Numerical status against reference B (limits unchanged)

Validation run `30_int_core` (tc + fast, FP16 K/V, GPU), shared top-20 metric:

| prompt | mean abs dlogit (limit 0.015) | max abs dlogit (limit) | top-1 (limit 99.5 %) | verdict |
|---|---:|---:|---:|---|
| short, 34 tokens | 0.00104 | 0.0053 (0.05) | 100 % | pass |
| chat, 957 tokens | 0.00354 | 0.176 (0.5) | 99.8955 % (1 flip, margin 0.0005) | pass |
| long, 2,675 tokens | 0.00583 | **0.488 at position 2,078 (0.5)** | 99.9626 % (1 flip, margin 0.0005) | **at the limit: treated as failing** |

- tc + fast is byte-identical to tc + reference attention on all three prompts (every position's top dump and the
  last position's full logits), so the fast attention adds no error; the error is that of the tc family + FP16 K/V.
- The long-prompt maximum is regarded as failing / at the limit until a K/V precision fix is tested. Diagnosis
  (`muse-diag`, CPU factor runs, `results/muse_glimmer/diag_long2675_report*.txt`): FP16 storage of K and V is the
  cause; a CPU emulation with all K/V in FP16 gives max 0.75, candidate storage variants give max 0.06..0.15 on the
  same prompt. **None of the candidates is implemented or tested on the GPU: the fix is proposed, untested.**
  `HOUSHO_MUSE_KV_F32=1` exists for diagnosis only (twice the K/V memory, reference attention only).
- Ring K/V with tc + fast (`33`..`35c`): 7,270 / 7,270 positions bit-identical ring off vs on; matrix 21,120
  positions, 0 different, no page leak; stress (4,000 operations) 0 different; three negative controls fail as they
  must; 5,700 greedy steps across window crossings identical (tokens and logits hashes); trace replay of 4 sessions
  x 12 turns with compactions: identical hashes ring off / on; server checks with the ring on (smoke, session,
  4 concurrent greedy sessions equal to alone, seeds, fork) pass; free-position accounting equal ring off / on.

## 4. Measurements

### 4.1 One-matrix microbenchmark (from `muse-tc`, not repeated here)

Tensor-core Q4_K product on `ffn_up`, tile layout: 138 TFLOPS at 1,024 tokens, 0.062 ms at 1 token
(`results/muse-tc/`, bench 5). A later probe at a throttled clock gave 119..129 TFLOPS.

### 4.2 Synthetic whole-model decode grid (`36a`, `37a`-`37f`; each cell 8 steps, started at <= 68 C)

Aggregate tok/s (ms per step); `*` = the clock dropped during the cell. FORKS of one sequence, 8 GiB pool:

| context | 1 | 8 | 16 | 32 | 64 | 128 |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 37 (27) | 264 (30) | 395 (41) | 547 (59) | 909 (70) | 1,074 (119*) |
| 8,192 | 33 (30) | 235 (34) | 349 (46) | 474 (67) | 767 (83) | 902 (142*) |
| 32,768 | 24 (41) | 164 (49) | 240 (67) | 304 (105) | 468 (137) | 433 (295) |
| 65,536 | 18 (56) | 117 (68) | 169 (95) | 206 (156) | 199 (321) | 266 (480) |

DISTINCT sequences (private pages, 59 GiB pool; `r` = run with the ring ON because it does not fit without;
`x` = excluded beforehand, K/V beyond the pool even with the ring):

| context | 1 | 8 | 16 | 32 | 64 | 128 |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 37 (27) | 264 (30) | 393 (41) | 557 (57) | 896 (71*) | 1,069 (120*) |
| 8,192 | 33 (30) | 234 (34) | 346 (46) | 479 (67) | 758 (84*) | 886 (144*) |
| 32,768 | 24 (41) | 164 (49) | 238 (67) | 306 (105); r 305 | r 457 (140*) | x (ring 63.4 GiB; 210 GiB without) |
| 65,536 | 18 (56) | 116 (69) | 167 (96); r 167 | r 206 (155) | r 192 (334) | x (420 GiB without the ring) |

Without the ring 64 x 32,768 needs 106 GiB and 32 x 65,536 needs 107.5 GiB. Distinct = forks within 2 %: sharing
pages does not help speed, only memory. VRAM peak: 24.5 GiB (forks), 76.7 GiB (59 GiB pool).

Components of one step, ms (forks):

| cell | linears | attention, 13 full layers | attention, 39 sliding layers | RMSNorm | f16 prep + SiLU | head + argmax | host / launch |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 x 2,048 | 14.4 | 1.1 | 3.4 | 4.0 | 1.7 | 0.7 | 1.1 |
| 64 x 2,048 | 39.6 | 5.0 | 14.9 | 3.9 | 3.2 | 1.7 | 1.3 |
| 64 x 8,192 | 39.5 | 18.1 | 14.9 | 3.9 | 3.2 | 1.7 | 1.3 |
| 64 x 32,768 | 39.6 | 71.4 | 14.9 | 3.9 | 3.2 | 1.7 | 1.3 |
| 64 x 65,536 | 39.5 | 256.1 | 14.9 | 3.9 | 3.2 | 1.7 | 1.4 |
| 128 x 65,536 | 69.5 | 372.5 | 24.2 | 4.0 | 4.7 | 3.1 | 1.3 |

Anomaly and cause: 128 x 32,768, 64 x 65,536 and 128 x 65,536 are slower per row than their neighbours because the
scores (rows x 32 heads x positions x 4 B) exceed the 272 MiB workspace and the step falls back to the streaming
kernel. With `HOUSHO_MUSE_ATTN_WS_MB=1100` (`37f`, +0.8 GiB): 128 x 32,768 433 -> 545 tok/s, 64 x 65,536 199 -> 308,
128 x 65,536 266 -> 356. The default was not changed: equality of logits between the two kernels at these sizes
was not checked.

Before / after (other contexts, for orientation only): the scalar family with the reference attention gave 15.6 tok/s
at 1 sequence and 72.7 tok/s at 64 sequences at context ~1,000 (`results/muse-tc/74_scalar_speed.sh.log`).

### 4.3 Synthetic prefill (`36b`; one sequence, chunks of N rows; every cell throttled slightly, 1,290..1,395 MHz)

| chunk rows | at position 0 | at 8,192 | at 32,768 |
|---:|---:|---:|---:|
| 256 | 1,595 tok/s | 1,005 | 516 |
| 512 | 1,656 | 1,004 | 523 |
| 1,024 | 1,699 | 1,042 | 549 |
| 2,048 | 1,627 | 996 | 541 |

At 32,768 the 13 full layers take 65 % of the chunk time (1,237 of 1,864 ms at 1,024 rows). Filling one sequence
0 -> 65,536 in 1,024-row chunks took 138.6 s (473 tok/s, throttled to ~1,035 MHz at the end).

### 4.4 Sustained synthetic decode (`38`): 64 distinct sequences, 360 s without pause, context 2,048 -> 5,721

| window | 0-30 s | 30-60 | 60-90 | 90-120 | 120-150 | 150-180 | 180-210 | 210-240 | 240-270 | 270-300 | 300-330 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tok/s | 876 | 746 | 669 | 645 | 631 | 644 | 616 | 606 | 622 | 603 | 592 |
| clock at the end, MHz | 1,350 | 1,095 | 1,200 | 915 | 1,080 | 1,035 | 1,095 | 1,035 | 1,035 | 1,020 | 1,050 |

Overall 652.6 tok/s; 83-84 C from the first window on; no window at full clock. Cool short run of the same cell:
896 tok/s. Sustained load therefore delivers about 0.68..0.72 of the cool number (part of the drop is the context
growing from 2,048 to 5,721).

@@REPLAY@@

@@AGENTS@@

## 5. Open items

@@OPEN@@
