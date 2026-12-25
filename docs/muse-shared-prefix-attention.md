# Shared-prefix attention and Tensor-Core attention for Muse Glimmer (branch `muse-spa`)

Status 2026-12-25 (final for this branch). One A100 80GB PCIe, passively cooled. Every number is marked MEASURED (log named), ARITHMETIC
(derived from shapes or launch rules) or HYPOTHESIS. One run each unless stated. `ncu` is not usable here: bytes
are counted from what the kernels are asked to load, not from hardware counters.

## 0. Result

1. **Shared-prefix grouping is refuted for speed.** Loading shared K/V tiles once for the queries of several agents
   does not make attention faster. The default kernel takes the same time on shared and on private pages (ratio 0.99,
   0.97..1.08, MEASURED); kernels that load a group's page once are slower than or equal to the same kernels without
   grouping (best case +2..6 % at a 32K prefix with groups of 4 or more; on the forked-decode shapes of section 7
   0.31..0.99 of the ungrouped speed in all 36 cells).
2. **Why:** the default kernel is compute-bound (about 6 TFLOPS of float32 fused multiply-adds, peak 19.5), and
   repeated reads of a shared page are already served by the L2 cache (indirect evidence, section 7).
3. **What helps is the Tensor-Core attention kernel without grouping** (`HOUSHO_MUSE_ATTN=tc`, EXPERIMENTAL, default
   off): 2.4..7.4x on one global layer for decode rows (median 4.3..4.6x), 4.6..5.1x for prompt chunks.
4. **Whole model (section 6, MEASURED, one run per arm):** prompt chunks 1.34x / 1.57x / 1.82x / 2.22x at positions
   2K / 8K / 16K / 32K; decode steps 1.06..1.75x (8..64 private sequences, contexts 2K..32K); 64 sequences sustained
   for 210 s, throttled in both arms: 547 -> 661 tok/s (1.21x). With `tc` the linears are 50..75 % of a step.
5. **Numerics.** `tc` has other bits than `fast` (class TOLERANCE); a row's bits depend on the row only. The default
   configuration with `tc` attention FAILS the fixed long-prompt limits (max 0.700 against 0.5; an argmax flip at
   reference margin 0.218). The reconciliation table (section 8.2) shows that the attention kernel is not what breaks
   the limit: with scalar linears and float32 K/V, `tc` gives 0.0126 and `ref` 0.0143; the Tensor-Core linears
   (float16 activations) alone give 0.939 and float16 K/V alone 0.836. In which operation and layers that error
   arises and is amplified is NOT established here (branch `muse-prec`). `fast` stays the default.

## 1. What the current kernel does (read from `src/native/cuda/muse_attn.cu`)

Default `fast`. A block serves ONE row and HPB query heads of one K/V head (HPB = 2..16, chosen from the number of
rows). Rows are never grouped: not the rows of different sequences that reference the same physical pages, not the
rows of one sequence in a prompt chunk. Each block looks up the page table itself and copies each 64-position
page of its K/V head (64 x 256 B = 16 KiB) into its own shared memory.

* split form (scores fit the 272 MiB workspace): score kernel, blocks of 16 heads (8 when the step is small):
  K read once per (row, K/V head); sum kernel, blocks of 2 / 4 / 8 / 16 heads for <= 2 / 32 / 128 / more rows: V read
  8 / 4 / 2 / 1 times per (row, K/V head).
* streaming form (scores do not fit): K twice and V once per block, 8 / 4 / 2 / 1 blocks per K/V head.

Bytes per row, layer and attended position (ARITHMETIC): K 512 B x (1 or 2) + V 512 B x (16 / HPB of the sum
kernel): 1.5 kB at 64 rows, 2.6 kB at 16 rows. **B forked agents that decode one row each read every shared page
B x (1 + 16 / HPB) times per K/V head and layer**; nothing is shared between blocks except through the caches.

Where the time goes (MEASURED, `results/muse-attn/96_attn_bench4.sh.log`, 68..78 C, 1,380..1,410 MHz), decode
64 rows x 8,000 positions, one layer:

| quantity | value |
|---|---|
| attention, default launch | 21.4 us per row (scores 7.4 + sums 14.0) |
| K and V of the row read once into shared memory, nothing else | 5.65 us per row = 1,450 GB/s |
| bytes the kernel loads | 12.3 MB per row -> 574 GB/s (ARITHMETIC from the launch rules) |
| arithmetic | 16,384 flop per attended position -> 6.1 TFLOPS; float32 peak of the A100 19.5, Tensor-Core float16 peak 312 |

So the loads are at most 26 % of the time even if they were additive and could be removed entirely
(bound 1.36x for distinct pages), and the arithmetic runs at a third of the float32 peak. Whole model
(`docs/muse-glimmer-status.md` 4.2, MEASURED): forks and distinct sequences are within 2 % at every cell of the
decode grid. The hypothesis could therefore gain at most a few per cent with the scalar kernels; the only way past
the float32 bound is Tensor Cores, and only then can memory traffic matter.

Share of the 13 global layers in a 64-row decode step (MEASURED components of the status document): 7 % at 2K,
22 % at 8K, 53 % at 32K, 80 % at 65K. Prompt chunks of 1,024 rows: 5 % at position 0, 35 % at 8K, 66 % at 32K
(`36b`). This bounds what any attention kernel can do for a step.

## 2. What was built

`src/native/cuda/muse_attn_spa.{h,cu}`, `tests/muse_attn_spa_bench.cu`. The unit of work is an item: up to 8 rows x
a range of pages. The host groups rows per 512-position segment (8 pages, boundaries at ABSOLUTE multiples of 512)
by comparing the 8 page ids exactly (no hashing); rows whose pages are equal and who attend the whole segment form
a group, everything else is an item of one row. A row's arithmetic never involves another row and its order is
fixed by the row's own positions.

| variant | arithmetic | class | shared loads |
|---|---|---|---|
| a / b | current `fast` on private / shared pages | reference | none |
| `sg` | that of `fast` (exact maximum first, sums in position order); prefix and suffix chains joined through a carry record | BIT-IDENTICAL to `fast` (631 of 631 cells) | K and V page once per block of <= 4 rows |
| `fg` | that of `flash` (online softmax by page, segments merged) | bit-identical to `flash`; TOLERANCE against `fast` | same |
| `tc0` | Tensor Cores, q and weights rounded to float16 | TOLERANCE, max 1.2e-3 / mean 5.0e-5: too coarse, not pursued | page once per block of <= 8 rows |
| `tc1` | Tensor Cores, q and weights as two float16 terms (hi + lo), two products each | TOLERANCE, max 2.2e-4 / mean 2.2e-6 | same |

The Tensor-Core kernel, point by point (owner's list):

* **Queries as a matrix.** One warp carries one row: its 16 query heads of a K/V head are the m dimension of
  `mma.sync.m16n8k16` (fragment rows `gid`, `gid + 8`). G rows of a group are G warps of one block: 16 G query rows
  against one K tile. The row's q fragments (8 steps x 4 registers per term) stay in registers for the whole block.
* **K/V tiles.** A page of K and of V of the K/V head is in shared memory once per block (2 x 16 KiB), read by all
  warps; with one row per block K is read straight from the pool.
* **QK with mma.** Per page 8 tiles of 8 positions x 8 steps of 16: 64 `mma` per term, float32 accumulation.
* **Softmax statistics in float32.** Per page: maximum over the fragment and the 4 lanes of a head, running
  maximum M, rescale factor `expf(M - Mn)`, weight sum t; all float32 registers.
* **PV with mma.** The score fragment of two position tiles IS the weight fragment of a 16-position step in the
  same lanes, so the weights go from score to product without leaving the registers: 4 steps x 16 tiles of 8 output
  values, 64 `mma` per term into 64 float32 accumulators.
* **Exact combination with the private suffix.** Segments (m, t, a[128]) are merged in ascending order with
  `Mn = max(M, m); A = fma(a, e^(m - Mn), A e^(M - Mn))` (parallel form: partials in a workspace, then a merge
  kernel; serial form: folded into a carry record, same order, same bits). A shared prefix and a private suffix are
  different segments of the same fold.
* **Budgets (MEASURED, `results/muse-spa/ptxas_registers_v4.log`, and the failed launches of the smoke runs).**
  The kernel needs 175..183 registers per thread with one float16 term and 254..255 with two. An SM has 65,536:
  a block of 16 warps (512 threads) cannot be launched ("too many resources requested"), 8 warps x 255 = 65,280 is
  the largest that fits and leaves ONE block per SM. The scalar grouped kernel (79..130 registers) fits 4 rows
  (512 threads) but not 8 (1,024 threads). Shared memory: 32 KiB (K + V page), 64 KiB with `cp.async` double
  buffers; 16.9 + 16 KiB + 776 B per (row, head) for the scalar kernels. Tile that fits: m = 16 heads of one row per
  warp, n = 8 positions, k = 16, <= 8 rows per block.
* **cp.async.** The next page is loaded into a second buffer pair while the current one is computed: 1.06x
  (1.00..1.20) where it is the best form (607 of 631 cells). Same bits.

Two defects found by the smoke runs and fixed: a lane-dependent branch around `mma.sync` stalls the warp (rows of a
partial page are now clamped and masked instead); launch errors were not checked, so a block shape that cannot be
launched returned stale results (now checked; the tests fill every workspace with NaN first).

## 3. Microbenchmark, one global layer

`results/muse-spa/911_spa_full2.sh.log` (631 cells; 63..77 C, 1,395..1,410 MHz; throttle flags 0x0 and, in some
cells, 0x4; one run, best of 3 launches per form). Synthetic K/V of the model's shapes, q with scores of standard
deviation 3. "current" = `fast` as the product launches it (streaming, marked `s`, where the scores exceed 272 MiB).
Times in microseconds per layer for the whole batch. All rows at position prefix + suffix - 1.

Not run / pruned: nothing of the requested grid was pruned (batch 1..128 x prefix 2K / 8K / 16K / 32K x suffix
128 / 512 / 2K / 8K x share 0 / 25 / 50 / 75 / 90 / 97 / 100 %). `sg` does not fit its score workspace at
1,024 rows x 32K. Group sizes above 8 rows per block do not exist (registers); larger groups are several blocks.

### 3.1 By share fraction (median, min..max over batch 8..128 x prefix x suffix; speed-up over current)

| share of the batch | `sg` | `fg` | `tc1` ungrouped | `tc1` grouped | grouped / ungrouped `tc1` | `tc1` ungrouped: shared vs private pages |
|---:|---|---|---|---|---|---|
| 0 % | 0.93 (0.68..1.60) | 1.79 (1.08..2.76) | 4.28 (2.42..6.03) | = | 1.00 | 1.00 |
| 25 % | 0.55 (0.36..1.07) | 1.51 (0.78..2.16) | 4.29 (2.40..6.47) | 3.57 (1.35..6.12) | 0.91 (0.48..1.01) | 1.02 (0.99..1.12) |
| 50 % | 0.56 (0.30..1.15) | 1.48 (0.77..2.20) | 4.33 (2.39..6.91) | 3.69 (1.06..6.64) | 0.88 (0.44..0.99) | 1.05 (1.00..1.22) |
| 75 % | 0.60 (0.30..1.22) | 1.50 (0.78..2.19) | 4.42 (2.40..7.19) | 3.69 (0.88..6.89) | 0.91 (0.37..1.04) | 1.08 (1.00..1.29) |
| 90 % | 0.61 (0.30..1.21) | 1.52 (0.82..2.28) | 4.43 (2.38..7.35) | 3.80 (0.79..7.20) | 0.89 (0.33..1.04) | 1.11 (1.00..1.34) |
| 97 % | 0.64 (0.44..1.28) | 1.55 (0.90..2.38) | 4.48 (2.38..7.41) | 3.93 (1.14..7.48) | 0.90 (0.33..1.06) | 1.13 (1.00..1.38) |
| 100 % | 0.83 (0.44..1.56) | 1.58 (0.93..2.43) | 4.62 (2.38..7.42) | 3.81 (0.82..7.28) | 0.87 (0.31..1.02) | 1.16 (1.00..1.39) |

Reading: (i) grouping (the column grouped / ungrouped) loses at every share fraction in the median and wins at most
6 %; (ii) the ungrouped Tensor-Core kernel does get faster when pages are shared (last column, up to 1.39x at 100 %),
because it is fast enough to feel memory and the shared pages stay in the 40 MB L2 cache: the hardware already
does the sharing; (iii) the scalar grouped kernels lose: their blocks are large (512 threads, 83..133 KiB of
shared memory) and few fit an SM.

Share 100 %, grouped / ungrouped `tc1` by prefix: 2K 0.60 (0.31..0.90), 8K 0.84 (0.51..0.97), 16K 0.92
(0.68..0.99), 32K 0.97 (0.80..1.02).

### 3.2 By group size (all rows in groups of g, suffix 512; `910` log)

| batch | prefix | g | current | `sg` | `fg` | `tc1` ungrouped | `tc1` grouped | grouped / ungrouped | K/V MB loaded: current | `tc1` grouped | distinct |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2,048 | 1 | 196 | 235 | 115 | 70 | 70 | 1.00 | 105 | 42 | 42 |
| 16 | 2,048 | 2 / 4 / 8 / 16 | 193 / 192 / 190 / 190 | 275 / 266 / 262 / 260 | 191 / 186 / 183 / 183 | 65 / 60 / 58 / 59 | 102 / 122 / 137 / 138 | 0.64 / 0.50 / 0.43 / 0.43 | 105 | 25 / 17 / 17 / 17 | 25 / 17 / 13 / 10 |
| 16 | 32,768 | 1 | 2,246 | 2,794 | 1,100 | 522 | 522 | 1.00 | 1,363 | 545 | 545 |
| 16 | 32,768 | 2 / 4 / 8 / 16 | 2,238 / 2,232 / 2,222 / 2,220 | 2,896 / 2,876 / 2,859 / 2,873 | 1,178 / 1,170 / 1,155 / 1,152 | 436 / 420 / 410 / 407 | 487 / 449 / 442 / 438 | 0.89 / 0.94 / 0.93 / 0.93 | 1,363 | 277 / 143 / 143 / 143 | 277 / 143 / 75 / 42 |
| 64 | 8,192 | 1 | 1,498 | 1,604 | 1,166 | 510 | 510 | 1.00 | 856 | 570 | 570 |
| 64 | 8,192 | 2 / 4 / 8 / 64 | 1,509 / 1,492 / 1,490 / 1,484 | 1,671 / 1,650 / 1,631 / 1,609 | 1,200 / 1,184 / 1,175 / 1,160 | 431 / 414 / 406 / 405 | 481 / 439 / 437 / 430 | 0.90 / 0.95 / 0.93 / 0.94 | 856 | 302 / 168 / 168 / 168 | 302 / 168 / 101 / 42 |
| 64 | 32,768 | 1 | 5,616 | 6,550 | 4,308 | 1,741 | 1,741 | 1.00 | 3,272 | 2,181 | 2,181 |
| 64 | 32,768 | 2 / 4 / 8 / 64 | 5,589 / 5,605 / 5,600 / 5,580 | 6,331 / 6,140 / 6,047 / 6,038 | 4,516 / 4,422 / 4,307 / 4,276 | 1,425 / 1,364 / 1,333 / 1,287 | 1,497 / 1,282 / 1,278 / 1,262 | 0.95 / 1.06 / 1.04 / 1.02 | 3,272 | 1,107 / 570 / 570 / 570 | 1,107 / 570 / 302 / 67 |

**Minimum group size at which grouping beats the current kernel:** the scalar grouped kernel `sg` (the only
grouped variant eligible as a default) never beats it at any group size in this table (0.70..0.93x). The grouped
Tensor-Core kernel beats the current kernel at every size including g = 1, but that is the Tensor Cores: against
its own ungrouped form it wins only at 64 rows x 32K from g = 4 on, by 2..6 %.

### 3.3 Key cells (speed-up over current in brackets)

| batch | prefix | suffix | share | current | `sg` | `fg` | `tc1` ungrouped | `tc1` grouped | K/V MB loaded: current | `tc1` ungrouped | `tc1` grouped | distinct | TFLOPS `tc1` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32,768 | 512 | 0 % | 1,180 | 1,718 (0.69x) | 129 (9.2x) | 74 (15.9x) | = | 153 | 34 | 34 | 34 | 7.3 |
| 16 | 2,048 | 512 | 100 % | 190 | 344 (0.55x) | 183 (1.04x) | 55 (3.44x) | 167 (1.14x) | 105 | 42 | 13 | 10 | 4.0 |
| 16 | 32,768 | 512 | 0 % | 2,243 | 2,788 (0.80x) | 1,098 (2.04x) | 472 (4.75x) | = | 1,363 | 545 | 545 | 545 | 18.5 |
| 16 | 32,768 | 512 | 100 % | 2,219 | 3,920 (0.57x) | 1,262 (1.76x) | 399 (5.56x) | 453 (4.90x) | 1,363 | 545 | 75 | 42 | 19.3 |
| 64 | 2,048 | 8,192 | 50 % | 1,755 | 1,895 (0.93x) | 1,587 (1.11x) | 531 (3.31x) | 620 (2.83x) | 1,007 | 671 | 612 | 608 | 17.3 |
| 64 | 32,768 | 512 | 100 % | 5,579 | 6,560 (0.85x) | 4,488 (1.24x) | 1,292 (4.32x) | 1,333 (4.19x) | 3,272 | 2,181 | 302 | 67 | 26.2 |
| 64 | 32,768 | 8,192 | 100 % | 12,420 s | 7,966 (1.56x) | 5,602 (2.22x) | 1,675 (7.42x) | 1,707 (7.28x) | 8,053 | 2,684 | 805 | 570 | 25.2 |
| 128 | 32,768 | 512 | 100 % | 14,734 s | 10,875 (1.35x) | 8,851 (1.66x) | 2,491 (5.91x) | 2,486 (5.93x) | 6,543 | 4,362 | 604 | 101 | 28.1 |
| 128 | 32,768 | 8,192 | 100 % | 18,151 s | 13,142 (1.38x) | 11,020 (1.65x) | 3,293 (5.51x) | 3,232 (5.62x) | 8,053 | 5,369 | 1,611 | 1,107 | 26.6 |

**K/V bytes as their own metric.** At 128 rows x 32K fully shared the current kernel's blocks load 6.5 GB per
layer, the ungrouped Tensor-Core kernel 4.4 GB, the grouped one 0.6 GB, and 0.1 GB is distinct. The grouped kernel
asks for 7.2x fewer bytes than the ungrouped one and is 0.2 % faster. The requested bytes are not the HBM bytes:
a page asked for again within a step comes from L2 (HYPOTHESIS consistent with the last column of 3.1; not
measurable without hardware counters).

Tensor-Core efficiency: 4..30 TFLOPS of useful arithmetic (the lo terms double the `mma` work and are not counted),
1.3..9.6 % of the 312 TFLOPS peak. The kernel is bound by its 255 registers per thread (8 warps per SM) and by
shared-memory loads per `mma`, not by the Tensor Cores and not by HBM.

### 3.4 Realistic shapes

Real agents: 10 / 16 / 32 decode rows, contexts spread over 10,000..48,000, the first 2,432 positions shared:

| rows | current | `flash` | `sg` | `fg` | `tc1` ungrouped | `tc1` grouped | K/V MB: current / grouped / distinct |
|---:|---:|---:|---:|---:|---:|---:|---|
| 10 | 2,175 | 648 (3.36x) | 3,069 (0.71x) | 719 (3.03x) | 308 (7.05x) | 395 (5.50x) | 742 / 280 / 275 |
| 16 | 2,523 | 949 (2.66x) | 3,504 (0.72x) | 1,031 (2.45x) | 438 (5.76x) | 486 (5.20x) | 1,188 / 450 / 438 |
| 32 | 4,136 | 1,836 (2.25x) | 4,476 (0.92x) | 2,030 (2.04x) | 787 (5.26x) | 825 (5.01x) | 2,376 / 900 / 873 |

Only 2 % of the bytes are shared here; grouping has nothing to save.

Prompt chunks of one sequence (all rows share every page), and prompt rows of forked agents over a shared prefix
(G agents x R rows after 512 private positions):

| cell | current | `flash` | `sg` | `fg` | `tc1` ungrouped | `tc1` grouped |
|---|---:|---:|---:|---:|---:|---:|
| 1,024 rows ending at 8,192 | 21,217 | 14,704 (1.44x) | 15,493 (1.37x) | 16,277 (1.30x) | 4,620 (4.59x) | 4,617 (4.60x) |
| 256 rows ending at 32,768 | 24,167 | 16,824 (1.44x) | 21,338 (1.13x) | 17,234 (1.40x) | 4,791 (5.04x) | 4,748 (5.09x) |
| 1,024 rows ending at 32,768 | 88,445 | 61,800 (1.43x) | does not fit | 67,174 (1.32x) | 18,729 (4.72x) | 18,279 (4.84x) |
| 16 agents x 64 rows, prefix 8,192 | 23,826 | 16,658 (1.43x) | 17,580 (1.36x) | 18,351 (1.30x) | 5,094 (4.68x) | 5,118 (4.65x) |
| 16 agents x 64 rows, prefix 32,768 | 91,075 | 63,688 (1.43x) | does not fit | 69,370 (1.31x) | 18,952 (4.81x) | 18,756 (4.86x) |

Here the scalar grouped kernel does win (1.1..1.4x: at 1,024 rows the GPU is full and fewer loads count), which
is the one place the original idea pays with a bit-identical kernel; `flash` gives the same without grouping, and
the Tensor-Core kernel 4.6..5.1x with or without it.

### 3.5 Invariance

A row computed alone against the same row inside six batch compositions (all share, half share in two groups,
none, 58 of 64, the agent shape with partial pages, a prompt chunk of 200), 4 rows x 12 forms (`sg`, `fg` at 2 / 4
rows per group; `tc0`, `tc1` parallel and serial at 2 / 8 rows per group, with and without `cp.async`): 288 of 288
bit-identical, no NaN (workspaces poisoned before each run). In every cell all forms of a family give the same
bits whatever the group size. Host cost of the grouping: 3..250 us per step for 8..128 rows (once per step for all
layers), 6..40 us to upload the items; 3..4 kernel launches per layer instead of 2.

## 4. For the scheduler: is scheduling for sharing worth anything?

No, for attention time. Gain of a batch as a function of what it shares, relative to the same kernel on a batch
that shares nothing:

| kernel | share 25 % | 50 % | 75 % | 90 % | 100 % |
|---|---:|---:|---:|---:|---:|
| current `fast` (default) | 0.99 (0.97..1.08) over all shares; not resolved per share | | | | |
| `tc` ungrouped (L2 only) | 1.02 | 1.05 | 1.08 | 1.11 | 1.16 (up to 1.39 at 32K) |
| `tc` grouped on top | x 0.91 | x 0.88 | x 0.91 | x 0.89 | x 0.87 (best 1.02..1.06 at 32K, g >= 4) |

With the default kernel a batch of agents that share everything is as fast as a batch that shares nothing
(median 0.99, also the whole-model result "forks = distinct within 2 %"). With `HOUSHO_MUSE_ATTN=tc` a fully
shared batch is 16 % faster in one global layer at the median, without any grouping code; in a whole step that is
a few per cent at 8K and below. There is no group size at which explicit grouping is worth scheduling for.
Memory is the reason to keep sharing; batch composition can be chosen for other reasons.

## 5. `HOUSHO_MUSE_ATTN=tc`: the Tensor-Core attention in the engine (default off)

`muse_attn_tc` in `src/native/cuda/muse_attn_spa.cu`, called by `muse_attn_fast` when the mode is `tc`; nothing
else in the engine changed. It is the `tc1` arithmetic with one row per block and no grouping.

* **Numerical class: TOLERANCE.** Other bits than `ref` / `fast` / `flash`. Against a float64 evaluation of the same
  sum it is not less accurate than `fast` (section 8.1). Why the order changes: (i) q and the
  softmax weights enter the products as two float16 terms (hi = fl16(x), lo = fl16(x - hi): about 22 bits, the
  K and V operands are float16 already), (ii) a Tensor Core accumulates the 16 products of a step in its own
  order, (iii) the softmax is online by page with segments merged, as in `flash`, instead of exact maximum first.
* **Independence.** One row per warp, the same operands in the same lanes whatever the step holds; segments at
  absolute multiples of 512 positions; the parallel and the serial form fold the same partials in the same order.
* **Coverage.** Global and window layers (a window layer starts at `p - window + 1`; positions outside are masked
  to -inf and their V rows are zero), decode rows and prompt rows alike, any chunking. It reads pages only through
  the page table at positions `lo..p`, like `fast`, so the ring K/V and page boundaries are the table's business.
* **Why faster than `fast` / `flash`.** The two float32 chains of 128 (scores) and of the context length (sums) per
  query head become `mma` tiles: 16 heads x 8 positions x 16 values per instruction; K is read once, not twice
  (`fast` streaming) and without a score workspace (`fast` split: 128 B per row and position written and read back);
  weights never leave the registers. `flash` has the same single pass but scalar arithmetic.
* Switches: `HOUSHO_MUSE_ATTN_TC_WS_MB` (partials, default 272), `HOUSHO_MUSE_ATTN_TC_FORM` (1 parallel, 0 serial),
  `HOUSHO_MUSE_ATTN_TC_NW`, `HOUSHO_MUSE_ATTN_TC_ASYNC`.

Measurements of the engine form: section 6; numerics in the whole model: section 8.

## 6. Whole model with `HOUSHO_MUSE_ATTN=tc` (EXPERIMENTAL kernel)

One layer in the engine's form (`results/muse-spa/913_spa_tci2.sh.log`, 71..74 C, 1,395..1,410 MHz, one run): global
layer, decode rows 1.8..16x over `fast` (1 row x 32K: 1,176 -> 73 us; 64 x 8K: 1,391 -> 468; 64 x 32K: 5,515 ->
1,677), prompt chunks 2.8..4.0x (1,024 rows at 32K: 87,582 -> 21,918 us); 2,048-window layer: decode 1.8..2.9x,
prompt chunks 2.8..3.0x. Row invariance: 47 of 47 combinations bit-identical (1 not run: its forced form does not
fit the workspace).

Whole model: `tests/muse_attn_forkgrid.cpp`, binary of commit 67a2c72, default products (Tensor-Core linears), ring
K/V. One arm = one process started at <= 68 C; temperature, clock, throttle reasons and power sampled every 2 s
during the load. ONE run per arm, 8 steps per decode cell. Logs `results/muse-spa/9301..9308_speed_*.sh.log`.

### 6.1 Prompt chunks (1,024 rows, 2,048 new positions on a sequence that holds P positions)

| P | `fast` ms per chunk (linears / attention / other) | tok/s | `tc` ms (linears / attention / other) | tok/s | speed-up |
|---:|---|---:|---|---:|---:|
| 2,048 | 764 (429 / 285 / 50) | 1,341 | 572 (439 / 83 / 50) | 1,790 | 1.34x |
| 8,192 | 983 (423 / 511 / 49) | 1,042 | 627 (434 / 144 / 49) | 1,632 | 1.57x |
| 16,384 | 1,276 (418 / 810 / 48) | 803 | 701 (431 / 220 / 49) | 1,462 | 1.82x |
| 32,768 | 1,880 (420 / 1,412 / 48) | 545 | 847 (428 / 371 / 48) | 1,209 | 2.22x |

During the load: `fast` 67..82 C, `tc` 68..78 C; clock 1,290..1,410 MHz in both (24 / 16 of the 2 s samples below
1,400 MHz, throttle reason 0x4 in both); power mean 185 / 171 W, max 355 / 352 W. Cells started at 67..74 C: this is
"cold start, warming", not a controlled cold cell.

### 6.2 Decode steps (n rows, one per sequence, all at context C)

"plain" = every sequence has its own K/V pages; "forks" = all share the pages of the context. ms per step
(linears / attention / other); the speed-up in brackets uses linears + attention only, because "other" (host, launch,
synchronisation; 8..15 ms normally) had outliers of 20..188 ms in single cells of both arms.

| n x C | plain `fast` | plain `tc` | wall speed-up (GPU parts) | forks `fast` | forks `tc` | wall speed-up (GPU parts) |
|---|---|---|---:|---|---|---:|
| 8 x 2K | 30.6 (16.0 / 6.2 / 8.4) | 28.9 (16.0 / 2.6 / 10.3) | 1.06x (1.19x) | 33.0 (16.0 / 6.0 / 11.0) | 32.0 (16.0 / 2.5 / 13.4) | 1.03x (1.19x) |
| 32 x 2K | 58.0 (33.8 / 14.5 / 9.7) | 48.9 (33.8 / 5.2 / 9.9) | 1.19x (1.24x) | 61.7 (33.9 / 15.5 / 12.3) | 48.7 (33.8 / 4.8 / 10.0) | 1.27x (1.28x) |
| 64 x 2K | 110.2 (39.9 / 49.6 / 20.7) | 83.3 (46.5 / 7.6 / 29.1) | 1.32x (1.65x) | 115.3 (39.6 / 19.9 / 55.7) | 58.8 (39.7 / 7.1 / 12.0) | 1.96x (1.27x) |
| 8 x 8K | 39.4 (16.0 / 10.0 / 13.4) | 27.8 (16.0 / 3.3 / 8.6) | 1.42x (1.35x) | 51.0 (17.4 / 10.1 / 23.5) | 28.7 (16.1 / 3.2 / 9.4) | 1.78x (1.42x) |
| 32 x 8K | 70.4 (33.7 / 23.9 / 12.8) | 50.9 (33.8 / 7.0 / 10.1) | 1.38x (1.41x) | 68.2 (33.8 / 24.6 / 9.9) | 57.1 (33.7 / 12.7 / 10.7) | 1.19x (1.26x) |
| 64 x 8K | 85.6 (40.0 / 34.0 / 11.6) | 64.4 (40.1 / 11.6 / 12.7) | 1.33x (1.43x) | 86.7 (39.6 / 33.0 / 14.1) | 62.2 (39.7 / 10.9 / 11.7) | 1.39x (1.43x) |
| 8 x 32K | 49.4 (16.1 / 24.7 / 8.6) | 35.7 (16.0 / 5.3 / 14.4) | 1.38x (1.92x) | 48.8 (16.0 / 24.5 / 8.3) | 29.5 (16.0 / 5.1 / 8.4) | 1.66x (1.92x) |
| 32 x 32K | 105.8 (33.8 / 61.9 / 10.1) | 60.4 (34.6 / 15.2 / 10.6) | 1.75x (1.92x) | 136.0 (33.8 / 62.3 / 40.0) | 84.8 (33.7 / 18.2 / 32.8) | 1.61x (1.85x) |
| 64 x 32K | 140.7 (40.3 / 88.6 / 11.8) | 80.8 (41.0 / 28.1 / 11.7) | 1.74x (1.87x) | 328.3 (39.5 / 100.6 / 188.2) | 83.6 (39.8 / 32.1 / 11.6) | 3.93x (1.95x) |

Cells at 66..78 C, clock 1,380..1,410 MHz at the cell boundaries (during the arms 11..20 of 46..69 samples below
1,400 MHz, throttle reason 0x4). The 3.93x and 1.96x wall figures are host outliers of the `fast` arm, not kernel
gains; read the bracketed column. The attention entry of plain `fast` 64 x 2K (49.6 ms against 19.9 for forks) is
unexplained (one run). Forks against plain with the same kernel: no consistent difference (as in section 4).

### 6.3 Sustained, hot: 64 private sequences decode for 210 s from context 2,048

| arm | overall | first 30 s window | later windows | during the load |
|---|---:|---:|---|---|
| `fast` | 547 tok/s (context reached 3,844) | 642 tok/s (67 -> 75 C) | 507..577 tok/s at 79..84 C | 66..85 C, clock 705..1,410 MHz, 79 of 105 samples below 1,400 MHz, throttle reasons 0x4, 0x20, 0x24; power mean 201 W |
| `tc` | 661 tok/s (context reached 4,218) | 881 tok/s (68 -> 78 C) | 545..680 tok/s at 80..84 C | 67..85 C, clock 315..1,410 MHz, 86 of 101 samples below 1,400 MHz, same reasons; power mean 207 W |

1.21x overall, 1.37x in the first window. Both arms are throttled for most of the run: the hot figures compare two
throttled arms, not a controlled temperature. With `tc`, attention is 9..14 ms of a 73..117 ms step here; the linears
are 44..64 ms.

### 6.4 Launch rule

`muse_attn_tc` now takes 4 warps per block with `cp.async` for decode-sized steps (<= 128 rows and fewer than 8,192
blocks) and one warp per block otherwise. Derived from the 913 log, where the former rule was up to 29 % behind the
best form in decode cells of 8..128 rows. The whole-model runs above use the new rule; its one-layer re-measurement
was dequeued and has NOT been run. Every form gives the same bits (913).

## 7. Decode rows of forked agents over a shared prefix (owner's grid), one global layer

`results/muse-spa/911_spa_full2.sh.log`: prefix 2K / 8K / 16K / 32K x private context 512 / 2,048 / 8,192 x 8 / 32 /
64 forks, all 36 cells at 64..73 C, 1,410 MHz, one run. Table: `scripts/gpu_slot/spa/forkdec_layer.py`. us per layer;
"MB requested" = K/V bytes the kernel's blocks ask for (counted from launch rules; NOT HBM traffic).

| prefix + private, forks | `fast` | `tc` | `tc` grouped | grouped / ungrouped speed | MB requested: `fast` / `tc` / grouped | distinct MB |
|---|---:|---:|---:|---:|---|---:|
| 2K + 512, 8 | 137 | 51 | 166 | 0.31 | 52 / 21 / 6 | 6 |
| 2K + 2K, 64 | 715 | 234 | 269 | 0.87 | 403 / 268 / 151 | 136 |
| 8K + 512, 32 | 1,063 | 245 | 300 | 0.82 | 713 / 285 / 50 | 25 |
| 8K + 2K, 32 | 1,240 | 274 | 348 | 0.79 | 839 / 336 / 101 | 75 |
| 16K + 2K, 64 | 3,107 | 766 | 794 | 0.97 | 1,812 / 1,208 / 268 | 151 |
| 32K + 512, 64 | 5,579 | 1,292 | 1,333 | 0.97 | 3,272 / 2,181 / 302 | 67 |
| 32K + 2K, 32 | 4,142 | 752 | 762 | 0.99 | 2,852 / 1,141 / 201 | 101 |
| 32K + 8K, 64 | 12,420 (streaming) | 1,675 | 1,707 | 0.98 | 8,053 / 2,684 / 805 | 570 |

Over the 36 cells: `tc` ungrouped 2.7..7.4x over `fast`; grouped / ungrouped 0.31..0.99: grouping never wins on these
shapes although it asks for up to 7 times fewer bytes. The grouped form exists in the microbenchmark only; it is not
in the engine and has no whole-model figure.

**L2 hit rate: cannot be measured on this machine.** `/proc/driver/nvidia/params` has `RmProfilingAdminOnly: 1`,
`perf_event_paranoid` is 4, `ncu` fails without root; no unprivileged counter exists. Indirect evidence (MEASURED
times, ARITHMETIC bytes): (i) `fast`: shared = private within 1 %; (ii) `tc` is faster on shared than on private
pages by 1.02 / 1.11 / 1.17 / 1.24x (medians) at prefix 2K / 8K / 16K / 32K; (iii) the bytes `tc` requests per second
peak at about 1,290 GB/s on private pages and reach 1,690 GB/s on shared pages, above the 1,450 GB/s measured for
reading K/V alone (section 1): part of the shared requests cannot come from HBM; (iv) the shared prefix of one layer
is 2.1 / 8.4 / 16.8 / 33.6 MB, below the nominal 40 MB L2 in all four cases. HYPOTHESIS consistent with (i)-(iv): the
L2 already serves repeated reads of shared pages, which is why explicit grouping has nothing left to save.

## 8. Numerics in the whole model

### 8.1 One layer against a float64 evaluation (`results/muse-spa/9201_spa_diag_acc.sh.log`)

Synthetic normal K/V, 16 rows up to position 32,767, global and 2,048-window layer, score sigma 3 / 1 / 0.3; relative
RMS error of the attention output; one run.

| source | relative RMS |
|---|---|
| float16 rounding of the stored K/V (float64 arithmetic) | 2.3e-4 .. 4.9e-4 |
| `ref` = `fast` arithmetic on the float16 K/V | 5e-7 .. 1.9e-5 |
| `flash` | 2e-7 .. 1.3e-6 |
| `tc` | 6e-7 .. 2.7e-6 |

`tc` is 100..400 times below the storage rounding and, at a sharp softmax over 32K positions, 7 times more accurate
than `fast`. The earlier "tc differs from fast by 2.2e-4" (section 2) was mostly the error of `fast`.

### 8.2 Reconciliation: which switch moves the long-prompt maximum (2,675 tokens, against reference B)

`results/muse-spa/920, 9204, 9205, 92051..92053` logs; table by `scripts/gpu_slot/spa/recon_table.py`. Limits (fixed,
not loosened): mean <= 0.015, max <= 0.5 (a value at the limit fails), top-1 >= 99.5 % with flips only at near-ties.

| linears | K/V | attention | max (position) | mean | flips: position (reference margin) |
|---|---|---|---|---:|---|
| scalar (float32) | float32 | `ref`, 2 runs | 0.0143 (1,882) | 0.00009 | none |
| scalar | float32 | `tc` | 0.0126 (1,856) | 0.00010 | none |
| Tensor-Core (float16 activations) | float32 | `ref`, 2 runs | 0.939 (1,882) | 0.00388 | 2,040 (0.043) |
| Tensor-Core | float32 | `tc`, 2 runs | 1.310 (1,882) | 0.00428 | none |
| scalar | float16 | `ref` = `fast`, ring off = on | 0.836 (1,882) | 0.00473 | 1,420 (0.081) |
| scalar | float16 | `tc` | 0.730 (1,882) | 0.00479 | 666 (0.0005) |
| Tensor-Core | float16 | `fast` (the default) | 0.488 (2,078) | 0.00583 | 666 (0.0005) |
| Tensor-Core | float16 | `tc`, 2 runs | 0.700 (1,882) | 0.00604 | 526 (0.0055), 666 (0.0005), 872 (0.218), 1,102 (0.0017) |

* The 0.014 of the earlier diagnosis is reproduced on the current build; it belongs to scalar linears with float32
  K/V. Each of the two float16 sources alone moves the maximum to 0.8..0.9.
* The attention kernel is not one of them: `tc` with exact linears and float32 K/V is inside every limit on the three
  prompts (short 0.0000, chat 0.0029, long 0.0126).
* Every configuration run twice gave the same top-20 values at every position: the results are deterministic. The
  maxima sit mostly on logits of rank 11..18 at positions with reference margins above 5; the flip at 872 (margin
  0.218) is a real change of the argmax.
* **`tc` in the default configuration fails the limits** (0.700 > 0.5; flip at margin 0.218) and stays experimental.
  The default itself is at 0.488, which the project treats as failing.
* Variants of the `tc` arithmetic (three-term split, scaled weights, float32 scores; `HOUSHO_MUSE_ATTN_TC_DIAG`,
  diagnosis only) gave 0.62 / 0.69 / 0.96 and, all together, 2.60 with float16 K/V: no variant passes and more
  accurate attention arithmetic does not lower the maximum. That line was stopped.
* **Not established:** in which operation and layers the float16 error first appears and where it is amplified. The
  dumps and scripts for that are handed over (`scripts/gpu_slot/spa/NOTES-precision-handoff.md`, branch `muse-prec`).

Short and chat prompts with `tc` in the default configuration pass (920: short max 0.0076, chat max 0.187, top-1
99.79 %); chunk and batch invariance, the greedy sample (159 tokens) and fork / copy-on-write / eviction are
bit-identical within `tc`.

### 8.3 Sampling-distribution metrics (additional; the limits above are not replaced)

`results/muse-spa/dist_fast_tc.log`: long prompt, temperature 1.0, top_k 64, top_p 0.95, against the exact pass; the
logits are the run's final residual through the exact output head (the head's GPU arithmetic is not included; check:
at most 0.002 from the GPU's own top-20 logits).

| metric | `fast` | `tc` |
|---|---|---|
| KL(exact, run), mean / max (position) | 2.4e-5 / 0.0061 (1,648) | 3.4e-5 / 0.024 (872) |
| total variation of the sampling distribution, mean / max | 0.0009 / 0.053 | 0.0009 / 0.101 (872) |
| top-k candidate set equal | 86.9 % | 86.7 % |
| candidate set after top-p equal | 96.8 % | 96.7 % |
| argmax equal | 99.96 % | 99.85 % |
| same token with the same random numbers (candidates in token-id order) | 99.52 % | 99.50 % |

Close on average; `tc` is clearly worse at position 872.

## 9. Verdict

* **Shared-prefix grouping: negative, closed.** No bit-identical grouped kernel beats the default at any group size
  for decode rows, and the grouped Tensor-Core form never beats its ungrouped form on forked-decode shapes. Scheduling
  agents by shared pages buys no attention time; sharing is worth keeping for memory.
* **`tc` attention: a real whole-model gain, not a small one**: prompt chunks 1.3..2.2x (growing with position),
  decode 1.2..1.9x in the GPU parts (1.06..1.75x in wall time of the plain cells), 1.21x sustained hot. Its remaining
  headroom is limited: with `tc` the linears are 50..75 % of a step, so a twice faster attention would add at most
  about 10..20 % at 32K and a few per cent at 2K..8K.
* **`tc` cannot be the default today**: it has other bits than `fast` and the default configuration with it is outside
  the fixed long-prompt limits. The reconciliation shows the limit is broken by the float16 linears and the float16
  K/V, with or without `tc`; whether `tc` can be adopted therefore depends on the precision study of those two, not on
  the attention kernel.

## 10. Unverified / open

* One run per arm everywhere; no repeat of the whole-model speed arms; host-time outliers in single decode cells.
* No controlled cold cell: arms start at <= 68 C and warm to 72..83 C; the sustained arms are throttled.
* HBM bytes and L2 hit rate are not measurable here; "MB requested" is arithmetic.
* The new launch rule is not re-measured in one layer; `cp.async` with HOUSHO_GRAPH / HOUSHO_STREAM not run.
* Forked decode with private contexts in the whole model: only `tc`, prefix 2K and part of 8K ran
  (`results/muse-spa/9206_spa_forkdec_tc_a.sh.log`, hot); the `fast` arm was dequeued. No comparison from it.
* The microbenchmarks use synthetic K/V and q.
* `src/native/cuda/muse_layer.cu` and `include/housho/native/cuda/muse_attn.h` were touched outside the branch's file
  list (the `tc` switch value; float32-K/V routing for diagnosis only).
