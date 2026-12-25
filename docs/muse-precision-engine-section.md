# Section prepared for `docs/engine-optimizations.md` (branch `muse-prec`; the coordinator merges)

Source: `docs/muse-precision-study.md` part II (sections 8-17). Every number is MEASURED on the A100 (slot named)
unless marked ARITHMETIC. Figures: `results/muse-prec/frontier/*.png` (written by `scripts/prec/frontier.py`).

### 3.x Precision arms: where the default loses accuracy and what removing the loss costs

![Speed x memory of every precision arm](../results/muse-prec/frontier/frontier_speed_capacity.png)

*Figure: speed (worst of decode 1 / 8 / 32 / 64 rows and the 1,024-row chunk) against K/V capacity, both in
percent of the default; filled points pass every fixed accuracy limit on all six prompts. The goal corner
(90 %, 90 %) is empty.*

**Problem.** The default rounds twice to 11 significand bits: the input activations of every Tensor-Core product
(float16 for `mma`) and the stored K and V (float16 rows). Each is a relative error of about 1e-4, harmless at most
positions, but the exact model amplifies an early error up to 1e4 times at a few positions of long prompts. Against
a float64 pass of the same weights the default fails the fixed limits on five of six prompts (worst: max |dlogit|
3.57, top-1 99.40 % with 16 flips at reference margins >= 0.05, hidden error 2.1e-2). The default is unchanged by
this section: everything below is behind default-off switches, and the default's logits of every new binary were
compared bit for bit with the earlier dump.

**What is needed (ESTABLISHED on two prompts by leaving out one group of four layers at a time):** no small set
of sensitive layers exists. Layers 0..~27 are all needed: every product class, sliding and global layers, K and V.
Only the depth can be cut.

**Three arms.**

| | default (fast) | third configuration | high-precision arm |
|---|---|---|---|
| switches | none | `HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO8=0-27` | `HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all` |
| products | float16 activations | layers 0..27 and the head: activations as two float16 terms in one launch | all layers so |
| K/V | float16 rows | layers 0..27: float16 + int8 residual with a float16 scale per position and head (1.5x) | two float16 planes (2x) |
| max abs dlogit, worst of 6 prompts (limit 0.5) | 3.57 | 0.091 | 0.089 |
| mean abs dlogit, worst prompt (limit 0.015) | 0.0169 | 0.0018 | 0.0001 |
| top-1, worst prompt; flips at margins >= 0.05 | 99.40 %; 16 | 99.90 %; 0 | 100.00 %; 0 |
| fixed limits | fails | passes on all six prompts | passes on all six prompts |
| decode step at 1 / 8 / 32 / 64 rows (2,048 prefix, cool card) | 100 % | 88 / 82 / 92 / 77 % | 87 / 76 / 92 / 69 % |
| 1,024-row prompt chunk | 100 % | 75 % | 66 % |
| sustained decode, 32 sequences, 83-84 C | 100 % (450 tok/s) | 91 % (408 tok/s) | 83 % |
| scheduler with an agent trace (`trace_replay`, 31,411 tokens, 83-84 C) | 100 % (137.7 s) | 87 % (158.8 s) | not run without check switches |
| K/V bytes per position | 53,248 | 69,144 | 106,496 |
| sequences at 8K / 32K / 64K, 61.57 GiB pool (ARITHMETIC) | 341 / 127 / 69 | 261 / 96 / 52 (77 / 76 / 75 %) | 170 / 63 / 34 (50 %) |

**How.**

* *Split products.* `x = hi + lo` with `hi = float16(x)`, `lo = float16(x - hi)`; the low terms are T more "tokens"
  of the same launch, so a matrix is read and its 4-bit codes converted once. Bit-identical to two launches.
* *K/V residual.* The float16 row stays where it is; `n = rint((x - float16(x)) / scale)` as int8 beside it, two
  layers per extra plane of the same page pool, scales in the pool's index plane. Pages, forks, copy on write,
  trims, eviction and the ring work on pages and are untouched. The attention of those layers is the Tensor-Core
  kernel with both terms in its products.

**Correctness of the third configuration** (slots 853, 855, 857): default bits unchanged; prefill in 1,024-row
chunks = one token per step on 626 / 626 positions; 64- and 333-row chunks, a sequence beside others, one of 8
sequences per step, fork with copy on write, eviction to the host tier and back: bit-identical in every case;
ring on = ring off; `trace_replay` with 4 agent sessions x 6 turns (3,503 steps, poison and page-table checks):
every session identical ring on / off, 0 errors, peak `memory.used` 23.1 GiB with a 24 GiB pool budget (a check
of the scheduler and the K/V machinery: the replay's greedy token hash is the same for the default and both
precise arms, so it does not test the arithmetic).

**The goal of 90 % speed and capacity is not met, and the limits are measured.**

* Speed: the products are 56 % of a default prompt chunk; a second Tensor-Core term in n layers costs
  `1 + 0.56 c n / 52`. 90 % needs `c n <= 10.3`; accuracy needs n = 28, so c <= 0.37. Measured c: 1.0 for the
  float16 low term (exact), 0.79 for an int8 low term inside the same launch (`HOUSHO_MUSE_TC_SPLIT_FORM=lo8`,
  built; it passes the two search prompts and fails a held-out prompt: max 0.61), TF32 inputs are no better than
  float16 (same 10 fraction bits, truncating, twice the instructions; probe on this card).
* Capacity: the residual needs all 8 bits for K and for V at every position of layers 0..27. Rejected by a fixed
  limit on at least one prompt: 6-bit residuals, K residual only, int16 rows (same bytes as the default),
  residuals of the global layers only for the most recent 2,048 positions.

**Negative results worth keeping** (all MEASURED): shallower depth (24 layers: max 0.70); int16 + scale K/V in any
mixture (passes the search prompts, fails the held-out Japanese prompt: 0.83-3.3); sparse residual correction of
the largest rounding errors (15 % of a row holds only 76-93 % of its rounding energy); per-row power-of-two
scaling (ARITHMETIC: float16 is already a floating format).

**Not measured:** agent task success under any arm (a different axis from numerical accuracy); speed at 8K / 32K
prefixes; capacity of the third configuration by filling a pool; prompts longer than 8,700 tokens.
