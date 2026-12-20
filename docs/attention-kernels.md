# Attention kernels: tiling without changing the arithmetic

The twelve attention layers of the checkpoint are block-sparse (QSA): an indexer scores blocks of positions, a token
attends the best 2,048 positions plus the incomplete tail block; 24 query heads share 2 key/value heads of 256
dimensions. The first kernels spent 43 % of an 8,192-token prompt evaluation there
([native-prefill.md](native-prefill.md)).

## What was changed

All three changes keep every floating-point chain exactly as it was (same operands, same order, float32
accumulation), so results are bitwise identical; block selection is untouched.

| Step | First kernel | Now | Per call at 8,192 tokens (1,024 tokens, one layer) |
|---|---|---|---|
| Scores (QK) | one thread per attended position, 12 heads: 13 loads per 12 multiply-adds | a thread carries 4 positions x 12 heads in registers: 16 loads per 48 multiply-adds | 28.8 ms -> 10.0 ms |
| Weighted sum (AV), with the V gather | one thread per head dimension | a thread carries 4 dimensions x 12 heads | 18.3 ms -> 2.2 ms |
| Indexer | pooled key of every position block recomputed for every token | pooled once per run of a sequence, then one thread per (token, block) | 12.8 ms -> about 1.0 ms (0.18 pooling + 0.83 scores, measured in the mixed load) |
| Softmax | unchanged | | 0.37 ms |
| Block selection | unchanged | | 0.49 ms |

`HOUSHO_ATTN_KERNEL=v1` selects the first kernels.

## Checks

| Check | Result |
|---|---|
| Logits after 700 / 2,048 / 3,000 / 8,192 prompt tokens against the first kernels (`native_gdn_chunk_check --load-ref`) | largest difference 0 in all four |
| Selected blocks | identical by construction (scores bitwise equal), confirmed by the logits |
| Generation | identical logits imply identical sampling; agent regression test run 7: 30 of 30 checks, exit code 0 |

## Speed

| Load | First kernels | Tiled |
|---|---|---|
| Prompt, 2,048 tokens | 748 tok/s | 912 tok/s |
| Prompt, 8,192 tokens | 570 tok/s | 817 tok/s |
| Generation, 16 sequences at 4,096 | 224 tok/s | 259 tok/s |
| 17-agent mixed load | 43.0 tok/s | 39.6 tok/s (no measurable effect, see [mixed-load.md](mixed-load.md)) |

## What the kernels do not use, and what is left

* **Tensor Cores: not used in attention.** Scores and sums are scalar float32. A Tensor-Core form needs float16
  queries and a different summation order; it would not be bitwise the same, and this model moves by up to 2 logits
  under mere reordering ([native-prefill.md](native-prefill.md)), so it needs a quality study, not just a kernel.
  After the tiling, scores + weighted sum are about 12 % of an 8,192-token prompt evaluation, which bounds what a
  Tensor-Core form can still give there to about 1.1x.
* HBM traffic: per token and layer the scores read the attended K rows (2,048 x 512 x 2 bytes = 2.1 MB) and the
  sum the V rows (the same); for a 1,024-token run that is 4.3 GB per layer, read from the same 2 x 2.1 MB that
  stay in the L2 cache. Online softmax and fusing scores with the weighted sum would remove the score buffer
  (200 MB per 1,024 tokens), not these reads.
* Not done: fusing the indexer with the score kernel, split-K.

The larger remaining parts of prompt evaluation are the dense projections and the MoE products, both already on
Tensor Cores.
