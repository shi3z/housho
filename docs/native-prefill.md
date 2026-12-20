# Prompt evaluation on the native engine: where the time goes, and what was tried

All numbers: one A100 80 GB, the real checkpoint (IQ4_XS), float16 recurrent state, one sequence, prompt evaluated
in steps of 1,024 tokens. Raw files under `results/native_cuda/` (`nsight_prefill/`, `gdn_chunk/`, `moe_group/`).

## Time by part of the model (Nsight Systems, kernel time)

| Part | 2,048 tokens | 8,192 tokens |
|---|---|---|
| Attention score | 15.2 % | 22.2 % |
| Attention weighted sum | 9.5 % | 14.7 % |
| QSA indexer | (below 0.1 %) | 6.3 % |
| Dense projections (Q8) | 24.5 % | 17.8 % |
| MoE expert up/gate/down | 20.5 % | 15.0 % |
| MoE router and dispatch | 7.5 % | 5.4 % |
| GDN recurrent update and output | 14.5 % | 10.6 % |
| GDN projections | 5.6 % | 5.7 % |
| Everything else | 2.7 % | 2.3 % |
| Kernel time | 2.66 s | 14.53 s |

Prompt evaluation ran at 743 to 916 tok/s for 512 to 2,048 tokens and 553 to 601 tok/s for 8,192 tokens (the
range is run-to-run, with the GPU between 60 and 84 °C).

The delta-net update, the part the chunked rule replaces, is 10.6 to 14.5 % of prompt evaluation. An update that
cost nothing would make prompt evaluation 1.12 to 1.17 times faster. The larger parts at long context are the
twelve attention layers (43 % at 8,192 tokens) and the dense projections.

## Chunked delta rule on the GPU

`k_gdn_update_chunk` (chunks of up to 32 tokens, float32 accumulation, float16 state in and out, one state read
and one write per chunk instead of per token; `HOUSHO_GDN_CHUNK`, off by default) against the token-by-token
kernel, `tests/native_gdn_chunk_check.cpp`:

| Prompt | Sequential | Chunk 16 | Chunk 32 |
|---|---|---|---|
| 512 | 891 tok/s | 898 (1.01x) | 865 (0.97x) |
| 2,048 | 734 tok/s | 741 (1.01x) | 718 (0.98x) |
| 8,192 | 561 tok/s | 558 (0.99x) | 506 (0.90x) |

**No speed-up.** The kernel does the same arithmetic per token as the sequential one plus the chunk's triangular
correction; what it saves is state traffic, and that is not what limits the sequential kernel here.

Correctness against the sequential rule, after the whole prompt (logits of the next token; KL in nats):

| Prompt | Pair | Largest logit difference | KL | Same top-1 | Same greedy continuation |
|---|---|---|---|---|---|
| 512 | chunk 16 vs sequential (both f16 state) | 1.59 | 1.1e-5 | yes | 5 of 48 |
| 2,048 | chunk 16 vs sequential (both f16 state) | 0.79 | 0.044 | yes | 12 of 48 |
| 8,192 | chunk 16 vs sequential (both f16 state) | 3.94 | 1.6e-5 | yes | 48 of 48 |
| 2,048 | chunk 16 vs sequential (both f32 state) | 0.74 | 0.019 | yes | 37 of 48 |
| 2,048 | sequential f16 state vs sequential f32 state | 0.73 | 0.055 | yes | - |
| 2,048 | chunk 16 f16 state vs sequential f32 state | 0.53 | 0.0044 | yes | - |

The chunked rule is not bitwise the sequential rule (different order of float32 additions), and the difference it
makes at the next token is of the size that storing the state as float16 already makes (rows 2 and 5). After
2,048 tokens the next token is a close call between two candidates, and every variant moves it by a few percent
of probability; greedy continuations then part ways within 48 tokens. The CPU reference
(`tests/gdn_chunk_ref_test.cpp`) agrees with the sequential rule to 3e-7 on the state, so the formula is right;
what differs on the GPU is rounding.

**Decision: not enabled.** It changes outputs (within rounding) and buys nothing. Not done: chunks of 64 to 256
and a Tensor-Core formulation. With the update at 10.6 to 14.5 % of prompt evaluation they cannot give more than
1.17x, and prompt tokens that are not evaluated at all (see [prefill-amplification.md](prefill-amplification.md))
are the larger lever. They stay open.

## MoE: tokens grouped by expert

The engine already groups the (token, expert) pairs of a step by expert; one block of the Tensor-Core product
decodes an expert's weights once for up to 8 tokens. Measured (`HOUSHO_MOE_STATS`), per layer and step:

| Load | Tokens per step | Experts used | Blocks (groups of 8) | Weight MiB read per token: ungrouped / groups of 8 / groups of 16 / each expert once |
|---|---|---|---|---|
| Prompt, 2,048 tokens | 1,024 | 388 | 1,482 | 23.10 / 3.34 / 1.97 / 0.88 |
| Prompt, 8,192 tokens | 1,024 | 425 | 1,493 | 23.10 / 3.37 / 2.00 / 0.96 |
| Generation, 16 sequences | 16 | 73 | 75 | 23.10 / 10.86 / 10.59 / 10.59 |
| Generation, 1 sequence | 1 | 10 | 10 | 23.10 / 23.10 / 23.10 / 23.10 |

Each token uses 10 experts; the busiest expert takes 4 to 7 % of a step's pairs.

* In prompt evaluation grouping already removes 86 % of the weight reads; in generation with 16 sequences the 160
  pairs fall on 73 different experts, so there is almost nothing to share (10.86 against a floor of 10.59).
* New: `HOUSHO_MOE_GROUP=16` lets a block serve 16 tokens of an expert (the decoded operands feed two column
  sets). Weight reads in prompt evaluation fall from 3.34 to 1.97 MiB per token. **The logits are bit-identical to
  groups of 8** (largest difference 0 at 700 and 2,048 tokens; each token's column goes through the same
  operations). Prompt evaluation: 555 -> 578 tok/s at 8,192 tokens (+4 %), 743 -> 753 at 2,048 (+1 %);
  generation at 16 sequences unchanged within noise (229.5 vs 225.5 tok/s). Expert selection is untouched.
