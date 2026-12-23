# NemoChonk architecture (stage 1: CPU reference)

Model: `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, `general.architecture = nemochonk`.
Everything below was read from the upstream reference checkout (`llama.cpp-ref`) and from the
GGUF header (`docs/nemochonk-config.txt`, `docs/nemochonk-tensors.txt`); nothing is inferred
from the model's name or from other models. Upstream sources are named as *file: function*.

Native implementation: `include/housho/native/nemochonk.h`, `src/native/nemochonk_ref.cpp`.
Check against the reference: `tests/nemochonk_ref_check.cpp` (section 7).

## 1. Shape of the model

| | |
|---|---|
| blocks | 40 |
| width `d` | 3072 |
| vocabulary | 262144 |
| residual streams | 3 (`hyper_connection.count`) |
| recurrent blocks (`head_count_kv[il] == 0`) | 32 |
| attention blocks (`head_count_kv[il] == 1`) | 8: layers 3, 7, 12, 17, 22, 27, 32, 36 |
| dense FFN (`feed_forward_length[il] = 12288`) | 4: layers 0, 1, 38, 39 |
| MoE FFN (`expert_feed_forward_length[il] = 4096`) | 28 (20 recurrent + all 8 attention blocks) |
| no FFN at all | 8: layers 2, 6, 11, 16, 21, 26, 31, 35 |
| experts | 512, 10 used per token, latent width 768, one shared expert |

Weight encodings as stored: expert tensors `ffn_up_exps` / `ffn_down_exps` are MXFP4 (GGUF
type 39, 44.6 GiB), most matrices Q8_0 (4.9 GiB), the 3x3 stream mixers and `indexer.proj`
BF16, vectors and `ffn_gate_inp`, `ssm_conv1d` F32. The native code keeps all of them as
stored and decodes rows on demand from the file mapping.

Constants that are set by the loader and are **not** in the file
(`src/models/nemochonk.cpp: load_arch_hparams`): `relu_clamp = 16`,
`ssm_householder_count = 3` (updates per token), value head width 64 (the loader requires
`ssm.inner_size == 64 * ssm.group_count`).

## 2. Residual streams (`nemochonk.cpp: build_trunk`)

Three streams `s_0..s_2`, each of width `d`, all initialised with the token embedding.

```
read(w, norm):        x = rms_norm( sum_s w[s] * s_s ) * norm          eps = attention.layer_norm_rms_epsilon = 1e-5
write(mix, w, u):     s_j <- sum_s mix[j][s] * s_s + w[j] * u          mix is 3x3 (BF16), w has 3 entries (F32)
rms_norm(x) = x / sqrt(mean(x^2) + eps)
```

Per block:

```
cur      = read(hc_attn_read, attn_norm)
shortcut = read(hc_moe_read, ffn_pre_exp_norm)      MoE blocks only; read BEFORE the mixer writes
cur      = GDP(cur) on recurrent blocks, MQA(cur) on attention blocks
write(hc_attn_mix, hc_attn_write, cur)
if the block has ffn_norm:
    cur = read(hc_ffn_read, ffn_norm)
    cur = MoE(cur, shortcut)  or  ffn_down * act(ffn_up * cur)
    write(hc_ffn_mix, hc_ffn_write, cur)
```

Output: `logits = output.weight * read(hc_head_read, output_norm)`.

`act(x) = ( relu( 16 * tanh(x / 16) ) )^2` (`llama-graph.cpp: build_ffn`, case
`LLM_FFN_RELU_SQR`, with `build_relu_clamp`). The same activation is used by the dense FFN,
the shared expert and the routed experts.

## 3. Recurrent mixer, "GDP" (`nemochonk.cpp: build_gdp`, `delta-net-base.cpp`)

G = 24 groups, key width K = 128, value width V = 64, R = 3 update steps per token.

```
qkv = [ attn_q * x (G*K = 3072) | attn_k * x (R*G*K = 9216) | attn_v * x (R*G*V = 4608) ]      16896 channels
c   = silu( causal depthwise conv, kernel 4, over qkv )       out[ch] = sum_{i<4} in[t-3+i][ch] * w[ch][i]
                                                              window = the previous 3 raw inputs per channel
q, k: L2-normalised per group (build_gdn_l2_norm: rms_norm with eps 1e-6/K, then * 1/sqrt(K))
beta = sigmoid( ssm_beta * x )                                 72 values, index r*G + g
g    = softplus( ssm_alpha * x + ssm_dt.bias ) * ssm_a         24 values (clamped to [decay_min, 0] only if
                                                               ssm.decay_min < 0; the key is absent here)
per group, state S (V x K):
    for r in 0..2:
        if r == 0: S *= exp(g)
        delta = ( v_r - S k_r ) * beta_r
        S    += delta k_r^T
    o = S q / sqrt(K)
out = o * silu( attn_gate * x )                 1536
out = rms_norm per group (over 64) * ssm_norm
return attn_output * out                        1536 -> 3072
```

The reference allocates the state as K x K = 128 x 128 per group and pads the value from 64
to 128 with zeros, so half of every state matrix stays exactly zero. The native code keeps
only the 64 x 128 part that can be non-zero.

## 4. Attention mixer, "MQA" (`nemochonk.cpp: build_mqa`, `llama-graph.cpp: build_attn`)

16 query heads of width 256, **one** key/value head of width 256:

```
q = attn_q * x  (4096)      k = attn_k * x  (256)      v = attn_v * x  (256)
head h:  a = softmax_p( q_h . k_p / sqrt(256) )  over the selected positions p,   o_h = sum_p a_p v_p
return attn_output * [o_0 .. o_15]                    4096 -> 3072
```

There is no positional encoding of any kind in this graph: no RoPE is applied to q or k
(`rope.freq_base` is present in the file and unused). Order information reaches the
attention blocks only through the recurrent blocks.

### Indexer (`nemochonk.cpp: build_indexer_top_k`, `ggml.c: ggml_lightning_indexer`, `ggml_top_k`)

Each attention block also caches one indexer key per position:

```
key_p = layer_norm( indexer.attn_k * x ) * indexer.k_norm.weight + indexer.k_norm.bias       128, eps = attention.layer_norm_epsilon = 1e-6
```

The reference builds the selection only when the cache holds more than `top_k = 2048`
positions; otherwise every visible position is attended. When it selects:

```
qi  = indexer.attn_q_b * ( layer_norm(x) * indexer.q_norm.weight + indexer.q_norm.bias )     4 heads x 128
w   = ( indexer.proj * x ) / sqrt(4 * 128)                                                   4
score_p = sum_h relu( qi_h . key_p ) * w_h
selected = the top_k positions by score
```

The current position is a candidate like any other and is not guaranteed to be attended.

## 5. MoE (`nemochonk.cpp: build_moe`, `llama-graph.cpp: build_moe_ffn`)

Input `x = read(hc_ffn_read, ffn_norm)`, router input `shortcut` (section 2).

```
p        = sigmoid( ffn_gate_inp * shortcut )                 512      (expert_gating_func = 2)
sel      = top 10 of ( p + exp_probs_b )                               (router_bias_space = "score";
                                                                        "logit" would add the bias before the sigmoid)
w_e      = p_e / max( sum_{e in sel} p_e , 6.103515625e-5 ) * 3.16     (expert_weights_norm, expert_weights_scale)
latent   = ffn_latent_down * shortcut                         768
routed   = sum_{e in sel} w_e * ffn_down_exps[e] * act( ffn_up_exps[e] * latent )       768 -> 4096 -> 768
routed   = rms_norm(routed) * ffn_routed_norm
out      = ffn_down_shexp * act( ffn_up_shexp * x )  +  ffn_latent_up * routed
```

Note that the experts work in the 768-wide latent of the *shortcut* read, not on `x`.

## 6. Differences from the Qwen model that matter for the CUDA engine

### What is the same

Streams with read/write mixing, delta-net state with a causal convolution window, attention
with shared positional pages plus an indexer, MoE with a shared expert. The division of
state into "positional rows in shared pages" and "recurrent state copied by a fork"
(`QwenState`) carries over unchanged (`NemoState`).

### Per-sequence state

Recurrent state, copied on fork (32 recurrent blocks):

| | elements | float32 | float16 |
|---|---|---|---|
| delta-net state, as the reference allocates it: 32 x 24 x 128 x 128 | 12,582,912 | 50,331,648 B (48.0 MiB) | 25,165,824 B (24.0 MiB) |
| delta-net state, non-zero half only: 32 x 24 x 64 x 128 | 6,291,456 | 25,165,824 B (24.0 MiB) | 12,582,912 B (12.0 MiB) |
| convolution windows: 32 x 3 x 16896 | 1,622,016 | 6,488,064 B (6.19 MiB) | 3,244,032 B (3.09 MiB) |
| **total with the non-zero half** | 7,913,472 | **31,653,888 B (30.2 MiB)** | **15,826,944 B (15.1 MiB)** |
| total as the reference allocates | 14,204,928 | 56,819,712 B (54.2 MiB) | 28,409,856 B (27.1 MiB) |

(The check prints 30,912 KiB for the native state = 31,653,888 B.) There is no PLE token
window in this model.

Positional rows, shared between forks (8 attention blocks):

```
per position: 8 x ( 256 key + 256 value + 128 indexer key ) = 5,120 elements = 20,480 B float32 / 10,240 B float16
```

Key and value are **one** head of 256 per block (the 16 query heads share it), so a position
is much cheaper than in a model with per-head K/V. The reference's default cache type is
float16.

### Kernels of the existing engine (`src/native/cuda/*.cu`)

This is a reading of the kernel list against the formulas above, not something that was
built or run: no CUDA code was touched or executed in this stage.

Likely reusable with other dimensions:

* embedding lookup, argmax, stream read/write (`k_mix_*`, `k_combine`) provided they accept a
  full 3x3 mix matrix (this model has no low-rank mixer),
* dense products with Q8_0 weights (`dense.cu`),
* convolution (`k_gdn_conv`: kernel 4, 16896 channels), L2 normalisation (`k_l2`), gate
  (`k_gdn_gate`, `k_silu_mul`),
* attention scoring / softmax / output (`k_attn_*`) and the page tables (`kv.cu`), with one
  K/V head broadcast to 16 query heads and **without** rotation of q and k,
* indexer scoring and selection (`k_idx_score*`, `k_idx_select`): same score formula
  (relu of head products, weighted sum); keys are per position, no pooling
  (`k_idx_pool` has no counterpart: there is no compression ratio in this model).

New or to be changed:

* **MXFP4 expert products**: 17 bytes per 32 weights (1 scale byte, 32 4-bit codes). The
  expert rows have to be decoded in the kernel (16-entry table times a power of two); no
  existing tile layout covers this encoding. 44.6 GiB of expert weights stay as stored.
* **Delta-net update with 3 steps per token** and a rectangular 64 x 128 state: decay only
  before the first step, three different k / v / beta per token, one q. `k_gdn_update*`
  would need a step loop; whether it can take a non-square state has to be checked.
* **MoE in a latent**: router and `latent_down` read the *shortcut*; experts are
  768 -> 4096 -> 768; sigmoid gating with a bias added for selection only, normalised
  weights times 3.16; RMS norm of the routed sum; `latent_up`; plus the shared expert on
  the other input.
* **Activation** `relu(16 tanh(x/16))^2` instead of SiLU-gated FFNs.
* **Group RMS norm** on the delta-net output (per group over 64) and LayerNorm (mean
  removed, with bias) in the indexer.
* Blocks without FFN (8) and blocks with a plain dense FFN of 12288 (4).
* Two reads per MoE block taken at different times (the shortcut before the mixer write).

## 7. Numerical check against llama.cpp (CPU)

`nemochonk_ref_check` evaluates 28 fixed token ids (BOS + 27,
`tests/data/nemochonk_ref_ids.inc`) one token at a time in both implementations. The
reference context uses a float32 K/V cache, no flash attention and no weight repacking
(`use_extra_bufts = false`, which also keeps the weights in the file mapping).

### What the reference's CPU backend actually computes

The CPU backend rounds the *activations* before each product with stored weights, by the
weight type (`ggml-cpu.c: ggml_compute_forward_mul_mat`, `vec_dot_type`):

* Q8_0 and MXFP4 weights: the activation vector is quantised to Q8_0 (blocks of 32, scale
  `max|x| / 127` stored as float16, 8-bit codes),
* BF16 weights (the 3x3 mixers, `indexer.proj`): the activation is rounded to bfloat16.
  For the mixers the "activation" is the residual streams themselves, so **the streams lose
  all but 8 significand bits at every write** on this backend,
* F32 weights: no rounding.

The native reference can emulate this (`NemoRef::backend_rounding`) or compute in plain
float32.

### Consequence: the comparison floor

With 8-bit activation codes the output is not a continuous function of the input. A
difference in the last bit of an activation (summation order, float vs double
accumulation) moves a code by one step somewhere, which changes that product by about
1e-3 of its scale; 40 blocks, the router's top-10 selection and the recurrent state amplify
it. The check measures this floor directly with a control that involves the native code
only: the same run with the token embedding multiplied by (1 + 1e-6).

Measured (28 tokens, 8 threads):

| comparison | max abs logit difference over the positions | top-1 equal | top-10 overlap |
|---|---|---|---|
| [A] native with backend rounding vs reference | 0.132 .. 1.292 (worst at position 6) | 27/28 | 276/280 |
| [B] native float32 vs reference | 0.170 .. 1.034 | 26/28 | 277/280 |
| [C] control: native rounding vs native rounding, input times 1+1e-6 | 0.131 .. 4.680 | 27/28 | 277/280 |
| [C] control: native float32 vs native float32, input times 1+1e-6 | 9.5e-7 .. 8.6e-6 | 28/28 | 280/280 |
| [T] native rounding, each block started from the reference's streams and state | 2.4e-6 .. 5.5e-6 (last blocks only) | 28/28 | 280/280 |

So the end-to-end difference [A] is of the same size as what a 1e-6 relative change of the
input does to the rounded computation itself ([C], first row), while the float32
computation is stable ([C], second row). End-to-end logits therefore cannot show more than
"same distribution up to this floor"; the top-1 differences are positions where the two
best tokens are closer than the floor.

The evidence that the architecture is implemented correctly is [T]: with every block
started from the reference's streams, and every recurrent block from the reference's state
and convolution window, the streams after the block agree as follows (relative difference
max|d| / max|x|, per block and position):

| block kind | n | median | 90 % | max | experts chosen |
|---|---|---|---|---|---|
| recurrent, no FFN | 224 | 1.7e-8 | 9.5e-8 | 5.4e-6 | |
| recurrent + dense FFN | 112 | 1.4e-7 | 7.7e-4 | 2.5e-3 | |
| recurrent + MoE | 560 | 7.1e-8 | 3.4e-5 | 2.5e-3 | same set in all |
| attention + MoE | 224 | 9.8e-7 | 4.3e-4 | 3.0e-3 | same set in all |

Expert sets: 0 of 784 differ in [T] (163 of 784 in the free-running [A]). The tail (up to
3e-3) is the same code-flip effect inside one block: the FFN input depends on the mixer
output computed in the same block.

Other checks:

* MXFP4 decoder: synthetic blocks against an independent formula
  (`tests/native_mxfp4_test.cpp`, 32768 elements, 0 differ) and 3584 random rows of the 56
  real expert tensors against ggml's decoder (8,716,288 elements, 0 differ bitwise).
* Indexer with `--top-k 8` (metadata override on both sides; 20 positions x 8 blocks = 160
  selections): in [T] 0 of 160 selections differ, max score difference 5.8e-4; free-running
  23 of 160 differ (inputs already differ by the floor above).
* `--f16-cache` (the reference's default float16 K/V and indexer-key cache, emulated): [T]
  max logit difference 5.2e-6, 28/28, expert sets 0 of 784 differ.

### What the check does not cover

* The indexer selection with the model's own `top_k = 2048` (needs more than 2048
  positions). It is covered only through the `--top-k` override on 28 tokens.
* Sequences longer than 28 tokens; batches of more than one token per call; several
  sequences; state save/restore; fork.
* Ties in the top-k selection (section 8).
* The GPU backends of the reference, which do not round activations the way the CPU
  backend does. Which of the two the CUDA engine should be compared with is an open
  question (section 8).
* Generation quality. Only logits for fixed ids were compared; no text was generated.

## 8. Open questions and things in the reference that look wrong

Nothing here was "fixed" silently; the native code follows the reference in each case.

1. **Streams rounded to bfloat16 on the CPU backend.** The mixers are stored as BF16 and the
   CPU `mul_mat` converts the other operand to the weight type, so the residual streams are
   rounded to 8 significand bits at every write (twice per block). This looks like an
   accident of the weight type, not a design: a backend that computes the product in
   float32 gives a different (more precise) result. Open: what the model was trained /
   validated with, and which behaviour the CUDA engine should reproduce.
2. **Q8_0 activation quantisation** for all Q8_0 and MXFP4 products on the CPU backend makes
   the reference discontinuous (section 7). The block scale is stored as float16; blocks
   whose scale underflows to zero are decoded as zero (the native emulation does the same).
   Consequence for stage 2: a CUDA engine cannot be validated against the CPU reference
   by end-to-end logits tighter than about 1 logit; a per-block check with forced inputs
   (as [T]) is needed.
3. **No positional encoding in the attention blocks**; `rope.freq_base` is in the file and
   unused by the graph. Probably intended (order comes from the recurrent blocks), noted
   because the key suggests otherwise.
4. **State allocated 128 x 128 with a permanently zero half** (value padded 64 -> 128):
   twice the memory and work in the reference. Harmless numerically.
5. **Top-k tie order is unspecified** (`ggml_top_k` uses `std::partial_sort`; the router and
   the indexer both use it). The native code takes the lowest index first. Not exercised
   by the test.
6. **The current token is not guaranteed to be attended** once the indexer selects; it is
   only one of the candidates. Follows the reference; whether intended is unknown.
7. **Indexer selection threshold.** The reference decides by the size of the cache view
   (`cache->get_n_kv() > top_k`; `llama-kv-cache.cpp: get_n_kv` pads the number of used
   cells to a multiple of 256), the native code by the number of visible positions of the
   sequence. For one sequence these give the same attended set: when the reference selects
   although no more than `top_k` positions are visible, the extra selected cells are masked
   in the attention. With several sequences in one reference cache the selection would
   run over cells of other sequences as well (masked); not examined further and not tested.
8. **Stricter than the reference** (rejected by `NemoConfig::from`, deliberately): files
   with `nextn_predict_layers != 0` (the MTP head is not implemented), per-layer different
   `expert_used_count`, files with `prism.hadamard.version`, `general.tensor_extra.name`
   or `*.scale` / `*.input_scale` tensors (none of them occur in this file).
9. `ggml_prec` hints in the graph are ignored by the CPU backend. The "amax" rescaling of
   the expert input in `build_moe_ffn` applies only to the architectures listed in
   `llama-arch.cpp: llm_arch_mmid_down_bf16`; `nemochonk` is not in that list, so it is not
   part of this model's graph and is not implemented natively.
10. **The reference does not agree with itself across CPU code paths.** With weight
   repacking enabled (`use_extra_bufts = true`, the default) the same comparison gave
   max abs logit differences of 0.155 .. 5.202 against the same native run (0.132 .. 1.292
   without repacking): the two reference configurations differ from each other by the same
   floor. The default also copies all MXFP4 tensors into anonymous memory (measured
   RssAnon 47 GB), which is why the check turns it off.
