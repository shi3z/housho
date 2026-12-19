#!/usr/bin/env python3
"""Write a tiny random-weight GGUF with the qwen4exp architecture.

The file has the same structure as Qwen3.8 Flash Next (gated-delta-net layers, an
attention layer with the block-sparse indexer every fourth layer, hyper-connections,
the per-layer n-gram embedding, a mixture of experts) at a size that runs on the CPU in
milliseconds. Its outputs mean nothing; it exists so that cache and scheduler changes can
be compared against an uncached run without the GPU.

The indexer budget is 16 positions, so the sparse selection is active from 20 tokens on.

usage: make_tiny_qwen4exp.py <gguf-py directory> <output.gguf> [seed] [--no-ple] [--layers N]
"""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import gguf  # noqa: E402

out = sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else 1
NO_PLE = "--no-ple" in sys.argv
rng = np.random.default_rng(seed)

ARCH = "qwen4exp"
N_LAYER = int(sys.argv[sys.argv.index("--layers") + 1]) if "--layers" in sys.argv else 8
N_EMBD = 64
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = 16
N_VOCAB = 512
N_EXPERT = 8
N_EXPERT_USED = 2
N_FF = 32
SSM_STATE = 8
SSM_GROUP = 2
SSM_RANK = 4
SSM_CONV = 4
HC = 4
HC_LR = 8
IDX_HEADS = 2
IDX_DIM = 8
IDX_TOP_K = 16
RATIO = 4
PLE_NGRAM = 3
PLE_HEADS_PER = 8
PLE_DIM = 4          # heads * dim = n_embd
PLE_CONV = 4

hc_dim = HC * N_EMBD
key_dim = SSM_STATE * SSM_GROUP
value_dim = SSM_STATE * SSM_RANK
conv_dim = key_dim * 2 + value_dim

w = gguf.GGUFWriter(out, ARCH)
w.add_string("general.name", "tiny qwen4exp (random weights, tests only)")
k = lambda s: f"{ARCH}.{s}"  # noqa: E731
w.add_uint32(k("block_count"), N_LAYER)
w.add_uint32(k("context_length"), 8192)
w.add_uint32(k("embedding_length"), N_EMBD)
w.add_uint32(k("vocab_size"), N_VOCAB)
w.add_uint32(k("attention.head_count"), N_HEAD)
w.add_uint32(k("attention.head_count_kv"), N_HEAD_KV)
w.add_array(k("rope.dimension_sections"), [2, 1, 1, 0])
w.add_float32(k("rope.freq_base"), 10000.0)
w.add_float32(k("attention.layer_norm_rms_epsilon"), 1e-6)
w.add_uint32(k("expert_count"), N_EXPERT)
w.add_uint32(k("expert_used_count"), N_EXPERT_USED)
w.add_uint32(k("attention.key_length"), HEAD_DIM)
w.add_uint32(k("attention.value_length"), HEAD_DIM)
w.add_uint32(k("expert_feed_forward_length"), N_FF)
w.add_uint32(k("expert_shared_feed_forward_length"), N_FF)
w.add_uint32(k("ssm.conv_kernel"), SSM_CONV)
w.add_uint32(k("ssm.state_size"), SSM_STATE)
w.add_uint32(k("ssm.group_count"), SSM_GROUP)
w.add_uint32(k("ssm.time_step_rank"), SSM_RANK)
w.add_uint32(k("ssm.inner_size"), value_dim)
w.add_uint32(k("full_attention_interval"), 4)
w.add_uint32(k("rope.dimension_count"), 8)
w.add_uint32(k("hyper_connection.count"), HC)
w.add_uint32(k("hyper_connection.low_rank"), HC_LR)
w.add_uint32(k("attention.indexer.head_count"), IDX_HEADS)
w.add_uint32(k("attention.indexer.key_length"), IDX_DIM)
w.add_uint32(k("attention.indexer.top_k"), IDX_TOP_K)
w.add_array(k("attention.compress_ratios"), [RATIO if (i + 1) % 4 == 0 else 0 for i in range(N_LAYER)])

n_ple_heads = (PLE_NGRAM - 1) * PLE_HEADS_PER
primes = [1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097][:n_ple_heads]
offsets = [int(x) for x in np.cumsum([0] + primes[:-1])]
ple_rows = ((sum(primes) + 63) // 64) * 64
if not NO_PLE:
    w.add_array(k("ple.layers"), [1])
w.add_uint32(k("ple.ngram_size"), PLE_NGRAM)
w.add_uint32(k("ple.heads_per_ngram"), PLE_HEADS_PER)
w.add_uint32(k("ple.conv_kernel"), PLE_CONV)
w.add_uint32(k("ple.eos_token_id"), 0)
w.add_uint32(k("ple.image_token_id"), 1)
w.add_uint32(k("embedding_length_per_layer_input"), PLE_DIM)
w.add_key_value(k("ple.layer_multipliers"), [23703573157769, 20109073645365, 8052911324071],
                gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
w.add_key_value(k("ple.head_offsets"), offsets, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
w.add_key_value(k("ple.head_vocab_sizes"), primes, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)

w.add_string("tokenizer.ggml.model", "none")


def mat(*ne, scale=None):
    """A tensor with ggml dimensions ne (first dimension is the row length)."""
    fan_in = ne[0]
    s = scale if scale is not None else 1.0 / np.sqrt(fan_in)
    return (rng.standard_normal(tuple(reversed(ne))) * s).astype(np.float32)


def gain(n):
    return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)


def add(name, arr):
    w.add_tensor(name, arr)


add("token_embd.weight", mat(N_EMBD, N_VOCAB, scale=1.0))
add("output.weight", mat(N_EMBD, N_VOCAB))
add("output_hc_norm.weight", gain(hc_dim))
add("output_hc_down.weight", mat(hc_dim, HC_LR))
add("output_hc_up.weight", mat(HC_LR, hc_dim))
if not NO_PLE:
    add("per_layer_token_embd.weight", mat(PLE_DIM, ple_rows, scale=1.0))

for il in range(N_LAYER):
    b = f"blk.{il}."
    for part in ("attn", "ffn"):
        add(b + f"hc_{part}_norm.weight", gain(hc_dim))
        add(b + f"hc_{part}_down.weight", mat(hc_dim, HC_LR))
        add(b + f"hc_{part}_up.weight", mat(HC_LR, hc_dim))
        add(b + f"hc_{part}_inject.weight", mat(hc_dim, HC))

    if (il + 1) % 4 == 0:
        add(b + "attn_q.weight", mat(N_EMBD, HEAD_DIM * N_HEAD * 2))
        add(b + "attn_k.weight", mat(N_EMBD, HEAD_DIM * N_HEAD_KV))
        add(b + "attn_v.weight", mat(N_EMBD, HEAD_DIM * N_HEAD_KV))
        add(b + "attn_output.weight", mat(HEAD_DIM * N_HEAD, N_EMBD))
        add(b + "attn_q_norm.weight", gain(HEAD_DIM))
        add(b + "attn_k_norm.weight", gain(HEAD_DIM))
        add(b + "indexer.q_proj.weight", mat(N_EMBD, IDX_HEADS * IDX_DIM))
        add(b + "indexer.k_proj.weight", mat(N_EMBD, IDX_DIM))
        add(b + "indexer.q_norm.weight", gain(IDX_DIM))
        add(b + "indexer.k_norm.weight", gain(IDX_DIM))
    else:
        add(b + "attn_qkv.weight", mat(N_EMBD, conv_dim))
        add(b + "attn_gate.weight", mat(N_EMBD, value_dim))
        add(b + "ssm_conv1d.weight", mat(SSM_CONV, conv_dim, scale=0.5))
        add(b + "ssm_dt.bias", (0.1 * rng.standard_normal(SSM_RANK)).astype(np.float32))
        add(b + "ssm_a", (-1.0 + 0.1 * rng.standard_normal(SSM_RANK)).astype(np.float32))
        add(b + "ssm_beta.weight", mat(N_EMBD, SSM_RANK))
        add(b + "ssm_alpha.weight", mat(N_EMBD, SSM_RANK))
        add(b + "ssm_norm.weight", gain(SSM_STATE))
        add(b + "ssm_out.weight", mat(value_dim, N_EMBD))

    if il == 1 and not NO_PLE:
        add(b + "ple_key.weight", mat(N_EMBD, hc_dim))
        add(b + "ple_value.weight", mat(N_EMBD, N_EMBD))
        add(b + "ple_norm_key.weight", gain(hc_dim))
        add(b + "ple_norm_query.weight", gain(hc_dim))
        add(b + "ple_norm_conv.weight", gain(hc_dim))
        add(b + "ple_conv1d.weight", mat(PLE_CONV, hc_dim, scale=0.5))

    add(b + "ffn_gate_inp.weight", mat(N_EMBD, N_EXPERT))
    add(b + "ffn_down_exps.weight", mat(N_FF, N_EMBD, N_EXPERT))
    add(b + "ffn_gate_exps.weight", mat(N_EMBD, N_FF, N_EXPERT))
    add(b + "ffn_up_exps.weight", mat(N_EMBD, N_FF, N_EXPERT))
    add(b + "ffn_gate_inp_shexp.weight", mat(N_EMBD))
    add(b + "ffn_gate_shexp.weight", mat(N_EMBD, N_FF))
    add(b + "ffn_up_shexp.weight", mat(N_EMBD, N_FF))
    add(b + "ffn_down_shexp.weight", mat(N_FF, N_EMBD))

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"wrote {out}")
