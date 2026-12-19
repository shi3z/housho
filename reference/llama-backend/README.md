# Reference backend (llama.cpp, patched)

`housho-reference.patch` is the full diff of the private backend copy against the
llama.cpp tree it was taken from (unsloth `qwen3.8-flash-next` branch, commit `6c5afc86a`).
It is kept as the **numerical reference** for HOUSHO's own engine and is not part of the
production inference path.

Apply with `git apply housho-reference.patch` in a checkout of that commit.

## What the patch contains

Fixes for three faults that are present in the unmodified tree (each can be switched back
on to reproduce the old behaviour):

| Fault | Where | Effect | Switch |
|---|---|---|---|
| PLE n-gram history is looked up by the index of a token in the whole batch instead of its index within its own sequence | `llm_graph_input_ple::set_input`, `src/models/qwen4exp.cpp` | every sequence of a batch except the first gets an EOS-padded n-gram window on each call; with one token per sequence that is every decoding step | `HOUSHO_PLE_FIX=0` |
| stream copies queued on the indexer cache by `seq_cp` are never carried out (the update context covers the attention cache and the recurrent state only) | `llama_memory_hybrid_idx_context`, `src/llama-memory-hybrid-idx.cpp` | a copied sequence chooses its attention blocks with whatever indexer keys its stream held before, once its context exceeds the indexer budget | `HOUSHO_IDX_COPY_FIX=0` |
| the block table of the sparse attention is keyed by position only | `set_input_qsa`, `src/llama-memory-hybrid-idx.cpp` | with `kv_unified` two sequences that hold the same position overwrite each other's block members | not fixed in place; repaired by the paged path below |

Additions, all off unless requested:

- `HOUSHO_KV_PAGED=1` (with `kv_unified`): attention through per-sequence page tables
  (position -> cell) over one cell pool. A fork copies the page table and no K/V data.
  `HOUSHO_KV_PAGED_SPARSE=0|1` forces the gather mode; `HOUSHO_QSA_EXACT_BLOCKS=1` makes the
  sparse selection whole blocks plus the tail, with equal scores taken in position order
  (the stock selection picks single positions among equal scores in an unspecified order).
  The native engine implements the exact rule and is compared with the backend in this mode.
- `llama_housho_kv_stats()`: private/shared cell counts.
- `HOUSHO_GDN_FLAT_OUT=1`, `HOUSHO_EXPERT_DUMP=<file>`, `HOUSHO_MMQ_ID_J`: profiling and
  kernel-shape experiments from the performance work.

## Checks (CPU, tiny random-weight model)

```
python3 scripts/make_tiny_qwen4exp.py <backend>/gguf-py tiny.gguf
CUDA_VISIBLE_DEVICES= build/test_paged_kv tiny.gguf --mode streams
HOUSHO_KV_PAGED=1 CUDA_VISIBLE_DEVICES= build/test_paged_kv tiny.gguf --mode paged
CUDA_VISIBLE_DEVICES= build/trace_divergence tiny.gguf --seqs 3 --prefill 41 --steps 40
```

Results of these runs are in `results/correctness/`.
