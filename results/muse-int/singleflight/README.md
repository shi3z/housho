# Single-flight prefix grid (`HOUSHO_PREFIX_WAIT=1`), GPU, 2026-12-25

`grid.csv` is made by `scripts/singleflight_grid_table.py` from the slot logs `../slot_logs/3zzb3_int_singleflight_grid_a.sh.log`
(harness system prompt 3,160 tokens; 2K), `3zzb4_..._grid_b` (8K, 16K), `3zzb5_..._grid_c` (32K). Test:
`tests/prefix_wait_test.cpp --only-sweep`, n contexts submitted at once, each = common prefix + its own suffix of
64-68 tokens, 16 tokens generated, GREEDY (a numerical identity check, not agent sampling). Sustained load on a hot
GPU (83 C at the end of every block): times are hot-GPU times. All values MEASURED unless the column says otherwise.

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
