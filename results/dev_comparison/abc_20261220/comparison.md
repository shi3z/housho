| Quantity | A conventional (12K) | B long context (28K) | C long context (60K) + host tier |
|---|---|---|---|
| tasks | 8 | 8 | 8 |
| solved | 0 | 0 | 0 |
| ended | 8 budget | 8 budget | 8 budget |
| agent_s_mean | 2700.7 | 2700.4 | 2700.4 |
| generated_tokens | 253738 | 270712 | 282229 |
| generated_tok_s_wall | 90.3 | 97.7 | 102.0 |
| effective_tok_s_wall | 83.2 | 90.4 | 90.5 |
| turns | 258 | 284 | 268 |
| prefill_tokens | 568294 | 427628 | 286430 |
| recomputed_prefill_tokens | 378914 | 254565 | 114621 |
| recomputed_share | 0.667 | 0.595 | 0.4 |
| compactions | 55 | 23 | 8 |
| new_tool_output | 126685 | 152393 | 159500 |
| new_memory_results | 50602 | 6089 | 0 |
| new_initial | 8269 | 10421 | 8269 |
| reused_from_snapshots | 133424 | 62408 | 35412 |
| kv_evictions | 0 | 0 | 0 |
| kv_auto_evictions | 0 | 0 | 0 |
| kv_restores | 0 | 0 | 0 |
| kv_gib_to_host | 0.0 | 0.0 | 0.0 |
| kv_gib_to_gpu | 0.0 | 0.0 | 0.0 |
| host_pinned_gib | 0.0 | 0.0 | 0.0 |
| positions_restored_from_host | 0 | 0 | 0 |
| rebuild_s | 601 | 409 | 181 |
| mem_waits | 0 | 0 | 0 |
| vram_mib_max | 77546.0 | 77546.0 | 77578.0 |
| gpu_busy_hours | 0.615 | 0.636 | 0.671 |
| energy_wh | 141.4 | 138.6 | 138.9 |
| temp_c_busy | 83.32 | 83.57 | 83.55 |
| clock_mhz_busy | 1272.37 | 1266.94 | 1266.43 |
| mean_active_batch | 7.41 | 7.62 | 7.7 |
| ms_per_step | 82.8 | 78.5 | 75.3 |
