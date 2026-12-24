# CUDA graph for the Muse step: measured, NOT built (2026-12-25)

Tool `muse_grid`, `HOUSHO_MUSE_STEP_STATS=1|2`, cool GPU (54-70 C, 1,410 MHz), 31 steps per decode cell. Logs:
`../slot_logs/3zzb1_int_graph_probe.sh.log` (default stream), `3zzb2a_...` (explicit stream), `3zzb2b_...` (capture).
All values MEASURED.

| cell | step ms (direct) | host time of the launches ms (% of step) | whole step launched as one graph, launch to done ms | most a graph could gain ms (% of step) |
|---|---:|---:|---:|---:|
| decode 1 row, context 2K | 23.65 | 1.55-1.61 (6.5-6.8) | 22.48 | 1.17 (4.9) |
| decode 1 row, 8K | 26.50 | 1.77-1.91 (6.7-7.2) | 25.29 | 1.21 (4.6) |
| decode 8 rows, 2K | 26.90 | 1.76-1.89 (6.6-7.0) | 25.72 | 1.18 (4.4) |
| decode 8 rows, 8K | 30.79 | 2.06-2.42 (6.7-7.8) | 29.56 | 1.23 (4.0) |
| decode 32 rows, 2K | 54.9 | 3.64-3.69 (6.6-6.7) | 53.74 | 1.2 (2.1) |
| decode 32 rows, 8K | 63.9 | 4.34-4.39 (6.8-6.9) | 62.71 | 1.2 (1.9) |
| decode 128 rows, 2K | 114.3 | 7.60-7.68 (6.6-6.7) | 113.51 | 0.8 (0.7) |
| decode 128 rows, 8K | 138.1 | 9.40-9.55 (6.8-6.9) | 137.40 | 0.7 (0.5) |
| prefill chunk 1,024 rows at 2K-8K | 824-830 | 40.4-40.7 (4.9) | 828-833 | 0 |
| prefill chunk 1,024 rows at 8K-10K | 975 | 39.5-40.5 (4.0-4.1) | 976 | 0 |

A decode step is 1,099 kernel launches and 3 memcpys (prefill chunk: 1,087 and 4); no synchronisation inside the
step, one readback at its end. Capturing a step costs 0.35-0.4 ms, instantiating the graph 0.5 ms, launching it
0.08 ms. The launches overlap the GPU's work, so their host time (6.5-7.8 %) is not what a graph saves: the step
run as one graph is 0.7-1.2 ms shorter than the direct step, and that difference still contains the readback a
graph does not remove. In the real-load replay (`3zzb2`) step time minus the sum of the kernel times is 1.25-1.8
ms per step (3.0-3.5 % of a 2-8-row decode step, 0.2 % of a prefill chunk).

**Decision by the registered rule (build if >= ~5 % at real batch sizes or dominant at 1-8 rows): not built.** The
gain is below 5 % in every cell (at most 4.9 % at one row on a 2K context, before the 0.5 ms a new instantiation
costs whenever the row count, the grid dimensions or the kernel variant change - in agent load nearly every step).

Hazards found on the way, for whoever revisits it: the Muse engine launches on the default stream (capture needs
`HOUSHO_STREAM=1`); the first step allocates the attention score workspace inside the step; by-value arguments that
depend on the step: row count T, number of outputs, grid dimensions from the largest position, the attention kernel
variant chosen from T x positions against the workspace, upload sizes, host pointers of the per-step vectors
(slots, positions, output rows); page tables are read on the device and are not captured. The wave pattern on which
the old model's `HOUSHO_GRAPH` failed was not examined.
