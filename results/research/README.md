# Parallel Web Research: results

Protocol: `benchmarks/research/PROTOCOL.md`. Discussion: `docs/parallel-research.md` section 6.

- `summary.csv`: every measured cell of the REPRODUCIBLE kind (fixed corpus), one row per run, columns of
  `benchmarks/research/score.py`. One A100 80 GB, 2026-12-25, slots 701-709. Per-cell JSON files, agent reports
  and server access logs are not tracked.
- `live_rfc_report.md`, `live_rfc_run.json`: the LIVE WEB run (one run, not reproducible, not scored mechanically).
- RTX 3090: not run, hardware absent.

Figures: `docs/figures/research/`, made by `benchmarks/research/plot.py results/research/summary.csv docs/figures/research`.

Added 2026-12-26 (docs/parallel-research.md sections 8-10; all REPRODUCIBLE kind, fixed corpus on loopback, one A100):

- `hier_summary.csv`: hierarchical prefix sharing (PROTOCOL.md addendum 1), one row per run: arms `share_dedup`,
  `flat_area`, `hier` at N=8/16/32/64 (3 repetitions each, driver `research_bench.v4`), the greedy identity cells
  and the single-run cells. Made by `benchmarks/research/summarize_hier.py`; figures by `plot_hier.py`.
- `dyn_summary.csv`: dynamic knowledge branching (addendum 2): `dyn_private` and `dyn` at N=16 / 4 groups (3
  repetitions, driver v5) and the single end-of-group cell. Made by `summarize_dyn.py`.
- `auto_summary.csv`: automatic hierarchical sharing (addendum 3): `flat_area`, `hier`, `auto_area` at N=16 / 4
  areas (3 repetitions, driver v6, which carries the scheduler files of `muse-int` 46f2b67), the single runs
  `auto_area_plain` and `auto_area` N=64, and the greedy identity cells. Made by `summarize_auto.py`.
- `slot_logs/72*`, `slot_logs/73*`: the logs of the GPU slots as the queue wrote them (temperature, clock, power
  and throttle reasons per process; LIFECHECK / DYNCHECK / IDENTITY lines).
- Columns added to `score.py` are empty for cells measured with an earlier driver (K/V pools and time to first
  token exist from v5 / v6 on). The K/V pool columns are bytes in use inside pools allocated at start; they are not
  device memory (`gpu_mem_peak_gib` is, for the whole GPU).
- Figures of the bar comparisons: `benchmarks/research/plot_arms.py`.
