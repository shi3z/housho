# Parallel Web Research: results

Protocol: `benchmarks/research/PROTOCOL.md`. Discussion: `docs/parallel-research.md` section 6.

- `summary.csv`: every measured cell of the REPRODUCIBLE kind (fixed corpus), one row per run, columns of
  `benchmarks/research/score.py`. One A100 80 GB, 2026-12-25, slots 701-709. Per-cell JSON files, agent reports
  and server access logs are not tracked.
- `live_rfc_report.md`, `live_rfc_run.json`: the LIVE WEB run (one run, not reproducible, not scored mechanically).
- RTX 3090: not run, hardware absent.

Figures: `docs/figures/research/`, made by `benchmarks/research/plot.py results/research/summary.csv docs/figures/research`.
