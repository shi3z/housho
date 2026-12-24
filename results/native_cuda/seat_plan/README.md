# Seat plan: VRAM arithmetic and trace-driven simulation

**Every simulation figure in this directory is SIMULATED** by `scripts/seat_plan.py` (CPU, Python). Nothing was
measured on the GPU here. Measured values appear only in the `measured` column of `validation.csv`. Write-up:
`docs/seat-count-and-work-conserving.md`.

| file | content | made by |
|---|---|---|
| `vram_plan.csv`, `vram_kv_share.csv`, `plan.txt` | ARITHMETIC: KV pool and positions per seat count, host share and host RAM for 64 / 128 / 256 agents at 12k / 24k / 40k | `seat_plan.py plan` |
| `tool_classes_p32.json` | per trace turn: class, duration and `sleep` argument of each tool call (no command text), and the per-class duration priors from the other load jobs | `seat_plan.py classes` (needs the call CSV of the main worktree) |
| `validation.csv`, `validate.txt` | simulator vs the measured 27-session run (c = 1.5 / 1.7 / 1.9) and vs the synthetic 256-agent / 32-seat point | `seat_plan.py validate` |
| `grid.csv`, `grid.txt`, `rows_hist.csv` | agents 64 / 128 / 256 x seats 16 .. 64, today's policy; `hi` = cost of a decoding row above 32 (`lin` 1.79 ms, `pess` 3.58 ms, both assumptions); `kv_scale` > 1 = KV what-if | `seat_plan.py grid` |
| `policy.csv`, `policy.txt` | tool-wait seat policies (today, today_idle, a, b, c, d x thresholds x predictors); label `trace_no_2s_wait` is a diagnostic | `seat_plan.py policy` |
| `gpu_test_predictions.csv`, `.txt` | predictions for the proposed 20-minute `trace_replay` runs (`--max-sessions 16 --replicate 4 / 8 / 16 --time-limit 1200`) | `seat_plan.py test` |

Units: times in seconds, `*_gib` in GiB, `swaps_per_ktok` = state transfers per 1,000 generated tokens,
`seat_idle_s` / `seat_empty_s` in seat-seconds. Validation error: about 7 % on tok/s, about 20 % (low) on transfer counts.
