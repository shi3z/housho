# GPU slots for the Muse scheduler study (`muse-sched`)

Not queued by the author of this branch: the integration agent runs them. Background, the simulated expectations
and the switches are in `docs/muse-scheduler.md`.

Every script is one trace replay (`tests/trace_replay.cpp` built from this branch) of `load_default_p32` (27
sessions of the OLD model's real agents: prompt rows, generated tokens, tool waits and compactions as logged;
Muse's own turn shapes are not measured) on the Muse engine, ring K/V on, 56 GiB pool, `n_batch` 1,024, prefill
chunk 1,024, greedy, exact logged generation lengths. Each script waits until the GPU is at 68 C or below, prints
temperature / clock / memory before and after and once a minute, starts no turn after 840 s and is stopped at
1,080 s: at most 18 minutes after the cool-down. Results go to `results/muse-sched/gpu/<id>.{json,txt,err,steps.txt,fit.json}`.

    BIN=<trace_replay of this branch> scripts/gpu_slot/sched/s54a_default.sh        # or: run_replay.sh s54a_default
    scripts/gpu_slot/sched/compare.py results/muse-sched/gpu/s54a_default.json results/muse-sched/gpu/s54b_srpt.json ...

The runs of one agent count do THE SAME WORK (the first N turns of every session), so tok/s, completion time and
the final hash are comparable, as long as the work ends before 840 s (SIMULATED: 640 / 550 / 710 s for
54 / 108 / 256 agents at the throttled clock). `compare.py` prints the table and checks that every turn that two
runs both finished generated the same tokens (the per-turn hashes): scheduling may only change timing.

| script | agents | work | policy | question |
|---|---:|---|---|---|
| `s54a_default` | 54 | 5 turns | none (continuous batching, equal prompt shares) | baseline of the day (thermal state differs from run 39b) |
| `s54b_srpt` | 54 | 5 turns | `--prefill-policy 1` (shortest prompt first, whole room, 60 s age rule) | SIMULATED: 133 vs 122 tok/s (+9 %), TTFT p95 38 vs 114 s, TPOT p95 0.94 vs 0.59 s |
| `s54c_budget250_srpt` | 54 | 5 turns | `HOUSHO_STEP_BUDGET_MS=250` + `--prefill-policy 1` | bounded TPOT: is a pass really <= 250 ms (cost model, self-scaling), what does it cost in tok/s |
| `s54d_batch32` | 54 | 5 turns | `HOUSHO_DECODE_BATCH=32` | physical batch below the number of decoding agents: fair rotation, TPOT x ~1.5 expected |
| `s54e_aging400` | 54 | 5 turns | `HOUSHO_STEP_BUDGET_MS=400 HOUSHO_SCHED_AGING=1` | one order by waiting time |
| `s54f_srpt_t840` | 54 | 840 s of the whole sessions | `--prefill-policy 1` | same shape as the measured run 39b (158.1 tok/s, TTFT p95 45.5 s) |
| `s108a_default` | 108 | 3 turns | none | decode batch 65-128 in a real mix (not measured so far) |
| `s108b_srpt` | 108 | 3 turns | `--prefill-policy 1` | |
| `s108c_budget250_srpt` | 108 | 3 turns | budget 250 ms + `--prefill-policy 1` | |
| `s108d_batch64_srpt` | 108 | 3 turns | `HOUSHO_DECODE_BATCH=64` + `--prefill-policy 1` | |
| `s256a_default` | 256 | 2 turns | none | 256 logical agents resident (262 sequence ids: more than any Muse run so far) |
| `s256b_srpt` | 256 | 2 turns | `--prefill-policy 1` | |
| `s256c_budget250_srpt` | 256 | 2 turns | budget 250 ms + `--prefill-policy 1` | |
| `s256d_batch128_srpt` | 256 | 2 turns | `HOUSHO_DECODE_BATCH=128` + `--prefill-policy 1` | avoids decode passes above 128 rows (unmeasured kernel sizes) |

Order if slots are short: `s54a`, `s54b`, `s54c`, `s108a`, `s108b`, `s256a`, `s256b`, then the rest. Run the `a`
script of a group on the same day as the others of the group (the replays so far ran throttled at 555..1,200 MHz;
the clock decides tok/s more than any policy here does).

What to read in a result: `generated_tok_s`, `mean_decode_rows`, TTFT / TPOT percentiles, `completion_s`,
`stats.rows_sat_out`, `stats.rows_forced`, `stats.service_gap_max_s` (the longest time a runnable context went
without a pass; the bound is `HOUSHO_SCHED_MAX_WAIT_S`, 10 s by default, plus one pass), `stats.step_cost_scale`
(measured / predicted step time: ~1.0 cool, ~1.5 throttled if the cost model holds), `mem_defers` (prompts held back
because the pool could not hold them), throttled fraction and minimum clock.

Not covered here, because it needs the host tier together with the ring under the scheduler, which no run has
exercised yet: 512 / 1,024 logical agents (`HOUSHO_KV_HOST_GIB=100`, `--rotate-quantum-tokens 256
--rotate-max-wait 30`, `--seqs` >= agents + 6). Do `tests/native_kv_tier_check`-style checks on Muse first.
