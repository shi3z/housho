#!/usr/bin/env python3
"""Figures of one trace_replay run (tests/trace_replay.cpp --out result.json) as one block of text.
usage: replay_report.py <result.json>"""
import json, sys
r = json.load(open(sys.argv[1])); st = r["stats"]; g = r["gpu"]
wall = r["wall_s"]; busy = st["busy_s"]
print(f"{r['label']}: {r['sessions']} sessions (replicate {r['replicate']}), turns {r['turns']} of {r['turns_in_trace']} in the trace (time limit {r['time_limit_s']:.0f} s), errors {r['errors']}, compactions {r['compactions']}")
print(f"  wall {wall:.0f} s; generated {r['generated_tokens']} = {r['generated_tok_s']:.1f} tok/s wall ({r['generated_tokens'] / busy:.1f} while busy); prompt rows evaluated {r['prompt_evaluated_tokens']} = {r['prompt_tok_s']:.1f} tok/s wall;"
      f" prompt rows per generated token {r['prompt_evaluated_tokens'] / max(1, r['generated_tokens']):.2f}; GPU busy share {r['gpu_busy_share']:.3f}")
print(f"  steps {st['steps']}, {r['ms_per_step']:.1f} ms per step; decoding rows per step, time-weighted {r['mean_decode_rows']:.2f}")
tot = sum(st["decode_rows_hist_s"]) or 1
print("  decoding rows histogram (rows: steps, share of step time): " + "; ".join(f"{b}: {n}, {s / tot * 100:.1f} %" for b, n, s in zip(st["decode_rows_hist_buckets"], st["decode_rows_hist_steps"], st["decode_rows_hist_s"])))
print(f"  step kinds (share of busy time): pure decode {st['pure_decode_step_s'] / busy * 100:.1f} % ({st['pure_decode_steps']} steps), mixed {st['mixed_step_s'] / busy * 100:.1f} % ({st['mixed_steps']}), prefill only {st['prefill_only_step_s'] / busy * 100:.1f} % ({st['prefill_only_steps']})")
print(f"  row shares of busy time: decode rows {st['decode_row_share_s'] + st['pure_decode_step_s']:.0f} s, new prompt rows {st['prefill_new_row_share_s']:.0f} s, rebuild prompt rows {st['prefill_again_row_share_s']:.0f} s")
print(f"  wall split: busy {busy:.0f} s, plan {st['step_plan_s']:.1f} s, post-step {st['post_step_s']:.1f} s, idle no job {st['idle_no_job_s']:.0f} s, idle blocked {st['idle_blocked_s']:.1f} s (kv {st['idle_blocked_kv_s']:.1f}); mem_waits {st['mem_waits']}")
for k, u in (("ttft_s", "s"), ("tpot_ms", "ms"), ("itl_ms", "ms")):
    d = r[k]; print(f"  {k}: p50 {d['p50']:.2f} p95 {d['p95']:.2f} p99 {d['p99']:.2f} max {d['max']:.1f} {u} (n {d['n']})")
print(f"  GPU: {g['model_loaded']['temp_c']} -> {g['after']['temp_c']} C (max {g['max_temp_c']}), clock {g['model_loaded']['sm_clock_mhz']} -> {g['after']['sm_clock_mhz']} MHz (min {g['min_sm_clock_mhz']}), throttled fraction {g['throttled_fraction']:.3f}, process memory {g['after']['process_used_mib']:.0f} MiB")
print("  engine memory: " + json.dumps(r.get("engine_memory"))[:500])
