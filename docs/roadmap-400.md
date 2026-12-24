# Road to 400 generated tokens/s under real agent load (draft of 2026-12-24)

Three kinds of numbers appear here and are never mixed: **pure decode** (synthetic: every sequence generates in every
step, nothing else happens), **synthetic agent load** (engine-level turns with prompts, no tools), and **real agent
load** (Terminal-Bench pilot tasks through Harbor, tools, compaction; tokens/s = generated tokens over the wall time
of the job). "Arithmetic" marks figures computed from measurements; they are not measurements.

## Where real agent load stands (measured, one run each, 2026-12-24)

| run | tok/s wall | tok/s GPU busy | decoding rows / step | step | GPU idle | prefill per generated token | throttled | mean clock |
|---|---|---|---|---|---|---|---|---|
| default engine, 8 agents | 51.3 | 65.2 | 4.97 | 71.5 ms | 21.3 % | 2.83 | 90 % | 1,290 MHz |
| kernel switches, 8 agents | 64.6 | 83.1 | 6.00 | 72.2 ms | 22.3 % | 2.90 | 83 % | 1,272 MHz |
| default engine, 16 agents | 70.7 | 79.3 | 9.33 | 95.1 ms | 10.9 % | 3.27 | 92 % | 1,281 MHz |
| kernel switches, 16 agents | 75.3 | 88.4 | 9.87 | 86.2 ms | 14.8 % | 2.70 | 87 % | 1,291 MHz |
| default engine, 32 agents (27 ran) | 81.3 | 90.9 | 15.63 | 130.4 ms | 10.6 % | 3.54 | 93 % | 1,247 MHz |
| kernel switches, 32 agents (27 ran) | 88.4 | 98.2 | 15.28 | 109.4 ms | 10.0 % | 3.04 | 96 % | 1,256 MHz |

Pure decode for comparison (1,410 MHz, 57–80 °C): 150 / 238 / 321 tok/s at 8 / 16 / 32 sequences with the default
engine, 180 / 250 / 341 with the switches, 190 / 259 / 350 with the step graph in addition.
Pure prompt evaluation, one sequence: 708–811 tok/s (1.2–1.4 ms per token).

Split of the wall time (decode / new prefill / repeated prefill / idle; the split between decode and prefill is a
model estimate, ±5 points): 8 agents default 56 / 12 / 12 / 21 %; 16 agents default 41 / 24 / 24 / 11 %; 32 agents default 22 / 38 / 30 / 10 %, with switches 26 / 35 / 29 / 10 %.

## Why 400 is far (arithmetic)

400 tok/s is a budget of 2.5 ms of GPU time per generated token.

* Decode alone, at 32 rows per step, costs 2.9 ms per token today (94 ms / 32; 2.7 ms with switches and graph).
* Every generated token brings 2.8–3.3 prompt tokens with it; at 1.3 ms each that is about 4 ms. With decode free
  the ceiling would be about 235 tok/s.
* Without any repeated prefill (about half of all prefill): about 1.6 prompt tokens, 2.1 ms, per generated token;
  with decode at 32 rows: about 5 ms per token, 200 tok/s.
* Thermal throttling takes about 9 % of the clock during 83–92 % of the working time (passively cooled A100;
  limits are not touched).

## Stages

| stage | what has to be true | state |
|---|---|---|
| 100 tok/s | more rows decoding per step, or less prefill | 88.4 measured with 32 agents and the kernel switches (27 ran: Docker's address pools hold about 30 trial networks). Only 15 rows decode per step and prefill is 64–68 % of the wall time, of which repeated prefill 29 %; the arithmetic of the first draft (106 tok/s at 32 rows) assumed 32 decoding rows, which 32 agents do not give. Next: `stall_append` (repeated prefill), 32 seats with more logical agents (needs the Docker pool setting above 32) |
| 200 tok/s | 32 rows per step and repeated prefill near zero (stall notice appended, snapshot-branch compaction) | `stall_append` implemented, comparison registered and queued; snapshot branch not started |
| 300 tok/s | in addition prompt evaluation about twice as fast, or half the new prefill per generated token | earlier profile (`docs/native-prefill.md`): prompt evaluation is spread over attention (25–43 %), dense projections (18–25 %), MoE (20–28 %) and the delta-net update (11–15 %); the chunked delta rule gave no speed-up and is not bit-identical. No single kernel offers 2x; a new profile with the kernel switches is queued. Fewer prompt tokens (shorter tool output shown to the model, no repeated evaluation) is the larger lever |
| 400 tok/s | in addition decode at 32 rows well below 2.9 ms per token (or more rows per step than 32) and no thermal loss | GDN update microbenchmark and q8 split measurement queued; not known to be reachable |

Each stage is confirmed only by a real-agent-load measurement. A measure that shows no effect there is dropped.
This draft is rewritten when the 32-agent runs, the seat series and the prefill profile are in.
