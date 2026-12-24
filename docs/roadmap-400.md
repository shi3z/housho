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

## One model for all stages (arithmetic on measured values, rebuilt 2026-12-24)

Baseline: **81.3 tok/s wall, default engine, 32 agents (27 ran), measured.** While the GPU is busy it produced
90.9 tok/s, i.e. 11.0 ms of GPU time per generated token.

Step time fits `a + b·D + c·P` (D decoding rows, P prompt rows): pure decode gives a = 37.3 ms per step and
b = 1.79 ms per decoding row (three measured points, ±1 ms). GPU time per generated token is therefore

    a / D̄  +  b  +  c · r        (D̄: decoding rows per step, r: prompt tokens evaluated per generated token)

At the baseline D̄ = 15.6 and r = 3.54, so a/D̄ = 2.39 ms, b = 1.79 ms, and the rest, c·r = 6.8 ms, is prompt
evaluation (c ≈ 1.9 ms per prompt row at the run's clock of 1,247 MHz; from the logs c is only known within 0.8–2.0).
Wall-clock tok/s = busy tok/s × (1 − idle share); idle was 10.6 %, nearly all of it the verifier phase after the
last step. Each lever below changes one term of this sum, so effects are not counted twice. Every row is arithmetic
until a real-agent-load measurement replaces it.

| step | term changed | ms per generated token | tok/s busy | tok/s wall (10 % idle) | evidence so far |
|---|---|---|---|---|---|
| baseline | – | 11.0 | 90.9 | 81.3 | measured |
| no repeated prefill | r 3.54 → 1.8 | 7.6 | 131 | 117 | `stall_append` implemented; comparison queued. Log replay: rebuild share 6–11 % at 48k |
| 32 rows decoding per step | a/D̄ 2.39 → 1.17 | 6.4 | 156 | 140 | needs more logical agents than seats; synthetic check queued (trace replay on 32 seats), real check needs the Docker pool setting |
| kernel switches | a, b, c × 0.84 | 5.4 | 186 | 166 | measured in the pair at 32 agents: step time −16 %, wall +8.7 % |
| no thermal loss | all × 0.885 (1,247 → 1,410 MHz) | 4.8 | 210 | 188 | not available on this passively cooled card under sustained load; limits are not touched. Kept as a separate line so it is not mistaken for an engine gain |
| half the new prefill | r 1.8 → 0.9 | 3.5 | 286 | 257 | tool-output virtualization replay: at most 19 % of prompt tokens at a 1,024-token threshold, so half is NOT in sight with that alone |
| prompt rows at half the cost | c × 0.5 | 2.85 | 351 | 316 | attention score kernel candidate (4.6x slower than the weighted sum for the same bytes); microbenchmark queued |
| decoding row 25 % cheaper | b × 0.75 | 2.5 | 400 | 360 | GDN update and q8 dense at large batch; microbenchmarks queued |

Stages:

* **100 tok/s** – one lever away: repeated prefill removed (117, arithmetic) or the kernel switches plus a fuller
  step. Measured today: 88.4 with the switches at 32 agents.
* **200 tok/s** – needs repeated prefill removed, 32 rows per step, and the switches, and still the thermal loss
  back (188) or part of the next lever. Without thermal headroom the three levers give 166.
* **300 tok/s** – needs in addition both halving the new prefill and halving the cost of a prompt row; neither has a
  measured path yet.
* **400 tok/s wall** – not reached by this table even with every lever (360 with 10 % idle; 400 only while the GPU
  is busy). It would need in addition more than 32 rows per step, an idle share near zero, or a further cut of `a`.

Assumptions that can break this: the three terms are taken as independent and linear (the step log of the new
binary will show whether c depends on how prompt rows are spread over sequences); the kernel factor 0.84 is taken
from one pair of runs with different prefill volume; r and D̄ interact through agent behaviour.

Each stage is confirmed only by a real-agent-load measurement. A measure that shows no effect there is dropped.
This draft is rewritten when the 32-agent runs, the seat series and the prefill profile are in.
