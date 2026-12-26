# Redesigned preliminary comparison (arms A-D on six pilot tasks): aggregates

PRELIMINARY: development tasks (six pilot tasks), 6 trials per slot. Single runs are not conclusions; a small sample that shows no difference is NOT evidence that the arms are equally capable; speed is not ability.

Slots 1, trials 6, script time 0.518 h (cool-down included).

Calibration (arm A, seed 1101, measured): solved within 1100 s: 1 of 6, 1400 s: 4 of 6, 1700 s: 4 of 6; W* = 1700 s (in the band; nearest to half, ties to the larger budget), T* = 15000 generated tokens, G* = 280 attributed GPU seconds.

## Equal wall-clock budget (W*), seed 1101

| Arm | Solved / attempted | Missing | medium | hard | Trial wall s (mean) | Generated tokens (all trials) | Generated per solved trial | Prompt rows (all trials) | Device h | Solved / device h | Attributed GPU h | Solved / attributed GPU h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A single agent | 4 / 6 | 0 | 3 / 3 | 1 / 3 | 1,377 | 90,389 | 12,416 | 375,893 | 0.48 | 8.25 | 0.471 | 8.5 |

* A single agent: solved custom-memory-heap-crash, fix-ocaml-gc, mailman, rstan-to-pystan; missing: none; ended {'done': 4, 'timeout': 2}; fallbacks: none

