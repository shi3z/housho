# Redesigned preliminary comparison (arms A-D on six pilot tasks): aggregates

PRELIMINARY: development tasks (six pilot tasks), 6 trials per slot. Single runs are not conclusions; a small sample that shows no difference is NOT evidence that the arms are equally capable; speed is not ability.

Slots 4, trials 24, script time 2.073 h (cool-down included).

Calibration (arm A, seed 1101, measured): solved within 1100 s: 1 of 6, 1400 s: 4 of 6, 1700 s: 4 of 6; W* = 1700 s (in the band; nearest to half, ties to the larger budget), T* = 15000 generated tokens, G* = 280 attributed GPU seconds.

## Equal wall-clock budget (W*), seed 1101

| Arm | Solved / attempted | Missing | medium | hard | Trial wall s (mean) | Generated tokens (all trials) | Generated per solved trial | Prompt rows (all trials) | Device h | Solved / device h | Attributed GPU h | Solved / attributed GPU h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A single agent | 4 / 6 | 0 | 3 / 3 | 1 / 3 | 1,377 | 90,389 | 12,416 | 375,893 | 0.48 | 8.25 | 0.471 | 8.5 |
| B fixed hierarchical (4b) | 0 / 6 | 0 | 0 / 3 | 0 / 3 | 1,594 | 169,194 | n/a | 603,586 | 0.48 | 0.00 | 0.456 | 0.0 |
| C Adaptive Fork | 2 / 6 | 0 | 2 / 3 | 0 / 3 | 1,609 | 84,969 | 18,509 | 292,431 | 0.50 | 4.03 | 0.471 | 4.2 |
| D Adaptive Fork + independent check | 2 / 6 | 0 | 2 / 3 | 0 / 3 | 1,648 | 83,526 | 20,012 | 322,565 | 0.50 | 4.02 | 0.471 | 4.2 |

* A single agent: solved custom-memory-heap-crash, fix-ocaml-gc, mailman, rstan-to-pystan; missing: none; ended {'done': 4, 'timeout': 2}; fallbacks: none
* B fixed hierarchical (4b): solved none; missing: none; ended {'budget': 2, 'timeout': 4}; fallbacks: none; plans written 9 of 12
* C Adaptive Fork: solved custom-memory-heap-crash, mailman; missing: none; ended {'done': 2, 'timeout': 4}; fallbacks: none; failing commands the triggers saw n/a (longest run of identical ones n/a); fork records 6 of 6 (with the session's own result: 6); forks 0 in 0 trials {}; triggers {'same_failure': 0, 'unknown_cause': 0, 'requested_by_agent': 0, 'verify_requested_by_agent': 0}; due but not forked 0 {'no_budget': 0, 'live_state': 0, 'no_isolation': 0, 'no_plan': 0, 'no_room': 0}; branches 0, adopted 0, findings only 0; generated in forks 0; in branches not adopted 0 tokens, 0 GPU s; solved with / without a fork 0 / 2; independent checks {'checks': 0, 'check_pass': 0, 'check_fail': 0, 'check_unknown': 0, 'check_skipped': 0, 'check_generated': 0, 'check_s': 0.0}
* D Adaptive Fork + independent check: solved custom-memory-heap-crash, rstan-to-pystan; missing: none; ended {'done': 2, 'timeout': 4}; fallbacks: none; failing commands the triggers saw n/a (longest run of identical ones n/a); fork records 6 of 6 (with the session's own result: 6); forks 1 in 1 trials {'unknown_cause': 1}; triggers {'same_failure': 0, 'unknown_cause': 1, 'requested_by_agent': 0, 'verify_requested_by_agent': 0}; due but not forked 0 {'no_budget': 0, 'live_state': 0, 'no_isolation': 0, 'no_plan': 0, 'no_room': 0}; branches 3, adopted 0, findings only 1; generated in forks 14,999; in branches not adopted 14,747 tokens, 288 GPU s; solved with / without a fork 1 / 1; independent checks {'checks': 2, 'check_pass': 2, 'check_fail': 0, 'check_unknown': 0, 'check_skipped': 0, 'check_generated': 4358, 'check_s': 558.292124711}

