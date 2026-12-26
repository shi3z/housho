# Redesigned preliminary comparison (arms A-D on six pilot tasks): aggregates

PRELIMINARY: development tasks (six pilot tasks), 6 trials per slot. Single runs are not conclusions; a small sample that shows no difference is NOT evidence that the arms are equally capable; speed is not ability.

Slots 9, trials 54, script time 4.859 h (cool-down included).

Calibration (arm A, seed 1101, measured): solved within 1100 s: 1 of 6, 1400 s: 4 of 6, 1700 s: 4 of 6; W* = 1700 s (in the band; nearest to half, ties to the larger budget), T* = 15000 generated tokens, G* = 280 attributed GPU seconds.

## Equal wall-clock budget (W*), seed 1101

| Arm | Solved / attempted | Missing | medium | hard | Trial wall s (mean) | Generated tokens (all trials) | Generated per solved trial | Prompt rows (all trials) | Device h | Solved / device h | Attributed GPU h | Solved / attributed GPU h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A single agent | 4 / 6 | 0 | 3 / 3 | 1 / 3 | 1,377 | 90,389 | 12,416 | 375,893 | 0.48 | 8.25 | 0.471 | 8.5 |
| B fixed hierarchical (4b) | 0 / 6 | 0 | 0 / 3 | 0 / 3 | 1,594 | 169,194 | n/a | 603,586 | 0.48 | 0.00 | 0.456 | 0.0 |
| C Adaptive Fork | 2 / 6 | 0 | 2 / 3 | 0 / 3 | 1,609 | 84,969 | 18,509 | 292,431 | 0.50 | 4.03 | 0.471 | 4.2 |
| D Adaptive Fork + independent check | 2 / 6 | 0 | 2 / 3 | 0 / 3 | 1,648 | 83,526 | 20,012 | 322,565 | 0.50 | 4.02 | 0.471 | 4.2 |
| C2 Adaptive Fork, revised (addendum 3c) | 2 / 6 | 0 | 2 / 3 | 0 / 3 | 1,498 | 95,524 | 17,232 | 350,052 | 0.50 | 4.02 | 0.471 | 4.2 |

* A single agent: solved custom-memory-heap-crash, fix-ocaml-gc, mailman, rstan-to-pystan; missing: none; ended {'done': 4, 'timeout': 2}; fallbacks: none
* B fixed hierarchical (4b): solved none; missing: none; ended {'budget': 2, 'timeout': 4}; fallbacks: none; plans written 9 of 12
* C Adaptive Fork: solved custom-memory-heap-crash, mailman; missing: none; ended {'done': 2, 'timeout': 4}; fallbacks: none; failing commands the triggers saw n/a (longest run of identical ones n/a); fork records 6 of 6; counters of the session's own result (triggers, failing commands, adoption, checks) exist for 2 of 6 trials, MISSING for sessions stopped from outside; forks 0 in 0 trials {}; triggers {'same_failure': 0, 'unknown_cause': 0, 'requested_by_agent': 0, 'verify_requested_by_agent': 0}; due but not forked 0 {'no_budget': 0, 'live_state': 0, 'no_isolation': 0, 'no_plan': 0, 'no_room': 0}; branches 0, adopted 0, findings only 0; generated in forks 0; in branches not adopted 0 tokens, 0 GPU s; forks seen only in the ledger (session stopped; outcome not recorded) 0: 0 tokens, 0 GPU s; solved with / without a fork 0 / 2; independent checks {'checks': 0, 'check_pass': 0, 'check_fail': 0, 'check_unknown': 0, 'check_skipped': 0, 'check_generated': 0, 'check_s': 0.0}
* D Adaptive Fork + independent check: solved custom-memory-heap-crash, rstan-to-pystan; missing: none; ended {'done': 2, 'timeout': 4}; fallbacks: none; failing commands the triggers saw n/a (longest run of identical ones n/a); fork records 6 of 6; counters of the session's own result (triggers, failing commands, adoption, checks) exist for 2 of 6 trials, MISSING for sessions stopped from outside; forks 1 in 1 trials {'unknown_cause': 1}; triggers {'same_failure': 0, 'unknown_cause': 1, 'requested_by_agent': 0, 'verify_requested_by_agent': 0}; due but not forked 0 {'no_budget': 0, 'live_state': 0, 'no_isolation': 0, 'no_plan': 0, 'no_room': 0}; branches 3, adopted 0, findings only 1; generated in forks 14,999; in branches not adopted 14,747 tokens, 288 GPU s; forks seen only in the ledger (session stopped; outcome not recorded) 0: 0 tokens, 0 GPU s; solved with / without a fork 1 / 1; independent checks {'checks': 2, 'check_pass': 2, 'check_fail': 0, 'check_unknown': 0, 'check_skipped': 0, 'check_generated': 4358, 'check_s': 558.292124711}
* C2 Adaptive Fork, revised (addendum 3c): solved custom-memory-heap-crash, rstan-to-pystan; missing: none; ended {'done': 2, 'timeout': 4}; fallbacks: none; failing commands the triggers saw 3 (longest run of identical ones 1); fork records 6 of 6; counters of the session's own result (triggers, failing commands, adoption, checks) exist for 2 of 6 trials, MISSING for sessions stopped from outside; forks 2 in 2 trials {'unknown_cause': 1}; triggers {'same_failure': 0, 'unknown_cause': 1, 'requested_by_agent': 0, 'verify_requested_by_agent': 0}; due but not forked 0 {'no_budget': 0, 'live_state': 0, 'no_isolation': 0, 'no_plan': 0, 'no_room': 0}; branches 6, adopted 1, findings only 0; generated in forks 14,669; in branches not adopted 5,137 tokens, 80 GPU s; forks seen only in the ledger (session stopped; outcome not recorded) 1: 7,130 tokens, 110 GPU s; solved with / without a fork 1 / 1; independent checks {'checks': 0, 'check_pass': 0, 'check_fail': 0, 'check_unknown': 0, 'check_skipped': 0, 'check_generated': 0, 'check_s': 0.0}

## Equal wall-clock budget (W*), seed 2202

| Arm | Solved / attempted | Missing | medium | hard | Trial wall s (mean) | Generated tokens (all trials) | Generated per solved trial | Prompt rows (all trials) | Device h | Solved / device h | Attributed GPU h | Solved / attributed GPU h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A single agent | 4 / 6 | 0 | 3 / 3 | 1 / 3 | 1,470 | 98,521 | 14,412 | 396,778 | 0.57 | 7.06 | 0.471 | 8.5 |
| C2 Adaptive Fork, revised (addendum 3c) | 4 / 6 | 0 | 3 / 3 | 1 / 3 | 1,398 | 86,965 | 12,619 | 343,196 | 0.59 | 6.75 | 0.471 | 8.5 |

* A single agent: solved custom-memory-heap-crash, fix-ocaml-gc, mailman, rstan-to-pystan; missing: none; ended {'done': 2, 'timeout': 4}; fallbacks: none
* C2 Adaptive Fork, revised (addendum 3c): solved custom-memory-heap-crash, fix-ocaml-gc, mailman, rstan-to-pystan; missing: none; ended {'done': 2, 'timeout': 4}; fallbacks: none; failing commands the triggers saw 2 (longest run of identical ones 1); fork records 6 of 6; counters of the session's own result (triggers, failing commands, adoption, checks) exist for 2 of 6 trials, MISSING for sessions stopped from outside; forks 0 in 0 trials {}; triggers {'same_failure': 0, 'unknown_cause': 0, 'requested_by_agent': 0, 'verify_requested_by_agent': 0}; due but not forked 0 {'no_budget': 0, 'live_state': 0, 'no_isolation': 0, 'no_plan': 0, 'no_room': 0}; branches 0, adopted 0, findings only 0; generated in forks 0; in branches not adopted 0 tokens, 0 GPU s; forks seen only in the ledger (session stopped; outcome not recorded) 0: 0 tokens, 0 GPU s; solved with / without a fork 0 / 4; independent checks {'checks': 0, 'check_pass': 0, 'check_fail': 0, 'check_unknown': 0, 'check_skipped': 0, 'check_generated': 0, 'check_s': 0.0}

## Equal generated-token budget (T*), seed 1101

| Arm | Solved / attempted | Missing | medium | hard | Trial wall s (mean) | Generated tokens (all trials) | Generated per solved trial | Prompt rows (all trials) | Device h | Solved / device h | Attributed GPU h | Solved / attributed GPU h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A single agent, ARITHMETIC (measured arm A run cut at the budget) at 15,000 | 3 / 6 | 0 | | | | | | | | | | |
| C2 Adaptive Fork, revised (addendum 3c) | 3 / 6 | 0 | 2 / 3 | 1 / 3 | 1,206 | 82,094 | 13,440 | 297,177 | 0.58 | 5.13 | 0.461 | 6.5 |

* C2 Adaptive Fork, revised (addendum 3c): solved custom-memory-heap-crash, fix-ocaml-gc, rstan-to-pystan; missing: none; ended {'budget': 2, 'done': 2, 'timeout': 2}; fallbacks: none; failing commands the triggers saw 6 (longest run of identical ones 1); fork records 6 of 6; counters of the session's own result (triggers, failing commands, adoption, checks) exist for 4 of 6 trials, MISSING for sessions stopped from outside; forks 3 in 3 trials {'unknown_cause': 2}; triggers {'same_failure': 0, 'unknown_cause': 2, 'requested_by_agent': 0, 'verify_requested_by_agent': 0}; due but not forked 0 {'no_budget': 0, 'live_state': 0, 'no_isolation': 0, 'no_plan': 0, 'no_room': 0}; branches 9, adopted 1, findings only 1; generated in forks 16,318; in branches not adopted 7,237 tokens, 120 GPU s; forks seen only in the ledger (session stopped; outcome not recorded) 1: 7,498 tokens, 156 GPU s; solved with / without a fork 2 / 1; independent checks {'checks': 0, 'check_pass': 0, 'check_fail': 0, 'check_unknown': 0, 'check_skipped': 0, 'check_generated': 0, 'check_s': 0.0}

## Equal attributed-GPU-seconds budget (G*), seed 1101

| Arm | Solved / attempted | Missing | medium | hard | Trial wall s (mean) | Generated tokens (all trials) | Generated per solved trial | Prompt rows (all trials) | Device h | Solved / device h | Attributed GPU h | Solved / attributed GPU h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A single agent, ARITHMETIC (measured arm A run cut at the budget) at 280 | 3 / 6 | 0 | | | | | | | | | | |
| C2 Adaptive Fork, revised (addendum 3c) | 2 / 6 | 0 | 1 / 3 | 1 / 3 | 1,272 | 76,938 | 10,086 | 335,941 | 0.48 | 4.20 | 0.441 | 4.5 |

* C2 Adaptive Fork, revised (addendum 3c): solved fix-ocaml-gc, rstan-to-pystan; missing: none; ended {'done': 1, 'gpu_budget': 5}; fallbacks: none; failing commands the triggers saw 1 (longest run of identical ones 1); fork records 6 of 6; counters of the session's own result (triggers, failing commands, adoption, checks) exist for 1 of 6 trials, MISSING for sessions stopped from outside; forks 1 in 1 trials {}; triggers {'same_failure': 0, 'unknown_cause': 0, 'requested_by_agent': 0, 'verify_requested_by_agent': 0}; due but not forked 0 {'no_budget': 0, 'live_state': 0, 'no_isolation': 0, 'no_plan': 0, 'no_room': 0}; branches 3, adopted 0, findings only 0; generated in forks 9,426; in branches not adopted 0 tokens, 0 GPU s; forks seen only in the ledger (session stopped; outcome not recorded) 1: 9,426 tokens, 106 GPU s; solved with / without a fork 0 / 2; independent checks {'checks': 0, 'check_pass': 0, 'check_fail': 0, 'check_unknown': 0, 'check_skipped': 0, 'check_generated': 0, 'check_s': 0.0}

