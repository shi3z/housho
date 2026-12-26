# Preliminary five-arm stage: aggregates

PRELIMINARY: development tasks, at most 12 trials per arm and budget definition. No conclusion from single runs. A small sample that shows no difference is NOT evidence that the arms are equally capable. Speed is not ability.

Slots 7, trials 42, script time 3.448 h (cool-down included), device time 3.191 h (both with superseded slots; the plumbing check is not in them).

Superseded slot (in no table): P1_W_s1101_arm2: 0 / 6 solved; one trial (wdm-design) ran as a fallback because the keep-alive shell under tini was taken for running state (addendum 1b); repeated as P1_W_s1101_arm2r.

## Equal wall-clock budget (W): all seeds

| Arm | Seeds | Solved / attempted | Missing | short | medium | long | Trial wall s (mean) | Generated tokens / trial | Prompt rows / trial | Device h | Solved / device h | Solved / script h | Solved / attributed GPU h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 single | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 1,443 | 22,211 | 33,274 | 0.43 | 0.00 | 0.00 | 0.00 |
| 2 independent | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 1,382 | 43,254 | 55,963 | 0.40 | 0.00 | 0.00 | 0.00 |
| 3 flat sharing | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 1,383 | 37,322 | 59,696 | 0.40 | 0.00 | 0.00 | 0.00 |
| 4 hierarchical | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 1,381 | 40,356 | 50,926 | 0.40 | 0.00 | 0.00 | 0.00 |
| 5 hier.+verify+retry | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 1,158 | 34,534 | 47,963 | 0.35 | 0.00 | 0.00 | 0.00 |
| 4b hierarchical, leads low | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 1,382 | 39,551 | 56,068 | 0.40 | 0.00 | 0.00 | 0.00 |
| 5b hier.+verify+critic+retry | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 877 | 27,382 | 46,341 | 0.41 | 0.00 | 0.00 | 0.00 |

### Equal wall-clock budget (W), seed 1101

| Arm | Seeds | Solved / attempted | Missing | short | medium | long | Trial wall s (mean) | Generated tokens / trial | Prompt rows / trial | Device h | Solved / device h | Solved / script h | Solved / attributed GPU h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 single | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 1,443 | 22,211 | 33,274 | 0.43 | 0.00 | 0.00 | 0.00 |
| 2 independent | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 1,382 | 43,254 | 55,963 | 0.40 | 0.00 | 0.00 | 0.00 |
| 3 flat sharing | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 1,383 | 37,322 | 59,696 | 0.40 | 0.00 | 0.00 | 0.00 |
| 4 hierarchical | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 1,381 | 40,356 | 50,926 | 0.40 | 0.00 | 0.00 | 0.00 |
| 5 hier.+verify+retry | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 1,158 | 34,534 | 47,963 | 0.35 | 0.00 | 0.00 | 0.00 |
| 4b hierarchical, leads low | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 1,382 | 39,551 | 56,068 | 0.40 | 0.00 | 0.00 | 0.00 |
| 5b hier.+verify+critic+retry | 1101 | 0 / 6 | 0 | 0 / 2 | 0 / 2 | 0 / 2 | 877 | 27,382 | 46,341 | 0.41 | 0.00 | 0.00 | 0.00 |

* 1 single: solved tasks none; solved and never by arm 1: none; solved by arm 1 and never here: none; missing: none; fallbacks: none; ended: {'by itself': 1, 'stopped (output limit)': 1, 'wall clock': 4}; sandbox operations failed 0
* 2 independent: solved tasks none; solved and never by arm 1: none; solved by arm 1 and never here: none; missing: none; fallbacks: none; ended: {'wall clock': 6}; trials with a candidate 4 of 6; sandbox operations failed 0
* 3 flat sharing: solved tasks none; solved and never by arm 1: none; solved by arm 1 and never here: none; missing: none; fallbacks: none; ended: {'wall clock': 6}; scout: {'report': 3, 'commands': 3}; trials with a candidate 3 of 6; sandbox operations failed 0
* 4 hierarchical: solved tasks none; solved and never by arm 1: none; solved by arm 1 and never here: none; missing: none; fallbacks: none; ended: {'wall clock': 6}; scout: {'report': 3, 'commands': 3}; plans written 0 of 12; trials with a candidate 6 of 6; sandbox operations failed 0
* 5 hier.+verify+retry: solved tasks none; solved and never by arm 1: none; solved by arm 1 and never here: none; missing: none; fallbacks: none; ended: {'wall clock': 6}; scout: {'report': 3, 'commands': 3}; plans written 0 of 12; trials with a candidate 5 of 6; verdicts {'PASS': 0, 'FAIL': 0, 'unknown': 11, 'inconsistent': 0}; solved by verdict of the merged candidate {'None': [0, 1], 'unknown': [0, 5]}; retries 0 (merged 0); sandbox operations failed 0
* 4b hierarchical, leads low: solved tasks none; solved and never by arm 1: none; solved by arm 1 and never here: none; missing: none; fallbacks: none; ended: {'wall clock': 6}; scout: {'report': 4, 'commands': 2}; plans written 4 of 12; trials with a candidate 4 of 6; sandbox operations failed 0
* 5b hier.+verify+critic+retry: solved tasks none; solved and never by arm 1: none; solved by arm 1 and never here: none; missing: none; fallbacks: none; ended: {'wall clock': 6}; scout: {'report': 3, 'commands': 3}; plans written 4 of 12; trials with a candidate 2 of 6; verdicts {'PASS': 0, 'FAIL': 1, 'unknown': 4, 'inconsistent': 0}; solved by verdict of the merged candidate {'None': [0, 4], 'unknown': [0, 2]}; retries 1 (merged 0); critic {'HOLDS': 0, 'DEFECTS': 1, 'unknown': 1, 'overruled_verifier': 1}; sandbox operations failed 0

## Equal token budget (T = [])

Not run.
