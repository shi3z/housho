# BTF checkpoint evaluation: free text against option logits (plan only)

Status: **planned, not implemented, not measured, not part of the registered experiments.**
The registered BTF comparison (`scripts/btf_experiment.sh`: AIRN, BTFR30, BTFS30) is not changed by
this plan and must finish with the binary it was verified with.

## Why

The semantic evaluator generates up to 240 tokens of free text per branch and checkpoint
(`STATUS / MORE / EVIDENCE / REMAINING / FACTS / REFUTED`) and parses it. In the third
verification all five evaluations were cut off before the decisive `MORE` line and fell back
to the fixed rule; the prompt was reordered, but free text stays the expensive and fragile
part: its tokens come out of the fork's generated budget, and an unreadable answer costs the
budget and decides nothing.

A lighter candidate: ask the same question and read the next-token logits of the answer
options instead of generating the answer. The scheduler already returns the logits of a
generated position (`GenParams::capture_topk`), so no engine change is needed.

## What is measured for the current evaluator first

Recorded per evaluation since main `a1aef9e` (measurement only, no decision uses it) and
printed by `tests/btf_test.py`, later summarised over the registered BTFS30 runs:

| quantity | field |
|---|---|
| parse success rate, fallback rate | `method` (`semantic` / `rule (...)`) over evaluations with `eval_generated > 0` |
| generated tokens per evaluation | `eval_generated` |
| prompt tokens per evaluation | `eval_prefill` |
| time: submit to first token (queue + prompt), generation | `eval_queue_s`, `eval_first_token_s`, `eval_decode_s` |
| decisions changed by the evaluation | `kept` against `rule_kept` per branch; `btf_eval_changed` of `btf_eval_checkpoints` per session |
| budget share | `btf_eval_generated / btf_generated` |

Whether the evaluations pay for themselves is read from the registered paired comparison
BTFS30 against BTFR30 (same tasks, same seeds, same total generated budget, two runs): solved
tasks and solved tasks per GPU-hour. Two runs do not support a ranking on their own; the
result is reported as measured, with the per-task pairs.

## Minimal experiment

One additional evaluation method, run **in shadow**: at every checkpoint of a BTFS30 session the
free-text evaluation decides as today, and the logit evaluation is computed on the same forked
state and only recorded.

Logit evaluation of one branch (a copy of the branch context that shares its pages and
recurrent state, exactly like the free-text evaluation):

1. `MORE`: the prompt ends with the assistant turn opened and the text `MORE: ` already
   written. One position is evaluated; the logits of the tokens `0`, `1`, `2`, `3` are read.
   Score = expected value under the softmax over these four tokens; also recorded: the argmax
   and the probability mass the four options have in the full distribution (a low mass means
   the model did not want to answer in this form).
2. `STATUS`: a second copy, prompt ending with `STATUS: `; logits of the first tokens of
   `confirmed`, `refuted`, `partly`, `untested` (checked beforehand that the four first tokens
   are distinct in the tokenizer; if they are not, the options are relabelled A to D).
3. Control for position and label bias: the same two questions with the option order
   reversed in the prompt. A method whose answer follows the order is not usable.

Cost per evaluation: the prompt (about the same as today, 250 to 300 tokens after the shared
prefix) and one decode position per question, instead of up to 240 generated tokens.

Task set: development tasks only (the pilot set already used for the registered runs), four
tasks, one run. No official verifier, no hidden test and no final-evaluation task is involved;
nothing is written to the persistent experience store.

## Recorded

- per evaluation: both answers (`MORE` 0..3 and `STATUS`), option probabilities, option mass,
  prompt tokens, positions evaluated, time
- agreement: confusion matrix of `MORE` (free text against logit argmax), rank agreement of the
  branches at a checkpoint, share of checkpoints where the kept set would be identical
- stability: same state evaluated twice (must be identical at temperature 0), and with the
  option order reversed
- relation to what happened afterwards, from the session's own records only: whether the
  branch's own check passed later, whether its work was adopted
- cost: generated tokens, prompt tokens and seconds per evaluation, both methods

## Decision rule (fixed before the run)

The logit method becomes a candidate for a registered comparison only if all hold:

- its answer does not flip with the option order in more than 10 % of evaluations
- option mass at least 0.5 in at least 90 % of evaluations
- kept set identical to the free-text evaluator's in at least 80 % of checkpoints, or, where
  they differ, the logit method's kept branches pass their own checks at least as often
- generated tokens per evaluation at most one tenth of the free-text method's

Otherwise it is recorded as not adopted, with the measured reason. A candidate is then
compared like BTFS30 (paired, same budget, at least two runs) as a separately registered
experiment; shadow results are not reported as an improvement in problem solving.

## Budget accounting

Shadow evaluations are development measurements: their prompt and decode positions are counted
in their own ledger account and reported, but a session with shadow evaluations is not mixed
with the registered BTFS30 results (different binary, different GPU time).
