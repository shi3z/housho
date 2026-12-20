# Prefill amplification: why two prompt tokens were evaluated per generated token

Measured in Terminal-Bench smoke run 1 (server counters): 415,557 prompt tokens evaluated for 210,782 generated
tokens, 1.97 per generated token. Per session (the four that ended by themselves):

| Task | Generated | Prompt evaluated | Compactions | Evaluated per compaction | Turns |
|---|---|---|---|---|---|
| bun-sourcemap-leak | 28,856 | 19,622 | 3 | 6,541 | 13 |
| ks-solver-cpp | 24,674 | 17,883 | 3 | 5,961 | 10 |
| takens-embedding-lean | 20,706 | 31,868 | 4 | 7,967 | 9 |
| wdm-design | 56,947 | 74,315 | 9 | 8,257 | 48 |

(Prompt evaluated = prompt tokens minus those served from the system-prefix snapshot. "Evaluated per
compaction" divides all of it by the compactions and so includes tool results; it is an upper bound on the
rebuild size.)

## Cause

1. **Deliberation fills the context.** A turn's thinking (up to 3,000–4,000 tokens) stays in the context after
   the turn. With a budget of 12,000 tokens the context is full after three or four turns.
2. **Every compaction rebuilds the context to the brim.** The rebuilt context is filled with file pages up to the
   budget, so the next compaction is again three or four turns away, and each one evaluates 6,000–8,000 tokens.
3. **Only the system prefix is reused.** Everything after it is text that changes at every compaction.

## What may and may not be reused

A recurrent (delta-net) state is a function of *every* token before it. Deleting or rewriting tokens in the
middle of a context cannot be done by editing the state or by keeping attention pages of later tokens: the
state for the new sequence has to be computed. What is valid:

* a state checkpoint taken after tokens `t_1..t_n` is the exact state for any continuation that starts with
  exactly `t_1..t_n`;
* evaluating new tokens from such a checkpoint gives the exact state of the new sequence.

So the logical context may change freely, but physical state is reused only as an exact prefix.

## Measures (implemented behind options, compiled, **not yet run on the model**)

| Option | Idea | Validity |
|---|---|---|
| `strip_thinking` | Evaluate the turn's input, fork a checkpoint, generate the turn; then return to the checkpoint and evaluate only the answer. The deliberation never stays in the context (the model's own chat format also omits earlier reasoning). | exact: checkpoint + evaluation of the new tokens |
| `compact_target` (0.5) | Rebuild to half the budget, so that a compaction buys twice the distance to the next one. | no state is reused |
| `stable_prefix` | The rebuilt context begins with a part that only grows at its end (request, one line per executed step). The scheduler keeps a snapshot at its end; the next compaction evaluates only what follows. | exact: snapshot reuse is by identical token prefix |

Not done: keeping attention pages across a compaction. For the attention layers alone that would be possible for
an unchanged prefix, but the recurrent layers make the prefix rule above the only safe one.

Adapter modes for measuring each part against the baseline D: `DP1` (target), `DP2` (stable prefix), `DP3`
(strip thinking), `DP` (all three). Reported per job: prompt tokens evaluated per generated token, tokens reused
and evaluated at compactions, positions freed by stripping.
