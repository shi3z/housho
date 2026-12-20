# Terminal-Bench 4.1 smoke run 1 (mode D, 5 tasks at once, 1 attempt) — invalid as a measurement

Result: reward 0 on all five tasks. **This run does not measure the model or the architecture**: four trials
ended through a defect of the agent runtime and the fifth was ended by the operator. It is kept as a record of
the failure, not as a score.

| Task | Agent time | Turns | Generated | Discarded | Ended as |
|---|---|---|---|---|---|
| bun-sourcemap-leak | 1,893 s | 13 | 28,856 | 24,000 | output limit three times in a row |
| ks-solver-cpp | 1,644 s | 10 | 24,674 | 24,000 | output limit three times in a row |
| takens-embedding-lean | 1,380 s | 9 | 20,706 | 20,000 | output limit three times in a row |
| wdm-design | 3,421 s | 48 | 56,947 | 36,000 | output limit three times in a row |
| layout-config-recreation | about 82 min | – | about 79,000 | – | operator ended the session; Harbor recorded an HTTP error |

## The defect

A turn could generate at most 4,000 tokens. On these tasks the model's thinking alone ran past that limit. The
runtime then threw the whole turn away, told the model to act, and the model began the same deliberation again.
After three such turns in a row the session ended and reported itself as `done (turn hit the token limit)`.
Between 63 % and 97 % of all generated tokens of those four sessions were discarded this way.

This is the same class of fault as the file re-read loop found earlier: state the model had built (here its
reasoning) was dropped by the runtime and had to be rebuilt.

## Changes made because of it

* Thinking budget (`think_budget`, 3,000 tokens in the adapter): when the thinking of a turn reaches it, the
  runtime appends the end of the think block to the context and the same turn goes on to its action. The
  thinking stays in the context; nothing is discarded or regenerated.
* A session that still ends through repeated cut-offs reports `stopped (output limit)`, not `done`.
* Ending a session from outside removed it before the harness could fetch the result (the HTTP error above).

Not verified yet at the time of writing: whether the thinking budget removes the failure. Smoke run 2 tests that.

## GPU during the run (`telemetry_summary.json`)

93 % of the busy time was spent in software thermal throttling at 84 °C (mean clock 1,305 MHz against 1,410 MHz
unthrottled, 176 W). Mean generation rate while busy 47.6 tok/s with at most five sessions, most of the time
fewer. No safety mechanism was changed.
