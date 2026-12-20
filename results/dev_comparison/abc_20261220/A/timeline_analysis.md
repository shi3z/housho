| Quantity | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | all |
|---|---|---|---|---|---|---|---|---|---|
| task | `/app/data/layout.png` is th | Prove the theorem `takens_em | Fix the Bun/TypeScript app's | Solve the Kuramoto-Sivashins | Design a 2D silicon-photonic | In `/app`, training complete | Quantitative proteomics expr | Build `fast_networkx`, a fas | |
| generated_tokens | 30765 | 31859 | 32023 | 32015 | 31835 | 31907 | 31366 | 31968 | 253738 |
| turns | 60 | 24 | 17 | 19 | 25 | 26 | 54 | 33 | 258 |
| discarded_tokens_exact | 44 | 739 | 6757 | 9786 | 1905 | 363 | 163 | 83 | 19840 |
| cutoff_turns_exact | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 2 |
| discarded_in_cutoff_turns_est | 0 | 0 | 4199 | 7005 | 0 | 0 | 0 | 0 | 11204 |
| discarded_in_last_turn_at_budget_est | 44 | 739 | 2558 | 2781 | 1905 | 363 | 163 | 83 | 8636 |
| repeated_calls_exact | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| malformed_tool_calls | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| think_closed_by_runtime_exact | 0 | 9 | 7 | 6 | 7 | 3 | 1 | 5 | 38 |
| compactions_exact | 12 | 8 | 6 | 5 | 5 | 8 | 5 | 6 | 55 |
| stall_rebuilds_exact | 3 | 1 | 0 | 1 | 1 | 2 | 2 | 2 | 12 |
| full_context_compactions | 9 | 7 | 6 | 4 | 4 | 6 | 3 | 4 | 43 |
| compact_evaluated_exact | 127317 | 51861 | 29223 | 28686 | 25691 | 71335 | 25470 | 19331 | 378914 |
| compact_reused_exact | 25824 | 17216 | 12912 | 10760 | 10760 | 17216 | 10760 | 12912 | 118360 |
| rebuild_s_exact | 200.3 | 83.9 | 45.2 | 47.9 | 42.7 | 113.0 | 38.6 | 29.5 | 601 |
| prompt_tokens_lead_exact | 232675 | 85079 | 55915 | 53802 | 48053 | 108017 | 62436 | 55508 | 701485 |
| rereads_after_paging_out_exact | 0 | 4 | 0 | 3 | 0 | 0 | 0 | 0 | 7 |
| memory_calls | 16 | 2 | 3 | 15 | 7 | 2 | 8 | 6 | 59 |
| model_s | 2437 | 2603 | 2651 | 2648 | 2642 | 2575 | 2615 | 2605 | 20776 |
| tool_s | 61 | 11 | 3 | 3 | 14 | 12 | 45 | 62 | 211 |

Cut-off turns:
- s3 at 1118 s: tool call cut by the output limit, turn of 348 s, about 4199 tokens
- s4 at 2236 s: tool call cut by the output limit, turn of 579 s, about 7005 tokens

Stall points found by replay (12 turns without a file change or test result):
- s1 turn 12 at 132 s, 26021 characters of answers and tool output since the last rebuild (about 7885 tokens, deliberation not included)
- s1 turn 30 at 1048 s, 69914 characters of answers and tool output since the last rebuild (about 21186 tokens, deliberation not included)
- s1 turn 45 at 1814 s, 40551 characters of answers and tool output since the last rebuild (about 12288 tokens, deliberation not included)
- s2 turn 20 at 2257 s, 43572 characters of answers and tool output since the last rebuild (about 13204 tokens, deliberation not included)
- s4 turn 15 at 2236 s, 60731 characters of answers and tool output since the last rebuild (about 18403 tokens, deliberation not included)
- s5 turn 12 at 1424 s, 17011 characters of answers and tool output since the last rebuild (about 5155 tokens, deliberation not included)
- s6 turn 12 at 975 s, 47160 characters of answers and tool output since the last rebuild (about 14291 tokens, deliberation not included)
- s6 turn 26 at 2700 s, 30276 characters of answers and tool output since the last rebuild (about 9175 tokens, deliberation not included)
- s7 turn 14 at 644 s, 25664 characters of answers and tool output since the last rebuild (about 7777 tokens, deliberation not included)
- s7 turn 46 at 2375 s, 47059 characters of answers and tool output since the last rebuild (about 14260 tokens, deliberation not included)
- s8 turn 12 at 683 s, 84327 characters of answers and tool output since the last rebuild (about 25554 tokens, deliberation not included)
- s8 turn 24 at 1482 s, 46649 characters of answers and tool output since the last rebuild (about 14136 tokens, deliberation not included)
