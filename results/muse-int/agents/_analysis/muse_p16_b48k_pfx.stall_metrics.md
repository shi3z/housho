## muse_p16_b48k_pfx

Sessions: 16. Stall, progress and compaction events: recorded.
Stalls per session: 1.2. Prompt tokens evaluated over the job (server counter): 684051.

| Session / task | Stalls | Appended notices | Rebuilds: stall | Rebuilds: budget | Rebuilds: all | Repeated actions (of commands) | Consecutive repeats | Recovery turns: median | max | Stalls not recovered | Stall after stall | Largest context | Evaluated again, tokens | share | Solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **job** | 19 | 0 | 19 | 1 | 20 | 161 (763) | 35 | 4 | 22 | 5 | 21.1 % | 47884 | 193777 | 28.3 % | 4 of 16 |
| s1 dna-assembly | 0 | 0 | 0 | 0 | 0 | 0 (10) | 0 | missing | missing | 0 | missing | 22096 | 0 | 0.0 % | no |
| s2 custom-memory-heap-crash | 2 | 0 | 2 | 0 | 2 | 37 (103) | 6 | 3 | 3 | 1 | 0.0 % | 31380 | 18513 | 30.3 % | no |
| s3 fix-ocaml-gc | 2 | 0 | 2 | 0 | 2 | 10 (57) | 6 | 16 | 22 | 0 | 50.0 % | 40085 | 18892 | 24.7 % | yes |
| s4 install-windows-3.11 | 2 | 0 | 2 | 0 | 2 | 4 (51) | 1 | 3.5 | 4 | 0 | 0.0 % | 34759 | 23592 | 37.6 % | no |
| s5 mailman | 3 | 0 | 3 | 0 | 3 | 34 (97) | 3 | missing | missing | 3 | 66.7 % | 32738 | 28451 | 32.7 % | no |
| s6 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (8) | 0 | missing | missing | 0 | missing | 12433 | 0 | 0.0 % | no |
| s7 qemu-startup | 0 | 0 | 0 | 0 | 0 | 0 (12) | 0 | missing | missing | 0 | missing | 22106 | 0 | 0.0 % | no |
| s8 rstan-to-pystan | 2 | 0 | 2 | 0 | 2 | 15 (54) | 2 | 1.5 | 2 | 0 | 0.0 % | 27183 | 18855 | 39.4 % | no |
| s9 custom-memory-heap-crash | 1 | 0 | 1 | 0 | 1 | 16 (60) | 5 | 4 | 4 | 0 | 0.0 % | 30253 | 6414 | 18.3 % | yes |
| s10 dna-assembly | 0 | 0 | 0 | 0 | 0 | 5 (35) | 0 | missing | missing | 0 | missing | 22360 | 0 | 0.0 % | no |
| s11 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (9) | 0 | missing | missing | 0 | missing | 12543 | 0 | 0.0 % | no |
| s12 install-windows-3.11 | 1 | 0 | 1 | 1 | 2 | 1 (47) | 0 | 2 | 2 | 0 | 0.0 % | 47884 | 26158 | 38.7 % | no |
| s13 fix-ocaml-gc | 2 | 0 | 2 | 0 | 2 | 10 (58) | 6 | 16 | 22 | 0 | 50.0 % | 40836 | 18892 | 24.5 % | yes |
| s14 mailman | 1 | 0 | 1 | 0 | 1 | 14 (78) | 3 | 4 | 4 | 0 | 0.0 % | 44403 | 8042 | 14.5 % | yes |
| s15 rstan-to-pystan | 2 | 0 | 2 | 0 | 2 | 14 (61) | 2 | 5.5 | 10 | 0 | 0.0 % | 25458 | 19975 | 37.0 % | no |
| s16 qemu-startup | 1 | 0 | 1 | 0 | 1 | 1 (23) | 1 | missing | missing | 1 | 0.0 % | 14267 | 5993 | 33.8 % | no |

Repeated action: a command identical to one of the session's previous 12 commands. Recovery: turns from a stall to the next file change or new test outcome. Share of evaluated-again tokens: job row over the server's prefill_tokens, session rows over the session's prompt tokens by kind.
