## muse_stall_B1

Sessions: 8. Stall, progress and compaction events: recorded.
Stalls per session: 1.2. Prompt tokens evaluated over the job (server counter): 315162.

| Session / task | Stalls | Appended notices | Rebuilds: stall | Rebuilds: budget | Rebuilds: all | Repeated actions (of commands) | Consecutive repeats | Recovery turns: median | max | Stalls not recovered | Stall after stall | Largest context | Evaluated again, tokens | share | Solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **job** | 10 | 10 | 0 | 4 | 4 | 66 (376) | 24 | 4.5 | 30 | 2 | 20.0 % | 49041 | 53780 | 17.1 % | 4 of 8 |
| s1 custom-memory-heap-crash | 1 | 1 | 0 | 0 | 0 | 10 (35) | 5 | 2 | 2 | 0 | 0.0 % | 25912 | 0 | 0.0 % | yes |
| s2 fix-ocaml-gc | 3 | 3 | 0 | 1 | 1 | 14 (71) | 9 | 18 | 30 | 0 | 66.7 % | 47376 | 11881 | 16.5 % | yes |
| s3 dna-assembly | 1 | 1 | 0 | 0 | 0 | 0 (15) | 0 | missing | missing | 1 | 0.0 % | 29829 | 0 | 0.0 % | no |
| s4 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (14) | 0 | missing | missing | 0 | missing | 15846 | 0 | 0.0 % | no |
| s5 install-windows-3.11 | 2 | 2 | 0 | 1 | 1 | 1 (60) | 0 | 1.5 | 2 | 0 | 0.0 % | 49041 | 19455 | 35.9 % | no |
| s6 rstan-to-pystan | 1 | 1 | 0 | 0 | 0 | 9 (61) | 3 | 7 | 7 | 0 | 0.0 % | 47606 | 0 | 0.0 % | yes |
| s7 mailman | 1 | 1 | 0 | 2 | 2 | 28 (102) | 3 | 3 | 3 | 0 | 0.0 % | 48124 | 22444 | 25.4 % | yes |
| s8 qemu-startup | 1 | 1 | 0 | 0 | 0 | 4 (18) | 4 | missing | missing | 1 | 0.0 % | 37571 | 0 | 0.0 % | no |

Repeated action: a command identical to one of the session's previous 12 commands. Recovery: turns from a stall to the next file change or new test outcome. Share of evaluated-again tokens: job row over the server's prefill_tokens, session rows over the session's prompt tokens by kind.
