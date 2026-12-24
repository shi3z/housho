## muse_stall_A1

Sessions: 8. Stall, progress and compaction events: recorded.
Stalls per session: 1. Prompt tokens evaluated over the job (server counter): 360136.

| Session / task | Stalls | Appended notices | Rebuilds: stall | Rebuilds: budget | Rebuilds: all | Repeated actions (of commands) | Consecutive repeats | Recovery turns: median | max | Stalls not recovered | Stall after stall | Largest context | Evaluated again, tokens | share | Solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **job** | 8 | 0 | 8 | 2 | 10 | 137 (562) | 23 | 5.5 | 12 | 2 | 0.0 % | 48444 | 104021 | 28.9 % | 4 of 8 |
| s1 custom-memory-heap-crash | 2 | 0 | 2 | 0 | 2 | 32 (107) | 5 | 7.5 | 12 | 0 | 0.0 % | 47149 | 19037 | 24.1 % | yes |
| s2 dna-assembly | 1 | 0 | 1 | 0 | 1 | 3 (22) | 0 | 3 | 3 | 0 | 0.0 % | 23157 | 6489 | 31.2 % | no |
| s3 fix-ocaml-gc | 1 | 0 | 1 | 0 | 1 | 8 (46) | 6 | 11 | 11 | 0 | 0.0 % | 36054 | 8480 | 18.3 % | yes |
| s4 install-windows-3.11 | 1 | 0 | 1 | 1 | 2 | 23 (73) | 1 | missing | missing | 1 | 0.0 % | 48444 | 34836 | 48.5 % | no |
| s5 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (68) | 0 | missing | missing | 0 | missing | 20397 | 0 | 0.0 % | no |
| s6 mailman | 1 | 0 | 1 | 1 | 2 | 51 (161) | 4 | 8 | 8 | 0 | 0.0 % | 48021 | 20489 | 26.9 % | yes |
| s7 qemu-startup | 1 | 0 | 1 | 0 | 1 | 1 (25) | 1 | missing | missing | 1 | 0.0 % | 19388 | 6432 | 33.7 % | no |
| s8 rstan-to-pystan | 1 | 0 | 1 | 0 | 1 | 19 (60) | 6 | 2 | 2 | 0 | 0.0 % | 30779 | 8258 | 20.3 % | yes |

Repeated action: a command identical to one of the session's previous 12 commands. Recovery: turns from a stall to the next file change or new test outcome. Share of evaluated-again tokens: job row over the server's prefill_tokens, session rows over the session's prompt tokens by kind.
