## muse_stall_B2

Sessions: 8. Stall, progress and compaction events: recorded.
Stalls per session: 1.5. Prompt tokens evaluated over the job (server counter): 291774.

| Session / task | Stalls | Appended notices | Rebuilds: stall | Rebuilds: budget | Rebuilds: all | Repeated actions (of commands) | Consecutive repeats | Recovery turns: median | max | Stalls not recovered | Stall after stall | Largest context | Evaluated again, tokens | share | Solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **job** | 12 | 12 | 0 | 4 | 4 | 78 (411) | 19 | 2 | 14 | 0 | 16.7 % | 49918 | 50966 | 17.5 % | 4 of 8 |
| s1 custom-memory-heap-crash | 3 | 3 | 0 | 1 | 1 | 15 (69) | 4 | 1 | 13 | 0 | 33.3 % | 49918 | 12688 | 20.4 % | yes |
| s2 dna-assembly | 1 | 1 | 0 | 0 | 0 | 0 (22) | 0 | 2 | 2 | 0 | 0.0 % | 34998 | 0 | 0.0 % | no |
| s3 fix-ocaml-gc | 2 | 2 | 0 | 1 | 1 | 12 (50) | 6 | 7.5 | 12 | 0 | 0.0 % | 46571 | 12629 | 22.2 % | yes |
| s4 install-windows-3.11 | 2 | 2 | 0 | 1 | 1 | 20 (89) | 1 | 1.5 | 2 | 0 | 0.0 % | 46899 | 15610 | 30.0 % | no |
| s5 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (14) | 0 | missing | missing | 0 | missing | 18436 | 0 | 0.0 % | no |
| s6 mailman | 3 | 3 | 0 | 1 | 1 | 25 (98) | 4 | 11 | 14 | 0 | 33.3 % | 47084 | 10039 | 14.8 % | yes |
| s7 rstan-to-pystan | 1 | 1 | 0 | 0 | 0 | 6 (39) | 4 | 1 | 1 | 0 | 0.0 % | 35049 | 0 | 0.0 % | yes |
| s8 qemu-startup | 0 | 0 | 0 | 0 | 0 | 0 (30) | 0 | missing | missing | 0 | missing | 20689 | 0 | 0.0 % | no |

Repeated action: a command identical to one of the session's previous 12 commands. Recovery: turns from a stall to the next file change or new test outcome. Share of evaluated-again tokens: job row over the server's prefill_tokens, session rows over the session's prompt tokens by kind.
