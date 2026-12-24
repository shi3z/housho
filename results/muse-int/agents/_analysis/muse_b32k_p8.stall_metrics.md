## muse_b32k_p8

Sessions: 8. Stall, progress and compaction events: recorded.
Stalls per session: 1.5. Prompt tokens evaluated over the job (server counter): 507604.

| Session / task | Stalls | Appended notices | Rebuilds: stall | Rebuilds: budget | Rebuilds: all | Repeated actions (of commands) | Consecutive repeats | Recovery turns: median | max | Stalls not recovered | Stall after stall | Largest context | Evaluated again, tokens | share | Solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **job** | 12 | 0 | 12 | 9 | 21 | 180 (584) | 24 | 6.5 | 21 | 2 | 16.7 % | 33286 | 180157 | 35.5 % | 2 of 8 |
| s1 dna-assembly | 0 | 0 | 0 | 1 | 1 | 0 (11) | 0 | missing | missing | 0 | missing | 32006 | 9354 | 42.2 % | no |
| s2 fix-ocaml-gc | 2 | 0 | 2 | 1 | 3 | 29 (77) | 11 | 15 | 21 | 0 | 50.0 % | 31977 | 26347 | 33.9 % | yes |
| s3 custom-memory-heap-crash | 3 | 0 | 3 | 2 | 5 | 57 (142) | 4 | 9 | 18 | 0 | 33.3 % | 32906 | 39931 | 37.4 % | no |
| s4 install-windows-3.11 | 2 | 0 | 2 | 0 | 2 | 6 (48) | 0 | 2 | 2 | 1 | 0.0 % | 33286 | 22469 | 41.0 % | no |
| s5 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (13) | 0 | missing | missing | 0 | missing | 16571 | 0 | 0.0 % | no |
| s6 mailman | 2 | 0 | 2 | 4 | 6 | 67 (191) | 5 | 6 | 7 | 0 | 0.0 % | 32934 | 47017 | 30.9 % | no |
| s7 rstan-to-pystan | 2 | 0 | 2 | 0 | 2 | 20 (66) | 4 | 2.5 | 4 | 0 | 0.0 % | 25327 | 15774 | 34.5 % | yes |
| s8 qemu-startup | 1 | 0 | 1 | 1 | 2 | 1 (36) | 0 | missing | missing | 1 | 0.0 % | 30443 | 19265 | 44.2 % | no |

Repeated action: a command identical to one of the session's previous 12 commands. Recovery: turns from a stall to the next file change or new test outcome. Share of evaluated-again tokens: job row over the server's prefill_tokens, session rows over the session's prompt tokens by kind.
