## muse_stall_A2

Sessions: 8. Stall, progress and compaction events: recorded.
Stalls per session: 1. Prompt tokens evaluated over the job (server counter): 378207.

| Session / task | Stalls | Appended notices | Rebuilds: stall | Rebuilds: budget | Rebuilds: all | Repeated actions (of commands) | Consecutive repeats | Recovery turns: median | max | Stalls not recovered | Stall after stall | Largest context | Evaluated again, tokens | share | Solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **job** | 8 | 0 | 8 | 2 | 10 | 111 (505) | 30 | 8 | 16 | 1 | 12.5 % | 47293 | 96853 | 25.6 % | 4 of 8 |
| s1 custom-memory-heap-crash | 2 | 0 | 2 | 0 | 2 | 39 (116) | 8 | 7 | 10 | 0 | 0.0 % | 38183 | 18942 | 28.4 % | yes |
| s2 dna-assembly | 1 | 0 | 1 | 0 | 1 | 0 (12) | 0 | missing | missing | 1 | 0.0 % | 32220 | 8350 | 32.2 % | no |
| s3 fix-ocaml-gc | 2 | 0 | 2 | 0 | 2 | 23 (69) | 14 | 10 | 16 | 0 | 50.0 % | 36202 | 19315 | 27.2 % | yes |
| s4 install-windows-3.11 | 0 | 0 | 0 | 1 | 1 | 1 (52) | 0 | missing | missing | 0 | missing | 46042 | 15586 | 23.7 % | no |
| s5 large-scale-text-editing | 0 | 0 | 0 | 0 | 0 | 0 (57) | 0 | missing | missing | 0 | missing | 19836 | 0 | 0.0 % | no |
| s6 mailman | 1 | 0 | 1 | 1 | 2 | 31 (116) | 4 | 8 | 8 | 0 | 0.0 % | 47293 | 20679 | 24.9 % | yes |
| s7 qemu-startup | 1 | 0 | 1 | 0 | 1 | 0 (28) | 0 | 10 | 10 | 0 | 0.0 % | 22053 | 5949 | 28.6 % | no |
| s8 rstan-to-pystan | 1 | 0 | 1 | 0 | 1 | 17 (55) | 4 | 1 | 1 | 0 | 0.0 % | 29395 | 8032 | 21.1 % | yes |

Repeated action: a command identical to one of the session's previous 12 commands. Recovery: turns from a stall to the next file change or new test outcome. Share of evaluated-again tokens: job row over the server's prefill_tokens, session rows over the session's prompt tokens by kind.
