| Run | Solved | Timeouts | Ended by itself | Generated, all branches and probes | per solved task | Solved per GPU-hour | Thinking share | Prompt evaluated again | share of prompt | Forks | finished | Branches | State adopted | Busy tok/s | Thermal-limited share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D (pilot_D_1) | 1/8 | 7 | 1 | 210,271 | 210,271 | 1.0 | 0.762 | 207,888 | 0.593 | 0 | 0 | 0 | 0 | 66.33 | 0.511 |
| T512 (pilot_think_T512) | 4/8 | 6 | 2 | 189,310 | 47,328 | 3.98 | 0.581 | 247,774 | 0.559 | 0 | 0 | 0 | 0 | 63.2 | 0.63 |
| DYN (pilot_think_DYN) | 3/8 | 7 | 1 | 204,730 | 68,243 | 2.98 | 0.775 | 179,916 | 0.537 | 0 | 0 | 0 | 0 | 66.81 | 0.524 |
| T8192 (pilot_think_T8192) | 2/8 | 7 | 1 | 206,378 | 103,189 | 1.99 | 0.796 | 190,246 | 0.547 | 0 | 0 | 0 | 0 | 72.5 | 0.509 |
| T16384 (pilot_think_T16384) | 4/8 | 7 | 1 | 213,119 | 53,280 | 4.0 | 0.783 | 208,914 | 0.533 | 0 | 0 | 0 | 0 | 67.29 | 0.54 |
| AIR (pilot_think_AIR) | 1/8 | 8 | 0 | 365,445 | 365,445 | 0.83 | 0.755 | 375,639 | 0.53 | 7 | 2 | 71 | 0 | 122.12 | 0.907 |
| AIRI (pilot_think_AIRI) | 1/8 | 7 | 1 | 319,197 | 319,197 | 0.98 | 0.699 | 356,528 | 0.357 | 5 | 3 | 71 | 0 | 116.54 | 0.944 |

| Task | D | T512 | DYN | T8192 | T16384 | AIR | AIRI | Solved in |
|---|---|---|---|---|---|---|---|---|
| custom-memory-heap-crash | 0 t | 1 | 1 t | 0 t | 1 t | 0 t | 0 t | 3 of 7 |
| dna-assembly | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 of 7 |
| fix-ocaml-gc | 1 | 1 | 1 | 1 | 1 | 1 t | 0 t | 6 of 7 |
| install-windows-3.11 | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 of 7 |
| large-scale-text-editing | 0 t | 1 t | 1 t | 0 t | 1 t | 0 t | 1 | 4 of 7 |
| mailman | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 of 7 |
| qemu-startup | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 t | 0 of 7 |
| rstan-to-pystan | 0 t | 1 t | 0 t | 1 t | 1 t | 0 t | 0 t | 3 of 7 |

`t`: the harness stopped the agent at the task's time limit (the workspace is scored as it was).
