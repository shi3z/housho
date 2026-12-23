# Pilot runs task by task (results/official_benchmarks/dev_ladder_ledger)

Runs: D_1, D_2, D_3, AIR, AIRI, DYN, DYNP, T16384, T512, T8192. One run each unless the name repeats (D_1, D_2, D_3: the same condition).

## Solved (1) or not (0), per task and run

| task | D_1 | D_2 | D_3 | AIR | AIRI | DYN | DYNP | T16384 | T512 | T8192 | runs solved |
|---|---|---|---|---|---|---|---|---|---|---|---|
| custom-memory-heap-crash | 0 | 1 | 0 | 0 | 0 | 1 | 1 | 1 | 1 | 0 | 5/10 |
| dna-assembly | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0/10 |
| fix-ocaml-gc | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 9/10 |
| install-windows-3.11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0/10 |
| large-scale-text-editing | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 | 6/10 |
| mailman | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0/9 |
| qemu-startup | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0/10 |
| rstan-to-pystan | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 3/10 |
| **solved** | 1 | 3 | 2 | 1 | 1 | 3 | 2 | 4 | 4 | 2 |  |

## Baseline repeats, task by task

Per run, in the order D_1, D_2, D_3. Thinking share = thinking tokens / generated tokens. Rebuild = prompt tokens evaluated again after compactions (`compact_evaluated`).

| task | solved | generated tokens | agent time (s) | thinking share | rebuild prompt tokens | compactions | stalls |
|---|---|---|---|---|---|---|---|
| custom-memory-heap-crash | 0 / 1 / 0 | 25,210 / 24,272 / 23,900 | 1,800 / 1,800 / 1,800 | 0.87 / 0.87 / 0.92 | 34,884 / 35,189 / 26,779 | 7 / 6 / 5 | 1 / 1 / 1 |
| dna-assembly | 0 / 0 / 0 | 25,156 / 23,895 / 23,720 | 1,800 / 1,800 / 1,800 | 0.73 / 0.82 / 0.79 | 8,006 / 12,974 / 24,539 | 2 / 3 / 4 | 1 / 2 / 0 |
| fix-ocaml-gc | 1 / 1 / 1 | 25,765 / 43,963 / 34,953 | 2,081 / 2,897 / 3,600 | 0.81 / 0.83 / 0.78 | 32,901 / 46,661 / 38,183 | 8 / 11 / 9 | 4 / 6 / 5 |
| install-windows-3.11 | 0 / 0 / 0 | 58,605 / 59,855 / 60,789 | 3,600 / 3,600 / 3,600 | 0.70 / 0.76 / 0.72 | 64,491 / 72,977 / 62,422 | 9 / 12 / 9 | 2 / 3 / 4 |
| large-scale-text-editing | 0 / 1 / 1 | 15,381 / 14,487 / 15,036 | 1,200 / 1,203 / 1,200 | 0.81 / 0.84 / 0.80 | 8,064 / 3,557 / 3,584 | 2 / 1 / 1 | 0 / 0 / 0 |
| mailman | 0 / 0 / 0 | 25,284 / 24,447 / 23,928 | 1,800 / 1,800 / 1,800 | 0.88 / 0.90 / 0.86 | 26,732 / 25,034 / 26,886 | 6 / 6 / 6 | 1 / 1 / 1 |
| qemu-startup | 0 / 0 / 0 | 11,744 / 11,549 / 11,392 | 900 / 902 / 900 | 0.70 / 0.78 / 0.76 | 9,104 / 3,411 / 5,319 | 2 / 1 / 1 | 0 / 0 / 0 |
| rstan-to-pystan | 0 / 0 / 0 | 23,126 / 23,910 / 23,059 | 1,800 / 1,800 / 1,800 | 0.66 / 0.80 / 0.79 | 23,706 / 54,060 / 51,317 | 4 / 11 / 10 | 1 / 0 / 0 |

| total over 8 tasks | D_1 | D_2 | D_3 | range |
|---|---|---|---|---|
| generated tokens | 210,271 | 226,378 | 216,777 | 16,107 |
| rebuild prompt tokens | 207,888 | 253,863 | 239,029 | 45,975 |
| thinking tokens | 160,218 | 184,423 | 171,129 | 24,205 |
| tool calls | 345 | 401 | 419 | 74 |
| solved | 1 | 3 | 2 |  |

## Activity per run (sum or median over the 8 tasks)

Commands, writes and checks are counted from the commands the agent ran (`failure_analysis.csv`): a write is a command that creates or changes a file, a check is a command that runs a test or the program. First write / first check: seconds from the start of the task, median over the tasks that had one.

| run | solved | generated | thinking share | turns | tool calls | commands | write commands | check commands | tasks with a write | tasks with own checks | first write (s, median) | first check (s, median) | rebuild prompt tokens | compactions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D_1 | 1 | 210,271 | 0.76 | 282 | 345 | 312 | 51 | 82 | 6 | 5 | 218 | 57 | 207,888 | 40 |
| D_2 | 3 | 226,378 | 0.81 | 291 | 401 | 333 | 15 | 69 | 4 | 7 | 350 | 232 | 253,863 | 51 |
| D_3 | 2 | 216,777 | 0.79 | 317 | 419 | 366 | 29 | 98 | 5 | 6 | 274 | 118 | 239,029 | 45 |
| AIR | 1 | 365,445 | 0.23 | 189 | 238 | 760 | 38 | 153 | 6 | 6 | 522 | 175 | 340,356 | 24 |
| AIRI | 1 | 319,197 | 0.25 | 147 | 205 | 1,223 | 29 | 82 | 6 | 6 | 491 | 94 | 338,410 | 21 |
| DYN | 3 | 204,730 | 0.77 | 266 | 347 | 299 | 23 | 73 | 6 | 5 | 354 | 128 | 179,916 | 37 |
| DYNP | 2 | 206,937 | 0.79 | 281 | 366 | 301 | 27 | 56 | 5 | 5 | 285 | 252 | 204,427 | 41 |
| T16384 | 4 | 213,119 | 0.78 | 296 | 398 | 343 | 30 | 82 | 6 | 6 | 434 | 126 | 208,914 | 40 |
| T512 | 4 | 189,310 | 0.58 | 437 | 507 | 446 | 32 | 118 | 6 | 7 | 619 | 59 | 247,774 | 40 |
| T8192 | 2 | 206,378 | 0.80 | 264 | 354 | 309 | 32 | 66 | 6 | 5 | 259 | 88 | 190,246 | 38 |

## T512 against the baseline repeats, task by task

Each cell: T512 vs D_1 / D_2 / D_3.

| task | solved | turns | generated tokens | commands | write commands | check commands | first write (s) | first check (s) |
|---|---|---|---|---|---|---|---|---|
| custom-memory-heap-crash | 1 vs 0 / 1 / 0 | 54 vs 24 / 21 / 21 | 23,038 vs 25,210 / 24,272 / 23,900 | 57 vs 33 / 25 / 26 | 11 vs 7 / 2 / 6 | 2 vs 0 / 1 / 0 | 45 vs 57 / 48 / 50 | 184 vs – / 1,475 / – |
| dna-assembly | 0 vs 0 / 0 / 0 | 40 vs 19 / 25 / 22 | 25,289 vs 25,156 / 23,895 / 23,720 | 43 vs 21 / 31 / 24 | 0 vs 9 / 0 / 10 | 6 vs 12 / 13 / 10 | – vs 114 / – / 227 | 49 vs 44 / 45 / 37 |
| fix-ocaml-gc | 1 vs 1 / 1 / 1 | 80 vs 60 / 91 / 89 | 22,901 vs 25,765 / 43,963 / 34,953 | 74 vs 57 / 77 / 84 | 0 vs 0 / 0 / 0 | 0 vs 0 / 0 / 0 | – vs – / – / – | – vs – / – / – |
| install-windows-3.11 | 0 vs 0 / 0 / 0 | 108 vs 75 / 66 / 88 | 56,489 vs 58,605 / 59,855 / 60,789 | 112 vs 87 / 84 / 108 | 7 vs 18 / 5 / 8 | 66 vs 33 / 30 / 52 | 567 vs 617 / 424 / 611 | 44 vs 376 / 232 / 174 |
| large-scale-text-editing | 1 vs 0 / 1 / 1 | 24 vs 21 / 15 / 18 | 11,258 vs 15,381 / 14,487 / 15,036 | 25 vs 21 / 15 / 17 | 2 vs 9 / 7 / 4 | 2 vs 0 / 1 / 2 | 802 vs 264 / 276 / 274 | 1,154 vs – / 401 / 1,141 |
| mailman | – vs 0 / 0 / 0 | 60 vs 25 / 20 / 24 | 22,131 vs 25,284 / 24,447 / 23,928 | 66 vs 33 / 30 / 37 | 3 vs 0 / 0 / 0 | 18 vs 4 / 4 / 5 | 1,354 vs – / – / – | 25 vs 23 / 23 / 23 |
| qemu-startup | 0 vs 0 / 0 / 0 | 25 vs 17 / 11 / 14 | 10,281 vs 11,744 / 11,549 / 11,392 | 26 vs 18 / 17 / 17 | 6 vs 3 / 1 / 0 | 7 vs 9 / 6 / 10 | 273 vs 171 / 521 / – | 59 vs 57 / 283 / 63 |
| rstan-to-pystan | 1 vs 0 / 0 / 0 | 46 vs 41 / 42 / 41 | 17,923 vs 23,126 / 23,910 / 23,059 | 43 vs 42 / 54 / 53 | 3 vs 5 / 0 / 1 | 17 vs 24 / 14 / 19 | 671 vs 762 / – / 1,323 | 68 vs 236 / 168 / 202 |

