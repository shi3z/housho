# From thinking to acting (T512, T16384, D_1, D_2, D_3)

Solved: 1, 0, or `n/a` where the verifier gave no result (not counted either way). Before the first write: commands run before the first command that creates or changes a file, by class (inspect / check / setup / other). Tokens per command: generated tokens of the task divided by its commands. Gap: median time between the end of one command and the start of the next (thinking and generation). Output: what the commands returned, total.

## custom-memory-heap-crash

| run | solved | commands | first command (s) | first write (s) | before first write: n (inspect/check/setup/other) | inspect | check | write | commands/min | tokens/command | gap (s, median) | output (KiB) | thinking share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T512 | 1 | 57 | 14 | 45 | 4 (4/0/0/0) | 22 | 1 | 11 | 2.00 | 404 | 18.8 | 60 | 0.59 |
| T16384 | 1 | 37 | 12 | 53 | 4 (4/0/0/0) | 12 | 1 | 8 | 1.23 | 681 | 19.0 | 70 | 0.81 |
| D_1 | 0 | 33 | 12 | 57 | 4 (4/0/0/0) | 15 | 0 | 7 | 1.10 | 764 | 16.0 | 75 | 0.87 |
| D_2 | 1 | 25 | 12 | 48 | 5 (4/0/0/1) | 11 | 1 | 2 | 0.83 | 971 | 20.2 | 25 | 0.87 |
| D_3 | 0 | 26 | 12 | 50 | 4 (4/0/0/0) | 11 | 0 | 6 | 0.87 | 919 | 12.9 | 48 | 0.92 |

## dna-assembly

| run | solved | commands | first command (s) | first write (s) | before first write: n (inspect/check/setup/other) | inspect | check | write | commands/min | tokens/command | gap (s, median) | output (KiB) | thinking share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T512 | 0 | 43 | 22 | – | 43 (5/6/2/30) | 5 | 6 | 0 | 1.43 | 588 | 45.2 | 20 | 0.59 |
| T16384 | 0 | 15 | 19 | 131 | 9 (3/2/3/1) | 3 | 7 | 1 | 0.50 | 1,683 | 11.0 | 13 | 0.92 |
| D_1 | 0 | 21 | 19 | 114 | 9 (3/2/2/2) | 5 | 3 | 9 | 0.70 | 1,198 | 22.8 | 13 | 0.73 |
| D_2 | 0 | 31 | 20 | – | 31 (6/13/6/6) | 6 | 13 | 0 | 1.03 | 771 | 14.9 | 14 | 0.82 |
| D_3 | 0 | 24 | 19 | 227 | 9 (5/2/2/0) | 5 | 7 | 10 | 0.80 | 988 | 12.4 | 8 | 0.79 |

## fix-ocaml-gc

| run | solved | commands | first command (s) | first write (s) | before first write: n (inspect/check/setup/other) | inspect | check | write | commands/min | tokens/command | gap (s, median) | output (KiB) | thinking share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T512 | 1 | 74 | 9 | – | 74 (60/0/2/12) | 60 | 0 | 0 | 1.59 | 309 | 15.4 | 150 | 0.67 |
| T16384 | 1 | 67 | 7 | 2,705 | 63 (47/0/3/13) | 48 | 0 | 1 | 1.44 | 488 | 14.9 | 127 | 0.76 |
| D_1 | 1 | 57 | 7 | – | 57 (49/0/1/7) | 49 | 0 | 0 | 1.64 | 452 | 12.2 | 141 | 0.81 |
| D_2 | 1 | 77 | 7 | – | 77 (67/0/2/8) | 67 | 0 | 0 | 1.60 | 571 | 14.2 | 194 | 0.83 |
| D_3 | 1 | 84 | 7 | – | 84 (63/0/7/14) | 63 | 0 | 0 | 1.40 | 416 | 12.9 | 161 | 0.78 |

## install-windows-3.11

| run | solved | commands | first command (s) | first write (s) | before first write: n (inspect/check/setup/other) | inspect | check | write | commands/min | tokens/command | gap (s, median) | output (KiB) | thinking share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T512 | 0 | 112 | 23 | 567 | 24 (8/4/3/9) | 13 | 66 | 7 | 1.87 | 504 | 29.4 | 58 | 0.55 |
| T16384 | 0 | 110 | 21 | 599 | 20 (7/2/3/8) | 22 | 49 | 11 | 1.83 | 547 | 17.1 | 178 | 0.75 |
| D_1 | 0 | 87 | 21 | 617 | 25 (7/1/4/13) | 11 | 33 | 18 | 1.45 | 674 | 18.2 | 44 | 0.70 |
| D_2 | 0 | 84 | 21 | 424 | 12 (6/1/2/3) | 18 | 30 | 5 | 1.40 | 713 | 16.7 | 61 | 0.76 |
| D_3 | 0 | 108 | 21 | 611 | 20 (7/3/3/7) | 19 | 51 | 8 | 1.80 | 563 | 17.5 | 69 | 0.72 |

## large-scale-text-editing

| run | solved | commands | first command (s) | first write (s) | before first write: n (inspect/check/setup/other) | inspect | check | write | commands/min | tokens/command | gap (s, median) | output (KiB) | thinking share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T512 | 1 | 25 | 13 | 802 | 14 (7/0/0/7) | 8 | 2 | 2 | 1.25 | 450 | 40.8 | 4 | 0.65 |
| T16384 | 1 | 19 | 11 | 268 | 4 (3/0/0/1) | 6 | 0 | 7 | 0.95 | 797 | 23.4 | 5 | 0.82 |
| D_1 | 0 | 21 | 10 | 264 | 4 (3/0/0/1) | 6 | 0 | 9 | 1.05 | 732 | 31.8 | 4 | 0.81 |
| D_2 | 1 | 15 | 10 | 276 | 4 (3/0/0/1) | 3 | 1 | 7 | 0.75 | 966 | 42.2 | 3 | 0.84 |
| D_3 | 1 | 17 | 10 | 274 | 4 (3/0/0/1) | 4 | 2 | 4 | 0.85 | 884 | 33.2 | 3 | 0.80 |

## mailman

| run | solved | commands | first command (s) | first write (s) | before first write: n (inspect/check/setup/other) | inspect | check | write | commands/min | tokens/command | gap (s, median) | output (KiB) | thinking share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T512 | n/a | 66 | 25 | 1,354 | 51 (30/11/0/10) | 35 | 16 | 3 | 2.20 | 335 | 19.5 | 137 | 0.63 |
| T16384 | 0 | 35 | 23 | 1,334 | 26 (21/4/0/1) | 26 | 5 | 2 | 1.17 | 724 | 15.0 | 87 | 0.84 |
| D_1 | 0 | 33 | 23 | – | 33 (28/4/0/1) | 28 | 4 | 0 | 1.10 | 766 | 9.6 | 105 | 0.88 |
| D_2 | 0 | 30 | 23 | – | 30 (26/4/0/0) | 26 | 4 | 0 | 1.00 | 815 | 13.8 | 129 | 0.90 |
| D_3 | 0 | 37 | 23 | – | 37 (30/5/0/2) | 30 | 5 | 0 | 1.23 | 647 | 11.5 | 132 | 0.86 |

## qemu-startup

| run | solved | commands | first command (s) | first write (s) | before first write: n (inspect/check/setup/other) | inspect | check | write | commands/min | tokens/command | gap (s, median) | output (KiB) | thinking share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T512 | 0 | 26 | 41 | 273 | 8 (3/1/1/3) | 4 | 7 | 6 | 1.73 | 395 | 18.0 | 16 | 0.51 |
| T16384 | 0 | 17 | 39 | – | 17 (9/3/0/5) | 9 | 3 | 0 | 1.13 | 681 | 15.1 | 21 | 0.79 |
| D_1 | 0 | 18 | 39 | 171 | 5 (3/1/0/1) | 5 | 9 | 3 | 1.20 | 652 | 18.5 | 42 | 0.70 |
| D_2 | 0 | 17 | 38 | 521 | 9 (4/2/1/2) | 7 | 6 | 1 | 1.13 | 679 | 14.5 | 17 | 0.78 |
| D_3 | 0 | 17 | 42 | – | 17 (3/10/0/4) | 3 | 10 | 0 | 1.13 | 670 | 18.3 | 15 | 0.76 |

## rstan-to-pystan

| run | solved | commands | first command (s) | first write (s) | before first write: n (inspect/check/setup/other) | inspect | check | write | commands/min | tokens/command | gap (s, median) | output (KiB) | thinking share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T512 | 1 | 43 | 17 | 671 | 18 (7/5/4/2) | 13 | 14 | 3 | 1.43 | 417 | 18.2 | 33 | 0.49 |
| T16384 | 1 | 43 | 15 | – | 43 (14/17/4/8) | 14 | 17 | 0 | 1.43 | 415 | 14.9 | 58 | 0.60 |
| D_1 | 0 | 42 | 15 | 762 | 16 (5/9/1/1) | 8 | 23 | 5 | 1.40 | 551 | 20.0 | 49 | 0.66 |
| D_2 | 0 | 54 | 15 | – | 54 (34/14/3/3) | 34 | 14 | 0 | 1.80 | 443 | 14.5 | 122 | 0.80 |
| D_3 | 0 | 53 | 15 | 1,323 | 43 (21/16/4/2) | 28 | 18 | 1 | 1.77 | 435 | 15.8 | 117 | 0.79 |

## Per run, over the tasks

| run | commands | commands/min (median) | tokens/command (median) | gap (s, median of medians) | inspect | check | write | output (KiB) | first command (s, median) | first write (s, median) |
|---|---|---|---|---|---|---|---|---|---|---|
| T512 | 446 | 1.66 | 410 | 19.2 | 160 | 112 | 32 | 478 | 20 | 619 |
| T16384 | 343 | 1.20 | 681 | 15.0 | 140 | 82 | 30 | 559 | 17 | 434 |
| D_1 | 312 | 1.15 | 703 | 18.3 | 127 | 72 | 51 | 472 | 17 | 218 |
| D_2 | 333 | 1.08 | 742 | 14.7 | 172 | 69 | 15 | 566 | 17 | 350 |
| D_3 | 366 | 1.18 | 658 | 14.4 | 163 | 93 | 29 | 554 | 17 | 274 |
