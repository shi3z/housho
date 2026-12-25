# Tool output in the context: baseline and replay of virtualization

Jobs: load_default_p16, load_default_p8, load_switches_p16, load_switches_p8 (48 sessions). Produced by scripts/tool_output_replay.py. No model was run.

## Validation of the reconstruction (MEASURED vs RECONSTRUCTED)

- Tokenizer: native_tokenize (the runtime's tokenizer).
- Turns whose prompt is the results of the previous turn's calls: 1503; rebuilt prompt equals the ledger's measured `prompt` exactly on 1055, and exactly after subtracting the forced closing of the think block (27 tokens, a constant) on 448 more: 100.0 % of the turns. Other turns: 0; mean absolute error over all turns 0.0 tokens, max 0. Sums: 1,006,784 rebuilt + 12,096 forced closings vs 1,018,880 measured.
- Turns after which the context was rebuilt (results entered as digest lines, not as new prefill): 197 detected; counter `compactions`: 199.
- Results evaluated as new prefill, reconstructed: 991,754 tokens; measured counters pf_tool + pf_mem (character-share attribution): 991,250.

## Baseline per call (RECONSTRUCTED, tokens of the `<tool_response>` block as evaluated)

Calls: 2165 in the archive; 1915 evaluated as new prefill, 246 entered through a compaction digest, 4 never evaluated, 0 unmatched. Cut by the runtime today (> 6000 bytes): 127; harness cap (200,000 bytes) hit: 0. mem_read calls: 51, of a cut output: 2. Bytes per token of shown results: 3.013.

| set | calls | p50 | p90 | p99 | max | mean | sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| all results, as shown | 1915 | 261 | 1474 | 2231 | 4464 | 517.9 | 991,754 |
| without memory tools, as shown | 1796 | 249 | 1507 | 2231 | 4464 | 513.6 | 922,390 |
| the complete output (not shown in full) | 1915 | 256 | 1503 | 3197 | 26238 | 578.1 | 1,107,093 |

| shown tokens per call | calls | share of calls | tokens | share of result prefill |
|---|---:|---:|---:|---:|
| 0-128 | 658 | 34.4 % | 33,353 | 3.4 % |
| 129-512 | 559 | 29.2 % | 153,166 | 15.4 % |
| 513-1024 | 349 | 18.2 % | 259,482 | 26.2 % |
| 1025-2048 | 325 | 17.0 % | 480,579 | 48.5 % |
| 2049-4096 | 23 | 1.2 % | 60,710 | 6.1 % |
| >4096 | 1 | 0.1 % | 4,464 | 0.4 % |

| command type | calls | tokens | share | p50 | p90 | max |
|---|---:|---:|---:|---:|---:|---:|
| file read | 467 | 444,075 | 44.8 % | 1001 | 1746 | 3734 |
| ls/grep/find | 393 | 196,488 | 19.8 % | 251 | 1368 | 3141 |
| other | 576 | 180,732 | 18.2 % | 155 | 764 | 4464 |
| memory tool | 119 | 69,364 | 7.0 % | 630 | 922 | 3144 |
| build | 156 | 68,642 | 6.9 % | 216 | 1281 | 2319 |
| package install | 73 | 21,194 | 2.1 % | 152 | 791 | 1671 |
| test run | 30 | 9,601 | 1.0 % | 250 | 572 | 572 |
| file write | 101 | 1,658 | 0.2 % | 18 | 21 | 22 |

## Replay (ARITHMETIC)

Stub: status line, one header line, first 10 lines (<= 600 bytes), up to 8 error/warning lines, last 15 lines (<= 900 bytes), lines cut at 160 bytes. A result is replaced when its complete output has more tokens than the threshold and the stub is smaller than what is shown today. Memory tools and file writes are never replaced. A follow-up read: 512 + 20 prompt tokens and 60 generated tokens (1.3 ms per prompt token, 8.8 ms per generated token derived from gpu_busy_s).

### Scope: all tools

| threshold | replaced calls | stub p50 | new prefill saved | of result prefill | of all evaluated prefill | hidden text used later (any / within 2 turns) | fewer-rebuild effect on repeated prefill |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 336 (17.5 %) | 393 | 384,427 | 38.8 % | 18.6 % | 48 / 27 | 150,907 |
| 2,048 | 69 (3.6 %) | 447 | 110,059 | 11.1 % | 5.3 % | 25 / 17 | 43,204 |
| 4,096 | 9 (0.5 %) | 528 | 18,208 | 1.8 % | 0.9 % | 2 / 1 | 7,148 |
| 512 | 596 (31.1 %) | 396 | 470,729 | 47.5 % | 22.8 % | 64 / 34 | 184,785 |
| 256 | 658 (34.4 %) | 387 | 476,105 | 48.0 % | 23.1 % | 67 / 35 | 186,895 |

| threshold | follow-up reads | reads | net new prefill saved | of result prefill | generated tokens added | GPU s saved | of GPU busy time |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,024 | log estimate | 48.0 | 358,891 | 36.2 % | 2,880 | 441.2 | 4.97 % |
| 1,024 | 0 % | 0.0 | 384,427 | 38.8 % | 0 | 499.8 | 5.63 % |
| 1,024 | 25 % | 84.0 | 339,739 | 34.3 % | 5,040 | 397.2 | 4.47 % |
| 1,024 | 50 % | 168.0 | 295,051 | 29.8 % | 10,080 | 294.7 | 3.32 % |
| 1,024 | 100 % | 336.0 | 205,675 | 20.7 % | 20,160 | 89.7 | 1.01 % |
| 1,024 | 50 %, a whole turn (158 generated) | 168.0 | 295,051 | 29.8 % | 26,544 | 149.6 | 1.69 % |
| 2,048 | log estimate | 25.0 | 96,759 | 9.8 % | 1,500 | 112.6 | 1.27 % |
| 2,048 | 0 % | 0.0 | 110,059 | 11.1 % | 0 | 143.1 | 1.61 % |
| 2,048 | 25 % | 17.2 | 100,882 | 10.2 % | 1,035 | 122.0 | 1.38 % |
| 2,048 | 50 % | 34.5 | 91,705 | 9.2 % | 2,070 | 101.0 | 1.14 % |
| 2,048 | 100 % | 69.0 | 73,351 | 7.4 % | 4,140 | 58.9 | 0.66 % |
| 2,048 | 50 %, a whole turn (158 generated) | 34.5 | 91,705 | 9.2 % | 5,451 | 71.2 | 0.80 % |
| 4,096 | log estimate | 2.0 | 17,144 | 1.7 % | 120 | 21.2 | 0.24 % |
| 4,096 | 0 % | 0.0 | 18,208 | 1.8 % | 0 | 23.7 | 0.27 % |
| 4,096 | 25 % | 2.2 | 17,011 | 1.7 % | 135 | 20.9 | 0.24 % |
| 4,096 | 50 % | 4.5 | 15,814 | 1.6 % | 270 | 18.2 | 0.21 % |
| 4,096 | 100 % | 9.0 | 13,420 | 1.4 % | 540 | 12.7 | 0.14 % |
| 4,096 | 50 %, a whole turn (158 generated) | 4.5 | 15,814 | 1.6 % | 711 | 14.3 | 0.16 % |
| 512 | log estimate | 64.0 | 436,681 | 44.0 % | 3,840 | 533.8 | 6.01 % |
| 512 | 0 % | 0.0 | 470,729 | 47.5 % | 0 | 611.9 | 6.89 % |
| 512 | 25 % | 149.0 | 391,461 | 39.5 % | 8,940 | 430.1 | 4.84 % |
| 512 | 50 % | 298.0 | 312,193 | 31.5 % | 17,880 | 248.2 | 2.80 % |
| 512 | 100 % | 596.0 | 153,657 | 15.5 % | 35,760 | -115.5 | -1.30 % |
| 512 | 50 %, a whole turn (158 generated) | 298.0 | 312,193 | 31.5 % | 47,084 | -9.2 | -0.10 % |
| 256 | log estimate | 67.0 | 440,461 | 44.4 % | 4,020 | 537.2 | 6.05 % |
| 256 | 0 % | 0.0 | 476,105 | 48.0 % | 0 | 618.9 | 6.97 % |
| 256 | 25 % | 164.5 | 388,591 | 39.2 % | 9,870 | 418.2 | 4.71 % |
| 256 | 50 % | 329.0 | 301,077 | 30.4 % | 19,740 | 217.4 | 2.45 % |
| 256 | 100 % | 658.0 | 126,049 | 12.7 % | 39,480 | -184.1 | -2.07 % |
| 256 | 50 %, a whole turn (158 generated) | 329.0 | 301,077 | 30.4 % | 51,982 | -66.8 | -0.75 % |

Results over the threshold that reached the context only as a digest line of a rebuild (cut to 1,500 bytes there today):

| threshold | results | digest tokens today | with the stub |
|---:|---:|---:|---:|
| 1,024 | 62 | 30,583 | 25,028 |
| 2,048 | 11 | 6,090 | 4,840 |
| 4,096 | 1 | 846 | 578 |
| 512 | 102 | 49,506 | 40,973 |
| 256 | 137 | 62,453 | 53,263 |

By command type (replaced calls, tokens saved, calls whose hidden text a later command used):

- 1,024: file read 216 calls, 248,916 saved, 33 used; ls/grep/find 64 calls, 70,892 saved, 8 used; other 35 calls, 41,102 saved, 3 used; build 20 calls, 22,502 saved, 4 used; package install 1 calls, 1,015 saved, 0 used
- 2,048: file read 41 calls, 59,985 saved, 16 used; other 13 calls, 24,100 saved, 3 used; ls/grep/find 13 calls, 22,635 saved, 6 used; build 2 calls, 3,339 saved, 0 used
- 4,096: other 4 calls, 8,280 saved, 2 used; file read 3 calls, 5,634 saved, 0 used; ls/grep/find 1 calls, 2,475 saved, 0 used; build 1 calls, 1,819 saved, 0 used
- 512: file read 324 calls, 298,185 saved, 44 used; ls/grep/find 125 calls, 86,030 saved, 10 used; other 90 calls, 52,268 saved, 6 used; build 45 calls, 29,864 saved, 4 used; package install 12 calls, 4,382 saved, 0 used
- 256: file read 347 calls, 300,238 saved, 45 used; ls/grep/find 138 calls, 87,440 saved, 12 used; other 106 calls, 53,338 saved, 6 used; build 51 calls, 30,481 saved, 4 used; package install 15 calls, 4,521 saved, 0 used; test run 1 calls, 87 saved, 0 used

### Scope: without file reads

| threshold | replaced calls | stub p50 | new prefill saved | of result prefill | of all evaluated prefill | hidden text used later (any / within 2 turns) | fewer-rebuild effect on repeated prefill |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 120 (6.3 %) | 481 | 135,511 | 13.7 % | 6.6 % | 15 / 7 | 53,195 |
| 2,048 | 28 (1.5 %) | 431 | 50,074 | 5.1 % | 2.4 % | 9 / 2 | 19,657 |
| 4,096 | 6 (0.3 %) | 500 | 12,574 | 1.3 % | 0.6 % | 2 / 1 | 4,936 |
| 512 | 272 (14.2 %) | 483 | 172,544 | 17.4 % | 8.4 % | 20 / 10 | 67,732 |
| 256 | 311 (16.2 %) | 461 | 175,867 | 17.7 % | 8.5 % | 22 / 11 | 69,037 |

| threshold | follow-up reads | reads | net new prefill saved | of result prefill | generated tokens added | GPU s saved | of GPU busy time |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,024 | log estimate | 15.0 | 127,531 | 12.9 % | 900 | 157.9 | 1.78 % |
| 1,024 | 0 % | 0.0 | 135,511 | 13.7 % | 0 | 176.2 | 1.98 % |
| 1,024 | 25 % | 30.0 | 119,551 | 12.0 % | 1,800 | 139.5 | 1.57 % |
| 1,024 | 50 % | 60.0 | 103,591 | 10.4 % | 3,600 | 102.9 | 1.16 % |
| 1,024 | 100 % | 120.0 | 71,671 | 7.2 % | 7,200 | 29.7 | 0.34 % |
| 1,024 | 50 %, a whole turn (158 generated) | 60.0 | 103,591 | 10.4 % | 9,480 | 51.1 | 0.58 % |
| 2,048 | log estimate | 9.0 | 45,286 | 4.6 % | 540 | 54.1 | 0.61 % |
| 2,048 | 0 % | 0.0 | 50,074 | 5.1 % | 0 | 65.1 | 0.73 % |
| 2,048 | 25 % | 7.0 | 46,350 | 4.7 % | 420 | 56.6 | 0.64 % |
| 2,048 | 50 % | 14.0 | 42,626 | 4.3 % | 840 | 48.0 | 0.54 % |
| 2,048 | 100 % | 28.0 | 35,178 | 3.5 % | 1,680 | 30.9 | 0.35 % |
| 2,048 | 50 %, a whole turn (158 generated) | 14.0 | 42,626 | 4.3 % | 2,212 | 35.9 | 0.40 % |
| 4,096 | log estimate | 2.0 | 11,510 | 1.2 % | 120 | 13.9 | 0.16 % |
| 4,096 | 0 % | 0.0 | 12,574 | 1.3 % | 0 | 16.3 | 0.18 % |
| 4,096 | 25 % | 1.5 | 11,776 | 1.2 % | 90 | 14.5 | 0.16 % |
| 4,096 | 50 % | 3.0 | 10,978 | 1.1 % | 180 | 12.7 | 0.14 % |
| 4,096 | 100 % | 6.0 | 9,382 | 0.9 % | 360 | 9.0 | 0.10 % |
| 4,096 | 50 %, a whole turn (158 generated) | 3.0 | 10,978 | 1.1 % | 474 | 10.1 | 0.11 % |
| 512 | log estimate | 20.0 | 161,904 | 16.3 % | 1,200 | 199.9 | 2.25 % |
| 512 | 0 % | 0.0 | 172,544 | 17.4 % | 0 | 224.3 | 2.53 % |
| 512 | 25 % | 68.0 | 136,368 | 13.8 % | 4,080 | 141.3 | 1.59 % |
| 512 | 50 % | 136.0 | 100,192 | 10.1 % | 8,160 | 58.3 | 0.66 % |
| 512 | 100 % | 272.0 | 27,840 | 2.8 % | 16,320 | -107.7 | -1.21 % |
| 512 | 50 %, a whole turn (158 generated) | 136.0 | 100,192 | 10.1 % | 21,488 | -59.2 | -0.67 % |
| 256 | log estimate | 22.0 | 164,163 | 16.6 % | 1,320 | 201.8 | 2.27 % |
| 256 | 0 % | 0.0 | 175,867 | 17.7 % | 0 | 228.6 | 2.57 % |
| 256 | 25 % | 77.8 | 134,504 | 13.6 % | 4,665 | 133.7 | 1.51 % |
| 256 | 50 % | 155.5 | 93,141 | 9.4 % | 9,330 | 38.8 | 0.44 % |
| 256 | 100 % | 311.0 | 10,415 | 1.1 % | 18,660 | -150.9 | -1.70 % |
| 256 | 50 %, a whole turn (158 generated) | 155.5 | 93,141 | 9.4 % | 24,569 | -95.5 | -1.08 % |

Results over the threshold that reached the context only as a digest line of a rebuild (cut to 1,500 bytes there today):

| threshold | results | digest tokens today | with the stub |
|---:|---:|---:|---:|
| 1,024 | 23 | 13,082 | 11,285 |
| 2,048 | 4 | 2,953 | 2,263 |
| 4,096 | 1 | 846 | 578 |
| 512 | 42 | 22,421 | 19,102 |
| 256 | 69 | 32,493 | 29,061 |

By command type (replaced calls, tokens saved, calls whose hidden text a later command used):

- 1,024: ls/grep/find 64 calls, 70,892 saved, 8 used; other 35 calls, 41,102 saved, 3 used; build 20 calls, 22,502 saved, 4 used; package install 1 calls, 1,015 saved, 0 used
- 2,048: other 13 calls, 24,100 saved, 3 used; ls/grep/find 13 calls, 22,635 saved, 6 used; build 2 calls, 3,339 saved, 0 used
- 4,096: other 4 calls, 8,280 saved, 2 used; ls/grep/find 1 calls, 2,475 saved, 0 used; build 1 calls, 1,819 saved, 0 used
- 512: ls/grep/find 125 calls, 86,030 saved, 10 used; other 90 calls, 52,268 saved, 6 used; build 45 calls, 29,864 saved, 4 used; package install 12 calls, 4,382 saved, 0 used
- 256: ls/grep/find 138 calls, 87,440 saved, 12 used; other 106 calls, 53,338 saved, 6 used; build 51 calls, 30,481 saved, 4 used; package install 15 calls, 4,521 saved, 0 used; test run 1 calls, 87 saved, 0 used

Control, the existing cut made harder (option `tool_output_chars`, today 6,000; no stub, no new tool; ARITHMETIC):

| tool_output_chars | results cut | new prefill saved | of result prefill | of all evaluated prefill |
|---:|---:|---:|---:|---:|
| 3,000 | 390 | 204,434 | 20.6 % | 9.9 % |
| 1,500 | 669 | 438,996 | 44.3 % | 21.3 % |

Examples of hidden text used by a later command (lowest threshold replayed, all tools):

- custom-memory-heap-crash: `cat /build/patches/locale_classes.tcc.patch; echo "==============="; cat /build/` -> `__attribute__` used 2 turn(s) later
- fix-ocaml-gc: `list_dir` -> `ocaml/runtime/caml/shared_heap.h` used 5 turn(s) later
- fix-ocaml-gc: `read_file` -> `caml_sweep` used 3 turn(s) later
- fix-ocaml-gc: `read_file` -> `pool_finalise` used 1 turn(s) later
- mailman: `cat /etc/mailman3/mailman.cfg; echo "=== MAIN.CF ==="; cat /etc/postfix/main.cf` -> `var/lib/mailman3` used 1 turn(s) later
- rstan-to-pystan: `read_file` -> `adapt_delta` used 16 turn(s) later

Turns that only looked something up in memory today (mem_read / mem_search): 44, median generated tokens 158 (all turns: 283).

Measured totals of these sessions: evaluated prompt tokens 2,062,539, generated 702,883, pf_tool 919,837, pf_mem 71,413, compact_evaluated 1,018,938 in 199 rebuilds (67 by stall), GPU busy 8877 s.
