Accuracy against the f64 reference: worst prompt of 6 (mean over prompts in brackets). Speed: ms per whole step at a 2,048 prefix. Capacity: sequences in a 61.57 GiB pool (arithmetic).

| configuration | prompts | mean abs dlogit | max | RMS | top-1 % (flips at margin >= 0.05) | KL mean / max | JS mean | TV mean / max | sampling TV mean / max | hidden all / worst | limits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| default: float16 products, float16 K/V | 6 | 0.01690 (0.00943) | 3.568 (2.047) | 0.0810 | 99.40 (16) | 1.1e-03 / 1.2e+00 | 2.4e-04 | 4.7e-03 / 5.6e-01 | 4.8e-03 / 5.8e-01 | 2.1e-02 / 6.2e-01 | FAIL: mean, max, top-1, hidden |
| scalar FP32 products + float32 K/V rows (diagnosis arm, no ring) | 6 | 0.00008 (0.00004) | 0.082 (0.028) | 0.0007 | 100.00 (0) | 2.5e-08 / 4.6e-05 | 6.3e-09 | 1.9e-05 / 3.9e-03 | 1.9e-05 / 6.6e-03 | 2.5e-04 / 1.2e-02 | pass |
| high-precision arm: split products, two K/V planes, all layers | 6 | 0.00012 (0.00006) | 0.089 (0.031) | 0.0012 | 100.00 (0) | 3.4e-08 / 9.6e-05 | 8.5e-09 | 3.1e-05 / 6.3e-03 | 3.5e-05 / 7.6e-03 | 2.6e-04 / 1.0e-02 | pass |
| split products + two K/V planes in layers 0..15 | 6 | 0.01048 (0.00490) | 2.786 (1.476) | 0.0629 | 99.71 (6) | 7.2e-04 / 1.1e+00 | 1.5e-04 | 2.9e-03 / 5.2e-01 | 3.0e-03 / 5.4e-01 | 1.7e-02 / 6.0e-01 | FAIL: max, top-1, hidden |
| split products + two K/V planes in layers 0..19 | 6 | 0.00343 (0.00253) | 1.679 (0.520) | 0.0271 | 99.83 (0) | 1.5e-05 / 1.8e-02 | 3.7e-06 | 8.3e-04 / 5.7e-02 | 8.7e-04 / 5.9e-02 | 8.3e-03 / 4.0e-01 | FAIL: max, hidden |
| split products + two K/V planes in layers 0..23 | 6 | 0.00220 (0.00185) | 0.697 (0.292) | 0.0066 | 99.84 (0) | 4.4e-06 / 4.0e-03 | 1.1e-06 | 5.1e-04 / 3.3e-02 | 5.3e-04 / 4.3e-02 | 2.0e-03 / 9.7e-02 | FAIL: max |
| split products + two K/V planes in layers 0..27 | 6 | 0.00177 (0.00161) | 0.178 (0.092) | 0.0028 | 99.93 (0) | 1.2e-06 / 5.1e-04 | 3.1e-07 | 3.8e-04 / 1.0e-02 | 4.0e-04 / 4.1e-02 | 7.2e-04 / 1.6e-02 | pass |
| split products + two K/V planes in layers 0..31 | 6 | 0.00165 (0.00143) | 0.089 (0.047) | 0.0023 | 99.84 (0) | 6.7e-07 / 9.5e-05 | 1.7e-07 | 3.1e-04 / 5.6e-03 | 3.4e-04 / 3.7e-02 | 5.1e-04 / 1.4e-02 | pass |
| split products in 0..23; two K/V planes in its sliding layers, int16 K/V elsewhere | 6 | 0.00193 (0.00160) | 0.834 (0.223) | 0.0087 | 99.93 (0) | 3.5e-06 / 1.6e-03 | 8.7e-07 | 4.4e-04 / 2.2e-02 | 4.6e-04 / 4.3e-02 | 2.9e-03 / 1.3e-01 | FAIL: max |
| split products in 0..31; two K/V planes in its sliding layers, int16 K/V elsewhere | 5 | 0.00147 (0.00135) | 0.873 (0.268) | 0.0091 | 99.95 (0) | 1.0e-06 / 1.2e-03 | 2.5e-07 | 3.0e-04 / 1.4e-02 | 3.1e-04 / 3.7e-02 | 3.2e-03 / 1.4e-01 | FAIL: max, hidden |
| split products in all layers, int16 K/V | 6 | 0.00235 (0.00110) | 3.283 (0.795) | 0.0284 | 99.93 (0) | 7.3e-06 / 5.0e-03 | 1.8e-06 | 4.4e-04 / 4.0e-02 | 4.6e-04 / 4.7e-02 | 9.3e-03 / 4.3e-01 | FAIL: max, hidden |
| split products in 0..23, int16 K/V in all layers | 6 | 0.00324 (0.00212) | 3.285 (0.801) | 0.0287 | 99.84 (0) | 9.1e-06 / 5.2e-03 | 2.3e-06 | 6.3e-04 / 4.3e-02 | 6.5e-04 / 4.8e-02 | 9.4e-03 / 4.4e-01 | FAIL: max, hidden |
| split products in 0..31, int16 K/V in all layers | 6 | 0.00302 (0.00187) | 3.284 (0.797) | 0.0285 | 99.90 (0) | 7.6e-06 / 4.9e-03 | 1.9e-06 | 5.5e-04 / 4.0e-02 | 5.7e-04 / 4.7e-02 | 9.3e-03 / 4.3e-01 | FAIL: max, hidden |
| int16 K/V only (default products) | 6 | 0.01226 (0.00599) | 3.092 (1.949) | 0.0576 | 99.57 (8) | 6.3e-04 / 7.7e-01 | 1.5e-04 | 3.4e-03 / 3.9e-01 | 3.5e-03 / 4.1e-01 | 1.8e-02 / 6.1e-01 | FAIL: max, top-1, hidden |
| int8 low-term products + two K/V planes in layers 0..23 | 6 | 0.00240 (0.00192) | 0.359 (0.160) | 0.0052 | 99.93 (1) | 5.4e-06 / 4.7e-03 | 1.4e-06 | 5.6e-04 / 4.2e-02 | 5.9e-04 / 4.6e-02 | 1.5e-03 / 4.0e-02 | FAIL: top-1 |
| int8 low-term products + two K/V planes in layers 0..27 | 6 | 0.00179 (0.00163) | 0.611 (0.169) | 0.0073 | 99.88 (0) | 1.7e-06 / 1.2e-03 | 4.3e-07 | 4.0e-04 / 2.0e-02 | 4.2e-04 / 2.3e-02 | 2.0e-03 / 9.9e-02 | FAIL: max |
| int8 low-term products + two K/V planes in all layers | 6 | 0.00030 (0.00014) | 0.380 (0.115) | 0.0039 | 100.00 (0) | 4.3e-07 / 8.9e-04 | 1.1e-07 | 7.9e-05 / 1.7e-02 | 8.8e-05 / 1.5e-02 | 1.3e-03 / 6.5e-02 | pass |
| int8 low-term products + float16+int8 K/V in layers 0..27 | 6 | 0.00181 (0.00165) | 1.436 (0.298) | 0.0217 | 99.96 (0) | 1.9e-06 / 2.4e-03 | 4.6e-07 | 4.0e-04 / 2.3e-02 | 4.2e-04 / 4.1e-02 | 7.2e-03 / 3.8e-01 | FAIL: max, hidden |
| int8 low-term products + float16+int8 K/V in layers 0..31 | 6 | 0.00163 (0.00147) | 1.193 (0.239) | 0.0182 | 99.96 (0) | 1.2e-06 / 2.1e-03 | 3.1e-07 | 3.4e-04 / 2.2e-02 | 3.7e-04 / 4.3e-02 | 6.4e-03 / 3.3e-01 | FAIL: max, hidden |
| split products + float16+int8 K/V in layers 0..27 | 6 | 0.00181 (0.00161) | 0.091 (0.049) | 0.0030 | 99.90 (0) | 1.8e-06 / 9.5e-04 | 4.6e-07 | 4.0e-04 / 1.9e-02 | 4.5e-04 / 4.5e-02 | 8.5e-04 / 2.0e-02 | pass |
| split products + float16+int8 K/V in layers 0..27, global residuals for the last 2,048 positions (study switch; capacity if stored in the ring) | 6 | 0.00230 (0.00187) | 1.987 (0.581) | 0.0275 | 99.88 (0) | 9.6e-06 / 1.8e-02 | 2.4e-06 | 5.3e-04 / 6.9e-02 | 5.6e-04 / 6.5e-02 | 7.9e-03 / 4.1e-01 | FAIL: max, hidden |
| int8 low-term products + float16+int8 K/V in layers 0..27, global residuals for the last 2,048 positions (study switch; capacity if stored in the ring) | 6 | 0.00238 (0.00189) | 1.822 (0.578) | 0.0266 | 99.93 (0) | 1.2e-05 / 3.1e-02 | 2.9e-06 | 5.4e-04 / 7.7e-02 | 5.8e-04 / 6.9e-02 | 7.8e-03 / 4.1e-01 | FAIL: max, hidden |
| split products + float16 + 6-bit residual K/V in layers 0..27 (study switch; capacity if packed) | 6 | 0.00193 (0.00170) | 0.758 (0.198) | 0.0078 | 99.84 (0) | 2.2e-06 / 8.5e-04 | 5.6e-07 | 4.4e-04 / 1.7e-02 | 4.6e-04 / 4.3e-02 | 2.4e-03 / 1.1e-01 | FAIL: max |

| configuration | decode ms, 1 / 8 / 32 / 64 rows | decode tok/s, 1 / 64 rows | 1,024-row chunk ms (tok/s) | decode speed vs default, 1 / 8 / 32 / 64 rows | chunk speed vs default | worst cell | K/V bytes per position | sequences at 8K / 32K / 64K | capacity vs default: worst |
|---|---|---|---|---|---|---|---|---|---|
| default: float16 products, float16 K/V | 27.6 / 30.9 / 58.9 / 71.0 | 36 / 901 | 764 (1341) | 100 / 100 / 100 / 100 % | 100 % | 100 % | 53,248 | 341 / 127 / 69 | 100 % |
| high-precision arm: split products, two K/V planes, all layers | 31.8 / 40.7 / 64.0 / 103.6 | 31 / 618 | 1160 (883) | 87 / 76 / 92 / 69 % | 66 % | 66 % | 106,496 | 170 / 63 / 34 | 49 % |
| split products + two K/V planes in layers 0..15 | 28.9 / 34.0 / 60.8 / 82.1 | 35 / 779 | 884 (1158) | 94 / 89 / 96 / 86 % | 86 % | 86 % | 69,632 | 261 / 97 / 52 | 75 % |
| split products + two K/V planes in layers 0..19 | 29.2 / 34.7 / 60.9 / 84.3 | 34 / 759 | 916 (1118) | 93 / 88 / 96 / 84 % | 83 % | 83 % | 73,728 | 246 / 91 / 49 | 71 % |
| split products + two K/V planes in layers 0..23 | 29.5 / 35.5 / 61.3 / 87.3 | 34 / 733 | 952 (1076) | 92 / 86 / 96 / 81 % | 80 % | 80 % | 77,824 | 233 / 86 / 47 | 68 % |
| split products + two K/V planes in layers 0..27 | 29.8 / 36.1 / 61.5 / 89.3 | 34 / 717 | 981 (1044) | 91 / 85 / 95 / 79 % | 78 % | 78 % | 81,920 | 222 / 82 / 44 | 64 % |
| split products + two K/V planes in layers 0..31 | 30.1 / 37.0 / 61.8 / 91.1 | 33 / 702 | 1006 (1018) | 90 / 82 / 95 / 77 % | 76 % | 76 % | 86,016 | 211 / 78 / 42 | 61 % |
| split products in 0..23; two K/V planes in its sliding layers, int16 K/V elsewhere | 33.8 / 36.0 / 61.6 / - | 30 / - | 990 (1034) | 81 / 85 / 95 / - % | 77 % | 77 % | 72,240 | 282 / 117 / 65 | 83 % |
| split products in 0..31; two K/V planes in its sliding layers, int16 K/V elsewhere | 31.3 / 37.3 / 62.3 / 93.0 | 32 / 688 | 1046 (979) | 87 / 82 / 94 / 76 % | 73 % | 73 % | 78,432 | 267 / 114 / 65 | 78 % |
| split products in all layers, int16 K/V | 32.6 / 41.2 / 68.0 / 109.9 | 31 / 582 | 1274 (804) | 83 / 74 / 86 / 64 % | 60 % | 60 % | 53,664 | 339 / 126 / 68 | 99 % |
| split products in 0..23, int16 K/V in all layers | 31.3 / 36.3 / 63.2 / 90.9 | 32 / 704 | 1022 (1002) | 87 / 84 / 93 / 78 % | 75 % | 75 % | 53,664 | 339 / 126 / 68 | 99 % |
| int16 K/V only (default products) | 29.7 / 31.1 / 58.3 / 73.7 | 34 / 869 | 804 (1274) | 92 / 98 / 101 / 96 % | 95 % | 92 % | 53,664 | 339 / 126 / 68 | 99 % |
| int8 low-term products + two K/V planes in layers 0..23 | 32.8 / 36.9 / 68.1 / 79.9 | 30 / 801 | 899 (1139) | 83 / 83 / 86 / 89 % | 85 % | 83 % | 77,824 | 233 / 86 / 47 | 68 % |
| int8 low-term products + two K/V planes in layers 0..27 | 33.6 / 37.9 / 69.7 / 81.1 | 30 / 789 | 923 (1109) | 81 / 81 / 84 / 87 % | 83 % | 81 % | 81,920 | 222 / 82 / 44 | 64 % |
| int8 low-term products + two K/V planes in all layers | 38.7 / 43.4 / 78.3 / 88.5 | 26 / 723 | 1046 (979) | 70 / 70 / 75 / 80 % | 73 % | 70 % | 106,496 | 170 / 63 / 34 | 49 % |
| int8 low-term products + float16+int8 K/V in layers 0..27 | 34.6 / 38.8 / 71.4 / 85.2 | 29 / 751 | 965 (1061) | 79 / 78 / 82 / 84 % | 80 % | 78 % | 69,144 | 261 / 96 / 52 | 75 % |
| split products + float16+int8 K/V in layers 0..27 | 30.8 / 37.2 / 63.8 / 93.0 | 32 / 688 | 1032 (992) | 88 / 82 / 92 / 77 % | 75 % | 75 % | 69,144 | 261 / 96 / 52 | 75 % |

Speed under load (from the slot logs named; hot card):

| measurement | default | configuration | value | % of the default | source |
|---|---|---|---|---|---|
| sustained decode, 32 sequences, 90 s runs in the order C D C D, 83-84 C, 1,110-1,245 MHz at the end of a run (tok/s) | 453.0, 446.0 | j3_28 | 413.2, 402.2 | 91 | slot 859, results/muse-prec/859_prec_sustain_c3.sh.log |
| sustained decode, 32 sequences, 90 s, last 30 s window, 83-84 C; start temperatures unequal (tok/s) | 463 | high | 385 | 83 | slot 843 |
| sustained decode, as the row above (tok/s) | 463 | mix24 | 417 | 90 | slot 843 |
| trace_replay, 4 agent sessions x 6 turns, 24,641 prompt + 6,770 generated tokens, order D C D, 83-84 C (wall s) | 136.1, 139.3 | j3_28 | 158.8 | 87 | slot 860, results/muse-prec/860_prec_replay_speed.sh.log |
