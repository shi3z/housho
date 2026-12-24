## Call durations relative to load_default_p1 (tasks present in both jobs; category cells need >= 5 calls on both sides; exact pairs: same task and same command text)

| job | common tasks | category | n base / n | p50 base | p50 | ratio p50 | ratio p90 |
|---|---:|---|---:|---:|---:|---:|---:|
| load_default_p8 | 2 | file | 79 / 63 | 0.072 | 0.077 | 1.071 | 1.147 |
| load_default_p8 | 2 | search | 19 / 30 | 0.076 | 0.077 | 1.013 | 0.987 |
| load_default_p8 | 2 | test | 12 / 17 | 22.765 | 6.389 | 0.281 | 0.11 |
| load_default_p8 | 2 | other | 10 / 9 | 0.441 | 0.104 | 0.236 | 0.61 |
| load_default_p8 | 2 | all | 126 / 131 | 0.075 | 0.08 | 1.069 | 0.461 |
| load_default_p16 | 2 | file | 79 / 66 | 0.072 | 0.073 | 1.011 | 1.005 |
| load_default_p16 | 2 | search | 19 / 23 | 0.076 | 0.075 | 0.99 | 0.883 |
| load_default_p16 | 2 | test | 12 / 24 | 22.765 | 18.304 | 0.804 | 0.119 |
| load_default_p16 | 2 | other | 10 / 28 | 0.441 | 0.153 | 0.347 | 0.841 |
| load_default_p16 | 2 | all | 126 / 152 | 0.075 | 0.079 | 1.058 | 3.346 |
| load_default_p32 | 2 | file | 79 / 64 | 0.072 | 0.075 | 1.041 | 1.039 |
| load_default_p32 | 2 | search | 19 / 39 | 0.076 | 0.075 | 0.992 | 0.865 |
| load_default_p32 | 2 | test | 12 / 20 | 22.765 | 16.475 | 0.724 | 0.096 |
| load_default_p32 | 2 | other | 10 / 12 | 0.441 | 0.094 | 0.214 | 0.404 |
| load_default_p32 | 2 | all | 126 / 146 | 0.075 | 0.078 | 1.047 | 0.404 |

| job | per-call overhead base -> job (ESTIMATED) | exact light pairs | ratio p50 (p10..p90) | exact heavy pairs | ratio p50 (p10..p90) | heavy s base -> job |
|---|---|---:|---|---:|---|---|
| load_default_p8 | 0.062 -> 0.067 (1.081) | 10 | 1.079 (0.991..1.169) | 2 | 1.025 (1.014..1.025) | 28.0 -> 28.6 |
| load_default_p16 | 0.062 -> 0.066 (1.065) | 13 | 0.99 (0.887..1.115) | 3 | 1.005 (0.027..1.016) | 34.5 -> 28.5 |
| load_default_p32 | 0.062 -> 0.066 (1.065) | 12 | 1.044 (0.926..1.151) | 2 | 1.022 (1.006..1.022) | 28.0 -> 28.5 |

## Call durations relative to load_default_p8 (tasks present in both jobs; category cells need >= 5 calls on both sides; exact pairs: same task and same command text)

| job | common tasks | category | n base / n | p50 base | p50 | ratio p50 | ratio p90 |
|---|---:|---|---:|---:|---:|---:|---:|
| load_default_p1 | 2 | file | 63 / 79 | 0.077 | 0.072 | 0.933 | 0.872 |
| load_default_p1 | 2 | search | 30 / 19 | 0.077 | 0.076 | 0.987 | 1.013 |
| load_default_p1 | 2 | test | 17 / 12 | 6.389 | 22.765 | 3.563 | 9.073 |
| load_default_p1 | 2 | other | 9 / 10 | 0.104 | 0.441 | 4.234 | 1.64 |
| load_default_p1 | 2 | all | 131 / 126 | 0.08 | 0.075 | 0.936 | 2.169 |
| load_default_p16 | 8 | file | 299 / 585 | 0.073 | 0.073 | 0.99 | 0.885 |
| load_default_p16 | 8 | search | 66 / 107 | 0.077 | 0.078 | 1.01 | 1.296 |
| load_default_p16 | 8 | build | 12 / 18 | 0.412 | 0.753 | 1.826 | 216.446 |
| load_default_p16 | 8 | test | 51 / 88 | 1.487 | 0.242 | 0.163 | 1.106 |
| load_default_p16 | 8 | script | 59 / 75 | 0.097 | 0.106 | 1.092 | 0.78 |
| load_default_p16 | 8 | network | 13 / 27 | 2.708 | 2.656 | 0.981 | 0.837 |
| load_default_p16 | 8 | vm | 6 / 15 | 0.092 | 0.089 | 0.962 | 4.494 |
| load_default_p16 | 8 | sleep | 15 / 11 | 100.069 | 5.137 | 0.051 | 0.045 |
| load_default_p16 | 8 | other | 18 / 42 | 0.083 | 0.105 | 1.261 | 0.953 |
| load_default_p16 | 8 | all | 539 / 968 | 0.079 | 0.076 | 0.958 | 0.413 |
| load_default_p32 | 8 | file | 299 / 757 | 0.073 | 0.073 | 0.996 | 0.894 |
| load_default_p32 | 8 | search | 66 / 174 | 0.077 | 0.075 | 0.974 | 1.267 |
| load_default_p32 | 8 | build | 12 / 28 | 0.412 | 0.761 | 1.846 | 4.379 |
| load_default_p32 | 8 | test | 51 / 71 | 1.487 | 0.221 | 0.149 | 0.882 |
| load_default_p32 | 8 | script | 59 / 66 | 0.097 | 0.145 | 1.497 | 1.168 |
| load_default_p32 | 8 | network | 13 / 48 | 2.708 | 0.5 | 0.185 | 0.865 |
| load_default_p32 | 8 | vm | 6 / 22 | 0.092 | 0.097 | 1.048 | 5.075 |
| load_default_p32 | 8 | sleep | 15 / 10 | 100.069 | 20.709 | 0.207 | 0.498 |
| load_default_p32 | 8 | other | 18 / 37 | 0.083 | 0.084 | 1.01 | 0.893 |
| load_default_p32 | 8 | all | 539 / 1213 | 0.079 | 0.075 | 0.949 | 0.354 |

| job | per-call overhead base -> job (ESTIMATED) | exact light pairs | ratio p50 (p10..p90) | exact heavy pairs | ratio p50 (p10..p90) | heavy s base -> job |
|---|---|---:|---|---:|---|---|
| load_default_p1 | 0.067 -> 0.062 (0.925) | 10 | 0.951 (0.855..1.172) | 2 | 0.986 (0.976..0.986) | 28.6 -> 28.0 |
| load_default_p16 | 0.064 -> 0.066 (1.031) | 68 | 1.01 (0.855..1.135) | 3 | 0.992 (0.992..1.04) | 33.2 -> 33.2 |
| load_default_p32 | 0.064 -> 0.065 (1.016) | 58 | 0.981 (0.861..1.121) | 3 | 0.998 (0.992..1.097) | 33.2 -> 33.6 |

## Call durations relative to load_switches_p1 (tasks present in both jobs; category cells need >= 5 calls on both sides; exact pairs: same task and same command text)

| job | common tasks | category | n base / n | p50 base | p50 | ratio p50 | ratio p90 |
|---|---:|---|---:|---:|---:|---:|---:|
| load_switches_p8 | 2 | file | 48 / 43 | 0.07 | 0.073 | 1.043 | 1.051 |
| load_switches_p8 | 2 | search | 33 / 31 | 0.075 | 0.076 | 1.014 | 1.103 |
| load_switches_p8 | 2 | test | 17 / 14 | 17.482 | 8.995 | 0.515 | 1.289 |
| load_switches_p8 | 2 | other | 10 / 10 | 0.088 | 0.355 | 4.015 | 8.047 |
| load_switches_p8 | 2 | all | 111 / 103 | 0.074 | 0.078 | 1.047 | 1.028 |
| load_switches_p16 | 2 | file | 48 / 72 | 0.07 | 0.074 | 1.046 | 1.093 |
| load_switches_p16 | 2 | search | 33 / 34 | 0.075 | 0.078 | 1.05 | 1.185 |
| load_switches_p16 | 2 | test | 17 / 19 | 17.482 | 21.006 | 1.202 | 1.54 |
| load_switches_p16 | 2 | other | 10 / 16 | 0.088 | 0.154 | 1.743 | 1.011 |
| load_switches_p16 | 2 | all | 111 / 154 | 0.074 | 0.078 | 1.054 | 0.211 |
| load_switches_p32 | 2 | file | 48 / 73 | 0.07 | 0.072 | 1.02 | 0.989 |
| load_switches_p32 | 2 | search | 33 / 24 | 0.075 | 0.074 | 0.992 | 0.986 |
| load_switches_p32 | 2 | test | 17 / 22 | 17.482 | 21.298 | 1.218 | 0.817 |
| load_switches_p32 | 2 | other | 10 / 23 | 0.088 | 0.084 | 0.955 | 1.572 |
| load_switches_p32 | 2 | all | 111 / 151 | 0.074 | 0.076 | 1.015 | 2.981 |

| job | per-call overhead base -> job (ESTIMATED) | exact light pairs | ratio p50 (p10..p90) | exact heavy pairs | ratio p50 (p10..p90) | heavy s base -> job |
|---|---|---:|---|---:|---|---|
| load_switches_p8 | 0.064 -> 0.068 (1.062) | 10 | 1.037 (0.885..1.278) | 2 | 1.028 (1.021..1.028) | 27.9 -> 28.6 |
| load_switches_p16 | 0.064 -> 0.065 (1.016) | 11 | 1.006 (0.89..1.073) | 2 | 1.015 (1.015..1.015) | 27.9 -> 28.4 |
| load_switches_p32 | 0.064 -> 0.067 (1.047) | 12 | 0.977 (0.867..1.042) | 2 | 1.067 (1.032..1.067) | 27.9 -> 29.0 |

## Call durations relative to load_switches_p8 (tasks present in both jobs; category cells need >= 5 calls on both sides; exact pairs: same task and same command text)

| job | common tasks | category | n base / n | p50 base | p50 | ratio p50 | ratio p90 |
|---|---:|---|---:|---:|---:|---:|---:|
| load_switches_p1 | 2 | file | 43 / 48 | 0.073 | 0.07 | 0.959 | 0.952 |
| load_switches_p1 | 2 | search | 31 / 33 | 0.076 | 0.075 | 0.986 | 0.906 |
| load_switches_p1 | 2 | test | 14 / 17 | 8.995 | 17.482 | 1.944 | 0.776 |
| load_switches_p1 | 2 | other | 10 / 10 | 0.355 | 0.088 | 0.249 | 0.124 |
| load_switches_p1 | 2 | all | 103 / 111 | 0.078 | 0.074 | 0.955 | 0.973 |
| load_switches_p16 | 8 | file | 380 / 453 | 0.072 | 0.073 | 1.016 | 1.061 |
| load_switches_p16 | 8 | search | 80 / 115 | 0.079 | 0.078 | 0.987 | 0.658 |
| load_switches_p16 | 8 | build | 13 / 21 | 0.415 | 0.394 | 0.95 | 1.026 |
| load_switches_p16 | 8 | test | 51 / 80 | 0.3 | 0.494 | 1.649 | 1.113 |
| load_switches_p16 | 8 | script | 32 / 55 | 0.118 | 0.105 | 0.89 | 5.502 |
| load_switches_p16 | 8 | network | 10 / 35 | 3.121 | 1.541 | 0.494 | 0.737 |
| load_switches_p16 | 8 | sleep | 9 / 17 | 8.385 | 7.084 | 0.845 | 1.891 |
| load_switches_p16 | 8 | other | 18 / 29 | 0.095 | 0.106 | 1.119 | 0.335 |
| load_switches_p16 | 8 | all | 597 / 817 | 0.075 | 0.078 | 1.043 | 2.013 |
| load_switches_p32 | 8 | file | 380 / 764 | 0.072 | 0.073 | 1.011 | 1.053 |
| load_switches_p32 | 8 | search | 80 / 140 | 0.079 | 0.076 | 0.961 | 0.612 |
| load_switches_p32 | 8 | build | 13 / 26 | 0.415 | 0.744 | 1.792 | 1.06 |
| load_switches_p32 | 8 | test | 51 / 98 | 0.3 | 0.298 | 0.993 | 1.05 |
| load_switches_p32 | 8 | script | 32 / 55 | 0.118 | 0.105 | 0.894 | 0.896 |
| load_switches_p32 | 8 | network | 10 / 59 | 3.121 | 1.659 | 0.532 | 1.2 |
| load_switches_p32 | 8 | sleep | 9 / 17 | 8.385 | 12.745 | 1.52 | 1.419 |
| load_switches_p32 | 8 | other | 18 / 44 | 0.095 | 0.083 | 0.877 | 0.244 |
| load_switches_p32 | 8 | all | 597 / 1231 | 0.075 | 0.076 | 1.01 | 1.792 |

| job | per-call overhead base -> job (ESTIMATED) | exact light pairs | ratio p50 (p10..p90) | exact heavy pairs | ratio p50 (p10..p90) | heavy s base -> job |
|---|---|---:|---|---:|---|---|
| load_switches_p1 | 0.068 -> 0.064 (0.941) | 10 | 0.989 (0.82..1.162) | 2 | 0.979 (0.973..0.979) | 28.6 -> 27.9 |
| load_switches_p16 | 0.065 -> 0.065 (1.0) | 78 | 1.019 (0.874..1.179) | 4 | 0.994 (0.873..1.032) | 39.1 -> 38.3 |
| load_switches_p32 | 0.065 -> 0.065 (1.0) | 76 | 0.98 (0.866..1.108) | 4 | 1.06 (1.01..1.083) | 39.1 -> 40.3 |

