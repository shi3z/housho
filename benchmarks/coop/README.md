# benchmarks/coop: cooperative multi-agent workload

Measures what an engine gains when several agents work on the SAME repository and need the same material:
INDEPENDENT START against PRELOAD AND FORK (and automatic prefix sharing). It is not a Terminal-Bench measurement
and uses no benchmark task: the material is a public repository at a pinned commit. Protocol, scoring and cells:
`PROTOCOL.md` (registered before the first GPU run).

    python3 benchmarks/coop/make_material.py /path/to/llama.cpp benchmarks/coop/data     # material + 64 assignments
    cmake --build build --target coop_bench coop_bench_mock
    build/coop_bench <model.gguf> --material benchmarks/coop/data/material.txt \
        --assignments benchmarks/coop/data/assignments.json \
        --cells fork:8192:32,independent:8192:32,auto:8192:32 --out-dir <dir outside tracked paths>
    python3 benchmarks/coop/summarize.py <dir> > results/coop/summary.csv

`coop_bench_mock` runs the same driver on the scripted engine (function check on a CPU; no numbers).
A cell prints one `COOP` line and writes one JSON file with the per-worker answers; only the summary table is
committed (`results/coop/`), the per-worker files stay outside tracked paths.

| file | |
|---|---|
| `make_material.py` | builds `data/material.txt`, `data/assignments.json`, `data/SOURCE` from the pinned commit |
| `coop_bench.cpp` | the driver: arms `independent`, `fork`, `auto`; one model load, one scheduler per cell |
| `summarize.py` | per-cell JSON files -> one CSV |
| `PROTOCOL.md` | the registered protocol |
