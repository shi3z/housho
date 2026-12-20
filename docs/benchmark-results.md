# Benchmark results

Official benchmarks only; method and conditions are in [benchmark-methodology.md](benchmark-methodology.md).
Everything here is measured. What has not been run is listed as not run.

Model: Qwen3.8 Flash Next, GGUF UD-IQ4_XS, unmodified. Engine: HOUSHO native CUDA. One A100 80GB.
Harness: Harbor 0.30.0, Docker environment, official task definitions, limits and verifiers unchanged.

## Terminal-Bench 4.1.0

**No score yet.** A score will be reported over all 66 tasks (the three tasks that need their own GPU counted as
unsolved) and separately over the 63 tasks that can run here, with three attempts per task.

| Run | Mode | Tasks × attempts | Solved | Valid as a measurement | Record |
|---|---|---|---|---|---|
| smoke 1 | D | 5 × 1 | 0 | **no**: four sessions lost to the output-limit defect, one ended by the operator | [README](../results/official_benchmarks/terminal_bench/tb41_smoke_D_n5_k1/README.md) |

Smoke tasks (fixed before any run): `bun-sourcemap-leak`, `ks-solver-cpp`, `layout-config-recreation`,
`takens-embedding-lean`, `wdm-design`.

## Not run

SWE-bench Verified, SWE-Atlas-QnA-AA, Terminal-Bench-Science 0.1.

## Not evaluated

FrontierCode-AA 2.0 (tasks private) and Vals Code Migration v1.1 (hidden tests private; six sample prompts are
public). Similar tasks are not reported in their place.
