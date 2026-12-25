# Cooperative multi-agent workload: protocol (registered 2026-12-25, before any GPU run of it;
# revised 2026-12-25 09:20, still before any GPU run: private context per worker added on the owner's direction)

**What this is.** Throughput of COOPERATIVE multi-agent work: N workers on ONE repository, each with a different
assignment, all needing the same common material. It is a separate family from the Terminal-Bench runs, which measure
throughput on INDEPENDENT tasks (every trial another task in its own container, nothing to share but the system
prompt). The two families are never mixed in one table.

**Material.** Public repository llama.cpp (https://github.com/ggml-org/llama.cpp, MIT), commit
`15dd768f9eafca0a24d9e2e063876d8034019a57`, read with `git show` from the read-only copy on this machine
(`make_material.py`; file hashes in `data/SOURCE`). Not a benchmark task, not an evaluation repository, no secrets,
nothing from any benchmark task set, no experience archive. `material.txt`: repository structure, an index of the
public C API (one declaration per line, 237 functions), README.md, AGENTS.md, include/llama.h, include/llama-cpp.h,
docs/build.md, common/common.h. The common context of length L is the system turn + the first L tokens of that
material, so a longer common context is the shorter one plus more material.

**Assignments.** 64, fixed in `data/assignments.json`, each about a different function among the first 64 of the
index (inside every common context; the driver refuses to run otherwise): "reply with exactly one line: the
declaration of `f` as it stands in the index". Worker k of every cell gets assignment k.

**Private context (suffix after the fork).** Besides the common part every worker has P tokens of its own before
its assignment: short 128, medium 512, long 2,048 tokens ("private notes": an excerpt of the same repository's
material from behind every common context, token 33,000 on, a different excerpt for every worker; excerpts overlap
when P is long). Nobody shares them. The assignment (about 60 tokens) and the generated part follow.

**Scoring (mechanical, fixed here).** A worker succeeds if it ends its turn within 1,024 generated tokens and its
user-visible answer, all whitespace removed, contains the expected declaration (return type, name, parameter list),
all whitespace removed. Nothing else counts; the scoring is not changed after a run. "Completed" = ended its turn.

**Arms** (`coop_bench.cpp`; the same system turn, the same L material tokens, the same assignment text):
* `independent` - INDEPENDENT START: every worker starts alone with its assignment and brings the material into its
  own context after it (what a worker does that fetches the files itself). Nothing can be shared.
* `fork` - PRELOAD AND FORK: a parent context evaluates the common part once; each worker is a fork of the parent
  (existing mechanism: `Scheduler::create(parent)`, page tables only, copy on write) and gets its assignment.
* `auto` - no parent: every worker submits common part + assignment at once and declares the common part as its
  prefix (existing mechanism: prefix snapshot + `HOUSHO_PREFIX_WAIT=1`).
The assignment and the private notes stand before the material in `independent` and after it in the other two: that difference belongs
to the approaches and is part of what the success count compares.

**Settings.** Muse Glimmer 1.5 30B Q4_K, native engine of `muse-int` (binary sha256 per run), ring on, pool 48 GiB,
official sampling (1.0 / 0.95 / 64), the template's default reasoning strength, seed (k + 1) x 7919 for worker k in
every arm, at most 1,024 generated tokens, prefill chunk 1,024, `HOUSHO_DUP_CENSUS=1` (counters only). One run per
cell. Cells of one script run back to back on a hot GPU (sustained load; temperature and clock printed).

**Cells** (L = 2K, 8K, 16K, 32K = 2,048 / 8,192 / 16,384 / 32,768 common tokens; N workers; P private tokens).
* Agent count, short private context (P = 128), N = 8, 32, 64: `fork` and `auto` all 12 cells; `independent`
  2K x {8, 32, 64}, 8K x {8, 32, 64}, 16K x {8, 32}, 32K x 8.
* Private-context length at N = 32, P = 512 and 2,048: `fork` at all four L; `independent` at 2K and 8K.
* Not run, for GPU time only (0.5 M to 2.2 M prompt rows = 12 to 70 minutes of prefill each): `independent`
  16K x 64, 32K x 32, 32K x 64 at P = 128, and 16K / 32K x 32 at P = 512 / 2,048; `auto` at P > 128 (its rows equal
  `fork`'s). Their prompt rows are arithmetic (N x prompt length), marked so; no time or success is claimed for them.

**Reported per cell, logical and physical never mixed.** Physical prefill tok/s (rows the GPU evaluated per
second of the cell's wall time); logical prefill tok/s (prompt tokens the workers have in their contexts, shared
ones included, per second); physical decode tok/s (generated tokens per second; logical decode is the same number,
no same-state forward sharing exists); dedup ratio = 1 - physical / logical prompt tokens. Prompt rows evaluated; rows of the common part evaluated beyond once (repeated); time until
all workers started (from the start of the run, the preload included); TTFT p50 / p95 / max; generated tokens/s
over wall; wall seconds per completed assignment and per successful assignment (one process owns the GPU, so wall =
GPU time); completed and success of N; KV in use per pool (global / local), bytes saved by sharing and share ratio
= saved / (in use + saved), sampled while every worker still holds its context; census counters (decoding rows
that share history in the same pass).

**Reading the result.** Preload and fork is judged by success count AND total computation together: fewer rows
with fewer successes is not a gain. With one run per cell at temperature 1.0, a difference of success of less than
about 2 sqrt(N p (1 - p)) workers between arms is within sampling noise and is reported as "no difference shown".
The combination with shared-prefix attention is measured when branch `muse-spa` delivers a validated kernel.
