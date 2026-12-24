# History rewrite of 2026-12-25

Benchmark verifier output (`verifier/`: `test-stdout.txt`, `ctrf.json`, `reward.txt`), per-trial Harbor directories
and agent session traces had been committed by mistake under `results/muse-int/` and `results/muse_glimmer/tb_pilot/`.
They were removed from the whole history of four branches and two tags with `git filter-repo`; nothing else was
touched. No content of those files was used for development, analysis or optimisation.

| ref | before | after |
|---|---|---|
| `main` | `5659441` | `5a1083a` |
| `muse` | `9ec4127` | `ec48bab` |
| `muse-int` | `3ac010c` | `3e76720` |
| `muse-sched` | `f17a8c8` | `53dd409` |
| tag `muse-default-20261225` | `e41af9e` | `4c77083` |
| tag `muse-int-verified-1` | `aa8e0df` | `0841982` |

All other branches and tags are unchanged. Commit counts per branch are unchanged (commits that only added removed
files are kept as empty commits). For each rewritten ref the new tree equals the old tree minus the removed paths.

Removed path rules:

- `verifier/` directories, `test-stdout.txt`, `ctrf.json` anywhere;
- under `results/muse-int/` and `results/muse_glimmer/tb_pilot/`: `agent/housho_session.json`,
  `serve/sN/session.json`, `memory/segments.log`, and every per-trial directory `harbor/<task>__<id>/`.

Kept: run summaries, trial tables, token ledgers (numeric fields only), telemetry, time budgets, launcher and server
logs.

Commit hashes quoted in documents were updated to the rewritten history. Files under `results/` that record the
commit a binary was built from (`binary.txt`, `command.txt`) are raw records and still show the hashes from before the
rewrite; the first 70 commits of the affected range changed hash.

Prevention: `scripts/check_tracked_results.sh` (pre-commit hook in `scripts/hooks/`, enabled with
`scripts/install_hooks.sh`) and the CI workflow `.github/workflows/tracked-results.yml`, which scans the tree and the
history of every push.

A rewrite does not remove the old commits from the hosting service: they stay reachable by hash until the service
garbage-collects them, and any fork or clone made before the rewrite still has them.
