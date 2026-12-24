#!/bin/bash
# Fails if a Harbor verifier path, a Harbor trial directory of results/muse-int, or a session trace is tracked by git.
# Run before every commit that touches results/ (job directories are written inside the repository by the launcher).
cd "$(dirname "$0")/.." || exit 2
bad=$(git ls-files | grep -iE "verifier|results/muse-int/.*/harbor/|results/muse-int/.*/serve/s[0-9]+/|results/muse-int/.*/experience/|agent/housho_session\.json|test-stdout|ctrf\.json")
if [ -n "$bad" ]; then echo "TRACKED FILES THAT MUST NOT BE IN GIT:"; echo "$bad" | head -20; echo "($(echo "$bad" | wc -l) files)"; exit 1; fi
echo "no verifier output, trial directory or session trace is tracked"
