#!/usr/bin/env bash
# Fails if benchmark verifier output, per-trial Harbor directories or session traces are tracked or staged.
# Used by scripts/hooks/pre-commit and by CI (.github/workflows/tracked-results.yml).
# With --history it also scans every path of every commit reachable from the given revisions (default: HEAD).
set -u
R='(^|/)verifier/|(^|/)(test-stdout\.txt|ctrf\.json)$|^results/.*(/agent/housho_session\.json|/harbor/[^/]+__[A-Za-z0-9]+/)|^results/(muse-int|muse_glimmer/tb_pilot|official_benchmarks|coop)/.*(/serve/s[0-9]+/session\.json|/memory/segments\.log)$'
cd "$(git rev-parse --show-toplevel)" || exit 2
bad=$( { git ls-files; git diff --cached --name-only --diff-filter=ACMR; } | sort -u | grep -E "$R" || true)
if [ "${1:-}" = "--history" ]; then
  shift
  bad="$bad
$(git log -m --format= --name-only "${@:-HEAD}" | sort -u | grep -E "$R" || true)"
fi
bad=$(printf '%s\n' "$bad" | sed '/^$/d' | sort -u)
if [ -n "$bad" ]; then
  echo "ERROR: forbidden benchmark output is tracked ($(printf '%s\n' "$bad" | wc -l) paths), e.g.:" >&2
  printf '%s\n' "$bad" | head -10 >&2
  echo "Verifier output, per-trial Harbor directories and session traces must never be committed." >&2
  exit 1
fi
echo "check_tracked_results: ok"
