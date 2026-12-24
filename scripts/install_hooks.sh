#!/usr/bin/env bash
# Enables the versioned hooks for this clone and all of its worktrees.
set -eu
git -C "$(dirname "$0")/.." config core.hooksPath scripts/hooks
echo "core.hooksPath = scripts/hooks"
