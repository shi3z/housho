#!/bin/bash
# muse-sched GPU slot: trace replay s256a_default (scripts/gpu_slot/sched/README.md). At most 18 minutes after the cool-down.
exec "$(dirname "$0")/run_replay.sh" s256a_default
