#!/bin/bash
# docs/tool-dedup-study.md section 7: run muse_outref_A1 (output by reference off). Order: 10, 11, 12, 13; 14 only after the rule was evaluated on the two pairs.
exec "$(dirname "$0")/outref_run.sh" muse_outref_A1 ''
