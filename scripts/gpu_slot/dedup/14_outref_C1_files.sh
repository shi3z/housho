#!/bin/bash
# docs/tool-dedup-study.md section 7: run muse_outref_C1 (output by reference ON,"output_ref":true,"output_ref_chars":3000,"output_ref_files":true). Order: 10, 11, 12, 13; 14 only after the rule was evaluated on the two pairs.
exec "$(dirname "$0")/outref_run.sh" muse_outref_C1 ',"output_ref":true,"output_ref_chars":3000,"output_ref_files":true'
