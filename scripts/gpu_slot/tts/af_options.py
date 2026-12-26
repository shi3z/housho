#!/usr/bin/env python3
"""Session options of the Adaptive Fork arms (docs/test-time-scaling-protocol.md, addendum 3a), on top of the task
set's options:  af_options.py <options JSON or empty> <arm: C | D> <T*> [extra JSON, plumbing checks only]"""
import json, os, sys
o = json.loads(sys.argv[1] or "{}"); arm, tstar = sys.argv[2], int(sys.argv[3]); extra = json.loads(sys.argv[4] or "{}") if len(sys.argv) > 4 else {}
o.update(btf=True, adaptive_fork=True, thought_branches=3, btf_branches=3, branch_isolation=True, branch_adopt_state=True, btf_share=0.5, btf_rung_tokens=2000, btf_eval="rule",
         btf_task_tokens=tstar, af_net_shared=True, af_same_error=3, af_fail_streak=5, af_stall=8, af_max_forks=2, af_gap_turns=6, af_marker=True)
# addendum 3b: under the wall and GPU budgets all forks of a trial together may generate T* (share 1.0 of btf_task_tokens);
# under the token budget the session's grant T* bounds lead and forks together and the forks' share of it stays 0.5
if os.environ.get("AF_MODE", "wall") != "token": o.update(btf_share=1.0)
if arm == "D": o.update(af_verify=1, af_verify_tokens=5000)
if arm == "C2": o.update(af_same_error=2, af_fail_streak=3, af_stall=6)      # addendum 3c
o.update(extra)
print(json.dumps(o, separators=(",", ":")))
