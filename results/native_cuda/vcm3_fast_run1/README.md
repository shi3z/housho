# VCM3 + kernel switches integration check, run 1 (2026-12-24, binary of branch vcm3-speed 234e117)

Measured, one run. 32 state seats against a reference without seats; identity = token ids and logit hashes per agent turn.

| configuration | 64 agents | 128 agents | 256 agents | transfer modes (384 sequences) | KV + state eviction (192 turns) |
|---|---|---|---|---|---|
| default (no switch) | 256/256 identical | 512/512 | 1,024/1,024 | all identical | identical |
| all kernel switches | 256/256 | 512/512 | 1,024/1,024 | all identical | identical |
| all switches + HOUSHO_GRAPH=1 | **256 of 256 differ** (stopped there) | not run | not run | not run | not run |

tok/s (reference -> seats; includes the test's full-logits readback, not a server figure): default 176.1 -> 189.9, 173.1 -> 168.2,
167.9 -> 148.9; all switches 202.2 -> 193.9, 182.1 -> 174.2, 175.8 -> 168.9. Every file of "all" equals "default" (cross_config.txt).

**Failure, cause not identified:** with the step-graph switch the *reference* run (waves of 32 agents, no seats) produced token
sequences that differ from the default configuration from the first turn on, while the seats run with the graph equals the default
configuration. So the graph path is wrong in at least one scheduling pattern. Before this run the pre-checks with the graph on
passed (share check 8 steps identical, NaN stress), and the profile binary had given identical tokens in 7 cases. HOUSHO_GRAPH stays
off by default and must not be used for measurements until the cause is found. Raw files are kept unchanged in graph/.
