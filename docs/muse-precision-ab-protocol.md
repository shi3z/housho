# Precision A/B on real agents: protocol (registered 2026-12-25 13:55, before any run; NOT queued yet)

Background (branch `muse-prec`, `docs/muse-precision-study.md` there): the default numerical path (Tensor-Core
linears with float16 activations, FP16 K/V) fails the fixed logit limits on four new long prompts (worst: an agent
transcript of 4,200 tokens, top-1 99.38 %, 12 argmax flips at reference margins >= 0.05, sampled token equal 97.32 %
with identical random numbers). A float32-grade arm (`HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_F32=1
HOUSHO_MUSE_ATTN=tc`, all default off) passes on all six prompts and costs 1.8-2.4 x step time and 2 x K/V memory.

Numerical accuracy, speed and problem solving are three separate axes. This A/B measures only the third: does the
default's numerical noise change TASK SUCCESS of real agents? It does not re-measure accuracy or step time.

Note on reference B: `tools/torch_ref.py` computes the RoPE angles in float32 and is itself wrong by up to 0.32
logit on long prompts against float64. Reference-B maxima below about 0.4 on long prompts are not to be cited as
engine error (this applies to the long-prompt rows of `docs/muse-glimmer-status.md` section 3 as well).

## Arms

- A (default): the server as it is, no precision switch.
- B (fix): the same binary with the environment the `muse-prec` agent confirms (expected:
  `HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_KV_F32=1 HOUSHO_MUSE_ATTN=tc`) and the K/V pool setting it gives (the pool
  holds half as many positions per GiB in arm B; the pool is sized so that BOTH arms hold the same number of
  positions, or, if that is not possible, the difference is stated and the K/V-full / deferral counters reported).

Not queued until that agent confirms the fix arm's invariance checks and gives the exact environment and pool
setting. The binary, its hash and the confirmed environment are recorded here before the first run.

## Fixed conditions (both arms)

8 pilot tasks x 1 attempt, 8 concurrent agents, official task definitions, limits and verifiers unchanged (hidden
tests never shown to the agent), the same wall-clock limit per task, official sampling (1.0 / 0.95 / 64), default
reasoning strength, context budget 48,000, ring on (default), `HOUSHO_PREFIX_WAIT=1`, batch 1,024, the same binary.
Order A B B A (A1 B1 B2 A2), one run per GPU slot, each started only at <= 68 C; temperature and clock recorded at
the start and the end, host load every 30 s, `/v1/stats` every 30 s.

## Reported per run and per arm (2 runs each)

solved (of 8; per arm of 16), solved per GPU-hour (solved / wall-clock hours of the run on the one GPU), generated
tokens / wall second (generated only; never a logical rate), agent timeouts, server errors, K/V full or deferral
counts, mean decode step time (to confirm the arm really ran its numerical path).

## What this can and cannot show (stated in advance)

8 tasks x 2 runs per arm: 16 trials per arm. The run-to-run spread of the same arm on this subset has been 1-2 tasks
of 8. A difference of 1-3 solved of 16 between the arms is NOT evidence in either direction; only a very large
difference (roughly >= 6 of 16, i.e. outside what A1 vs A2 and B1 vs B2 differ by) would be read as an effect, and
even that as a reason for a larger run, not as a verdict. Because arm B is 1.8-2.4 x slower per step, it will hit
more wall-clock timeouts: timeouts are reported separately so that "failed by time" is not read as "failed by
numerics". The result is a DEVELOPMENT measurement, not an official score and not a verdict on the default.

Generator (writes the four slot scripts, does not queue them): `scripts/gpu_slot/int/gen_precision_ab.sh`.
