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

## Amendment 1 (2026-12-25 14:05, on the owner's direction, before any run; the text above is kept as registered)

Where this amendment and the text above differ, the amendment holds.

1. **It is a PILOT.** It prepares a decision, it does not make one. The default is not changed by it. The final
   decision waits for accuracy, performance, invariance and task success together.
2. **Arms are a list**, so that a third configuration can be added later under the same conditions: A = default,
   B = fix (float32-grade), C = reserved for the configuration being developed on `muse-prec` (>= 90 % of the fast
   arm's speed and capacity, accuracy near the fix arm). Any arm added later runs the same tasks, seeds, budgets and
   limits, with its binary hash and environment recorded here first; its runs are interleaved with a fresh run of
   arm A on the same seeds if the binary or the host conditions have changed since.
3. **Seeds.** Official sampling (1.0 / 0.95 / 64) with three session seeds, recorded: 1101, 2202, 3303 (session
   option `seed`). One run of 8 tasks per arm and seed: 24 trials per arm. Order by seed: A B, B A, A B (a third arm
   is appended in rotated position). This replaces "A B B A, 2 runs per arm".
4. **Two comparisons, reported in separate tables, never merged:**
   - **(2) Equal wall-clock budget per task**: all trials, the official time limit of each task; a time-out is a
     failure. This is what a user of one GPU experiences; a slower arm pays for its step time here.
   - **(1) Equal generated-token budget per task**: the same `token_budget` (20,000 generated tokens) in every arm.
     Each trial is classified by how it ended: finished by the agent, token budget reached, wall-clock time-out.
     Reported: solved among the trials NOT ended by the wall clock, the number censored by the wall clock per arm,
     and solved within <= 5,000 / 10,000 / 20,000 generated tokens. Under the official time limits a slower arm
     has more censored trials, so this table is conditional and says so. A cleaner version (the same scaled time
     limit in all arms so that only the token budget binds) would change an official limit: it is NOT done unless
     the owner approves it explicitly, and would then be labelled as a non-official limit in every table.
5. **Reading the result.** A small sample that shows no difference is NOT evidence that the arms are equally
   capable. This sentence is printed with every result table of this pilot. 24 trials per arm can only show a very
   large difference; anything else is "not distinguishable at this sample size".
6. **No access to hidden tests**: verifier files are not opened, neither by the agents nor for the analysis; only
   the reward and the run's own accounting are read.
7. **Compatibility every precision arm must keep** (checked under the arm's environment before its first agent run,
   results recorded here): single flight (`prefix_wait_test` GPU cases: prefix evaluated once, replies equal to the
   switch-off run), ring K/V (`muse_kv_ring_check`, strict page table), prefix sharing and snapshots (reuse equals
   uncached evaluation), copy on write and fork (fork-of-fork cell: replies equal to uncached), host tier (evict /
   restore round trip equal). An arm that fails one of them does not enter the A/B.
8. Scheduling: these runs alternate with the precision lane's short diagnostics; each run is its own slot script
   from <= 68 C.

Generator updated accordingly (`gen_precision_ab.sh <bin> <kv A> <kv B> '<fix env>'` writes six scripts, queues none).

## Amendment 2 (2026-12-25 14:55, settings from the `muse-prec` agent, before any run; NOT queued)

Where this amendment and the text above differ, the amendment holds.

- **One binary for all arms**: built from branch `muse-prec` at `bc52af8` or later (the default's bits are unchanged
  there). Before the first agent run the default arm's identity check is run on THAT binary and its result and the
  binary's hash recorded here. The binary differs from the `muse-int` builds: runs of this pilot are NOT compared
  with any earlier real-agent run.
- **Arm A (default)**: none of the precision variables set.
- **Arm B (high precision)**: `HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all`.
  `HOUSHO_MUSE_KV_F32` and `HOUSHO_MUSE_ATTN` are NOT set (this replaces the environment named in the background
  section and in "Arms" above). Ring stays on (default) in both arms.
- **K/V pool**: `HOUSHO_NATIVE_KV_GIB=54` in BOTH arms (not 58: arm B's workspace is about 1.1 GiB larger by
  arithmetic; peak VRAM is unmeasured, so peak VRAM is recorded in every run). K/V bytes per held position are 2 x
  in arm B (a 48K sequence about 1,447 MB against 723 MB); 16 x 48K fits by arithmetic. The same GiB therefore means
  half the positions in arm B: K/V-full and deferral counters are reported per run (as already required).
- **Step-time cost of arm B against the default, measured by `muse-prec` at a 2,048 prefix**: 1.09-1.46 x decode,
  1.52 x on a 1,024-row chunk (this replaces the 1.8-2.4 x of the earlier float32 arm in the expectations above).
- **Verified by `muse-prec` at full depth**: chunk / batch invariance, fork + copy on write + eviction round trip,
  prefill = decode, ring on = off.
- **Still pending on their side (their slot 819)**: single flight / cancel / pause and 4 agent sessions through the
  scheduler. The pilot is NOT queued until they report that 819 passed (amendment 1, item 7). The disk tier forces
  one pool as in the default.
- Generator call once released: `gen_precision_ab.sh <bin dir of the muse-prec build> 54 54
  'HOUSHO_MUSE_TC_SPLIT=all HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO=all'`; each script also records peak
  VRAM (`memory.used` sampled every 30 s).

## Amendment 3 (2026-12-25 17:05, before any run): release, binary, order, stop rule

- Released by the coordinator: the `muse-prec` machinery checks of the high-precision arm passed (their slots 813,
  814, 818, 819, 828: chunk / batch / fork invariance, copy on write, host eviction, prefill = decode, single flight,
  ring, scheduler replay 4 sessions x 6 turns identical with ring on / off). Amendment 2's settings stand.
- Binary: `housho-serve` built from `muse-prec` at `2a84719` (contains `bc52af8`) in a separate worktree of this
  lane; hash recorded in every run's `command.txt` and in the identity check's log.
- Before the first agent run: `3zzb9e3000_int_prec_identity` (greedy chat replies of the default arm of that binary
  against the `muse-int` server on prompts of about 40, 2,300 and 8,500 tokens). If the default arm differs, the
  pilot is not started and the difference is reported.
- NOT covered by the `muse-prec` checks, and all three present in this pilot: runs longer than about 3,500 steps,
  more than 4 concurrent sessions through the scheduler, contexts above 8.7K end to end. Therefore: only the first
  pair (seed 1101: A, then B) is queued; the remaining four runs are queued only after both have been inspected.
  Stop rule: any server error, NaN, "KV cache is full", hang, malformed tool call rate or time-out share in arm B
  outside what arm A shows in the same pair stops the pilot until the cause is known.
- Their sampled peak VRAM of the high-precision arm was 26.3 GiB with a 24 GiB pool, ring on; this pilot records
  its own peak per run (pool 54 GiB in both arms).
- Order in the queue: the pilot's runs are interleaved with repetition 3 of the cooperative repeats (one pilot run
  after every second condition) so that neither block waits for the whole of the other.
- A third arm (C) remains open under amendment 1, item 2.

## Amendment 4 (2026-12-25 19:00; third arm; before any run of arm C or of the second binary)

- **Arm C, "j3_28"**: `HOUSHO_MUSE_TC_SPLIT=all@0-27,head HOUSHO_MUSE_TC_SPLIT_FORM=joined HOUSHO_MUSE_KV_LO8=0-27`,
  `HOUSHO_NATIVE_KV_GIB=54` as the other arms. Measured on `muse-prec`: passes every fixed logit limit on six
  prompts; decode 77-92 % and prompt chunk 75 % of the default's speed; machinery checks (prefill = decode, chunk /
  batch / fork / eviction, ring) bit-identical.
- **Second binary**: `housho-serve` built from `muse-prec` at `bb40f83` (descends from `2a84719`), tag `b2`. The
  default-arm identity guard is run again on it (`3zzbf0_int_prec_identity2`, with arm C's replies printed for
  information); no `b2` run starts unless the guard shows three equal replies.
- **Runs are marked by binary.** The first pair (seed 1101, arms A and B) runs on the first binary (`2a84719`, tag
  b1); it is kept and reported under its tag. On `b2`: seed 2202 in the order B C A, seed 3303 in the order C A B,
  seed 1101 arm C followed by a fresh arm A (so that C at seed 1101 has an A on its own binary). Arm B at seed 1101
  exists only on b1. Tables give the binary tag of every run; b1 and b2 runs of the same arm are shown side by side,
  not pooled, unless the default arm's b1 / b2 pair at seed 1101 gives no reason against it (and then the pooling is
  stated).
- Order rotates across seeds (A B | B C A | C A B).
- Staging as in amendment 3: the `b2` runs are queued only after the first pair has been inspected.
- Note from `muse-prec`: the token hash of `trace_replay` does not distinguish the precision arms (greedy decoding
  of its synthetic prompts gives the same tokens). Likewise the identity guard here: equal greedy replies on three
  short checks show that the default path is unchanged in the binary; they are NOT evidence that two arms behave
  equally (in the first guard the high-precision arm also gave equal replies on all three prompts).
- Generator: `scripts/gpu_slot/int/gen_precision_arms.sh bin_prec2 54 b2` (eight scripts, none queued by it).
