# Default model switch: Muse Glimmer 1.5 30B (2026-12-25)

On 2026-12-25 the default model of HOUSHO on `main` became **Muse Glimmer 1.5 30B**
(`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `general.architecture = muse-glimmer`). The switch was ordered by the project
owner **before every planned verification was complete** (section 5). The earlier model (Qwen3.8 Flash Next, "Qwen
hybrid", `qwen4exp`) is kept as a backend and is frozen at tag `qwen-freeze-20261224`
([legacy-qwen-backend.md](legacy-qwen-backend.md)).

## 1. What was merged

| | |
|---|---|
| `main` before | `778e87d` (Qwen-hybrid backend, agent runtime, documents) |
| merged | `origin/muse-int` at `216e2f04ca1ef2a20ea2dd2889a8d5f2b73191f3`, normal merge commit, no conflicts |
| contained in it | `muse`, `muse-tc`, `muse-attn`, `muse-diag`, `muse-kv`, `muse-sched`, `sched-dev`, and `net-pool` (`40e280d`, merged into `muse-int` by `c6508a2`; opt-in, default off) |
| not taken into `main`'s tree | 191 files under Harbor `verifier/` directories that `muse-int` had committed (`results/muse-int/{agents,stall}/*/harbor/*/verifier/`, `results/muse_glimmer/tb_pilot/*/verifier/`). Verifier output is never committed on `main`; `.gitignore` now excludes it. The summaries and session records of those runs are kept. The files are still in `muse-int`'s history |

## 2. What the switch changed

No mechanism that already followed the model file was touched: backend (`make_gpu_model`), chat format, stop tokens,
sampling default (Muse: the file's 1.0 / 0.95 / 64) and reasoning default (Muse: `xhigh`, the template's default) are
chosen from `general.architecture`, as `muse-int` defined them, and so are the Muse kernel defaults (Tensor-Core
linears with the tile layout, fast attention, ring K/V on). The switch only changed what picks the model and the
old-model settings that were hard-wired where a default was needed:

| place | before | after |
|---|---|---|
| `include/housho/default_model.h` (new) | - | default model path (`$HOUSHO_MODEL`, else `~/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`), per-architecture positions per sequence, per-family agent context budget |
| `src/server/serve.cpp`, `main` | `--model` required | `--model` optional: the default model |
| `src/server/serve.cpp`, `main` | `--ctx-per-seq` default 32,768 | Muse 65,536; any other architecture 32,768 |
| `src/server/serve.cpp`, session options | `context_budget` default 12,000 | Muse 48,000 when a sequence has at least 65,536 positions, else 12,000; ChatML family (old model) 12,000 |
| `src/server/serve.cpp`, `/v1/stats` | - | reports `default_context_budget`, `default_reasoning` |
| `examples/agent_cli.cpp` | `--model` required | optional: the default model (its budget stays `--budget`, default 12,000) |
| `benchmarks/harness/housho_harbor.py` | always sent `context_budget` 12,000 | sends the caller's value, else the server's default for its model (recorded in `housho_session.json`) |
| `scripts/run_terminal_bench.sh` | model path required; label `housho/qwen3.8-flash-next-ud-iq4_xs`; `CTX` 32,768 | `default` (or `-`) = the default model; label and `CTX` from the file's architecture (Muse: `housho/muse-glimmer-1.5-30b-int4-q4_k`, 65,536; otherwise as before) |
| `README.md` | old model | rewritten; the old text is [legacy-qwen-backend.md](legacy-qwen-backend.md) |

Left as they are, on purpose: `AgentConfig::context_budget` (12,000; the golden tests and the benchmarks that build
an `AgentConfig` themselves depend on it), `HOUSHO_NATIVE_KV_GIB` (8 GiB), `HOUSHO_NATIVE_BATCH` (256), the
experiment scripts of the old model's protocols (`think_sweep.sh`, `load_compare.sh`, `load_seats.sh`,
`stall_append.sh`, `ctx_budget.sh`, `pilot_budget.sh`, `btf_experiment.sh`, `experience_curve.sh`: they take the
model file as an argument and test old-model options), and every slot script in `scripts/gpu_slot/` (records of runs).

**The 48,000 budget** comes from development measurements ([muse-glimmer-status.md](muse-glimmer-status.md) 4.6,
4.7): with 8 real agents, re-evaluating prompt rows took 25.4 % of the wall time at 12,000 (one run) and 7.2 % /
7.8 % (stall rebuild) and 4.1 % / 4.2 % (`stall_append`) at 48,000; solved 3 of 8 against 4 of 8 in each of the four.
Not a controlled pair: the 48,000 runs also set `context_budget_max` 48,000, `compact_target` 0.25 and
`stable_prefix`, which are not defaults, and generated tok/s over wall was lower (60-63 against 67.8). A session on
the new default alone (budget 48,000, nothing else) has not been run on the GPU.

## 3. Old model: behaviour unchanged

Selected by its file, the old model gets exactly its previous defaults (ChatML, greedy, reasoning `low`, budget
12,000, 32,768 positions per sequence). Checked on the CPU after the switch: `agent_prompt_golden` with the old
model's file is byte-identical to `tests/data/agent_prompts_chatml.golden`; `native_chat_template_test` 12 of 12;
the scripted server started with the old model's file reports `default_context_budget` 12000, `default_reasoning`
low, temperature 0, and 32,768 positions per sequence.

## 4. What was verified, and where

**On the merged tree (CPU only, 2026-12-25).** Build of all targets (CUDA sources compiled, nothing executed on the
GPU), then, both on the merge commit alone and with the default switch applied:

| test | result |
|---|---|
| `chat_format_test` (Muse file, cases, old model's file) | 106 checks passed, 0 failed |
| `sampler_test`, `native_q4k_test`, `test_experience` | passed |
| `agent_prompt_golden`, Muse and ChatML goldens | identical (281,788 and 365,662 bytes) |
| `muse_config_check`, `scripts/check_tokenizer_muse.sh` | passed |
| `native_chat_template_test` (old model's file) | 12 of 12 identical |
| `sched_policy_test`, `prefix_wait_test_mock`, `sched_resume_check_mock`, `agent_tier_test` (scripted engine) | all pass |
| `tests/netpool_test.py`, `tests/client_executor_test.py` | OK |
| `scripts/serve_mock_test.sh` (server on the scripted engine) | exit 0 |
| scripted server without `--model` / with `HOUSHO_MODEL` / with `--model` | loads the default / the named file; `/v1/stats` defaults as in sections 2 and 3; a session without `context_budget` reports 48000 (Muse, 65,536 positions), an explicit value is kept |

Not run: `scripts/check_tokenizer.sh` (old model; needs the llama.cpp reference build), tests that need Docker and
Harbor (`sandbox_*`, `ledger_test.py`, `btf_test.py`), every GPU test.

**Inherited from `muse-int` at `216e2f0`, not repeated on the merged tree.** All GPU verification: the numerical
status against the reference, ring identity, fork / copy-on-write / eviction, cancel and resume, the old model's bit
and engine identity (`results/muse-int/slot_logs/3q1_*`, `3q2_*`), and every measurement in the README. The source
files of the merged tree under `src/`, `include/`, `tests/`, `benchmarks/`, `examples/` and `CMakeLists.txt` are
identical to `muse-int` at that commit before the switch commit; the switch commit changes the files of section 2.

## 5. Outstanding when the switch was made

From [muse-glimmer-status.md](muse-glimmer-status.md) section 5 and the README:

- Targets not met: real agent load 200 / 300 / 400 tok/s (60-72 measured with 8-16 agents); pure decode 800 tok/s
  hot; prefill 2,000 rows/s; re-prefill below 10 % of prompt rows; 256 agents x 8K at a practical speed.
- Long-prompt maximum |dlogit| 0.488 against a limit of 0.5 (treated as failing); the K/V precision fix is proposed,
  not implemented, untested.
- Not run: more than 16 real agents on Muse (24-26 not started, 32 and more not run); a comparison of reasoning
  strengths; 512 agents x 8K with the host tier; 1,024 agents; 16 agents at budget 48,000; scheduler policies on the
  GPU; equality of the attention workspace and streaming kernels at large sizes; `flash` attention.
- Solved tasks per GPU-hour against the old model: one run each, Muse ahead at 8 agents (8.74 against 4.13), the old
  model ahead at 16 (8.99 against 4.48). Superiority is not established.
- No real-agent run with the ring K/V default (all were run with `HOUSHO_MUSE_KV_RING=0`).
- No official benchmark score.

The status document was written before the last commits of `muse-int`. Three of its "queued" items have committed
logs: validation on the ring default (`3r0`, byte-identical to ring off), old-model engine identity on the merged
`muse-int` build (`3q2`), 256 x 8K with the prefix wait (`3s`). It also lists `net-pool` as not merged; it is merged.

## 6. Reverting the default

No code change and no rebuild is needed; the old backend is in every build.

    export HOUSHO_MODEL=~/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf     # every launcher, or
    ./build-native/housho-serve --model ~/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf

With that file every default is the old model's (section 3). To restore the old default in the source as well,
revert the switch commit (the commit after the merge commit that adds `include/housho/default_model.h`); the merge
itself does not change any default. The state before both is tag `qwen-freeze-20261224` for the old backend's code
and commit `778e87d` for `main`.
