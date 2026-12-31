# Autonomous Long-Term Memory & Self-Improvement (`BrainVault`)

Integrated into HOUSHO's native C++17 runtime (`include/housho/brain.h`, `src/memory/brain.cpp`, `src/agent/agent.cpp`, `src/server/serve.cpp`, `src/server/serve_chat.inc`), adapting and extending `poteto/brainmaxxing` for HOUSHO's unified local-LLM + KV-cache-sharing architecture.

## Design Guarantees
- **Zero external dependencies**: No vector DB, no embedding model, no external LLM API, no fine-tuning.
- **Existing subsystems preserved untouched**: Native CUDA engine, Engrammer (`AddressPredictor`), `MemoryStore`, `ExperienceStore`, agent harness, KV prefix snapshot sharing, and default sampling settings are unchanged.
- **Zero overhead when off**: All capabilities default to `OFF`; verified byte-identical (`281,788 bytes`) on `agent_prompt_golden` and untouched on default `/v1/chat/completions`.
- **Independent feature toggles**: Every mechanism can be enabled or disabled independently via environment variables, CLI flags, or per-session JSON options.

## Feature Toggles

| Capability | Env / CLI Toggle | Per-Session JSON | Default |
|---|---|---|---|
| Vault directory | `--brain <dir>` / `HOUSHO_BRAIN_DIR` | — | Off (empty) |
| Startup index injection (KV-prefix shared) | `HOUSHO_BRAIN_INJECT` | `brain_inject` | `false` |
| Agent vault tools (`brain_*`) | `HOUSHO_BRAIN_TOOLS` | `brain_tools` | `false` |
| Post-session reflection (`reflect`, 4-way routing) | `HOUSHO_BRAIN_REFLECT` | `brain_reflect` | `false` |
| 16 starter principles & planning guidance | `HOUSHO_BRAIN_PRINCIPLES` | `brain_principles` | `false` |
| Deterministic zero-token `brain/index.md` rebuild | `HOUSHO_BRAIN_AUTO_INDEX` | — | `true` (when `--brain` set) |
| Outcome-linked note usefulness telemetry | `HOUSHO_BRAIN_TELEMETRY` | — | `true` (when `--brain` set) |
| Two-stage audit & distillation (`POST /v1/brain/meditate`) | `HOUSHO_BRAIN_MEDITATE` | — | `false` |
| Historical session mining (`POST /v1/brain/ruminate`) | `HOUSHO_BRAIN_RUMINATE` | — | `false` |
| Opt-in `/v1/chat/completions` index injection | `HOUSHO_BRAIN_CHAT_INJECT` | `brain_inject` | `false` |

## HTTP API (`housho-serve` / `housho-serve-mock`)
- `GET /v1/brain`, `GET /v1/brain/index`, `GET /v1/brain/search?q=...&k=6&section=...`
- `GET /v1/brain/note?slug=...`, `POST /v1/brain/note`, `DELETE /v1/brain/note?slug=...`
- `POST /v1/brain/seed` (idempotently seeds 16 starter principles)
- `POST /v1/brain/audit` (Stage 1 zero-token Auditor: orphaned, broken links, verbose >50 lines, Jaccard >=0.65 redundant pairs, stale/failing notes, missing workspace paths)
- `POST /v1/brain/meditate` (Stage 1 + early-exit gate + Stage 2 local LLM Reviewer via `Scheduler` + `ChatFormat`)
- `POST /v1/brain/ruminate` (scans `data_dir/*/memory/segments.log`, `*/session.json`, and `ExperienceStore` with frequency/dedup filter + optional local LLM synthesis)
- `POST /v1/brain/outcome` (`verified`/`failed` feedback updating `.brain_meta.json`)
- `POST /v1/brain/freeze` (locks vault and returns FNV-1a digest for clean evaluation)

## CPU Verification Commands
```bash
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DHOUSHO_REFERENCE_BACKEND=OFF
cmake --build build-cpu --target test_brain test_experience housho-serve-mock agent_prompt_golden chat_format_test sampler_test native_q4k_test sched_policy_test prefix_wait_test_mock -j8
./build-cpu/test_brain
./build-cpu/test_experience
./build-cpu/agent_prompt_golden <muse.gguf> tests/data/agent_prompts_muse.golden
python3 tests/test_brain_e2e.py ./build-cpu/housho-serve-mock <muse.gguf> 18399
```
