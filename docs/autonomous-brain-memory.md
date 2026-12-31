# HOUSHO Autonomous Long-Term Memory & Self-Improvement Architecture

Branch: `feature/autonomous-brain-memory` (isolated clone of `housho-main` `bcbf0b6`)
Design origin: Integrated from [`poteto/brainmaxxing`](https://github.com/poteto/brainmaxxing) and extended for HOUSHO's unified local-LLM inference engine (`Scheduler` + KV prefix sharing + `ChatFormat` + `AgentRuntime`).

## 0. Non-Negotiable Constraints Preserved
- Existing HOUSHO inference engine, `Scheduler`, KV prefix snapshot sharing, `Engrammer` (`AddressPredictor`), `AgentRuntime`, and default sampling are untouched.
- Zero external dependencies added: **no vector DB, no embedding model, no external LLM API, no fine-tuning**.
- Zero impact when OFF: `agent_prompt_golden` matches `tests/data/agent_prompts_muse.golden` (**281,788 bytes**, exact byte identity); `--brain` omitted returns 404 on `/v1/brain*` and leaves `/v1/chat/completions` untouched.
- Every subsystem is independently toggleable via CLI / env flags / per-request JSON booleans (`HOUSHO_BRAIN_INJECT`, `HOUSHO_BRAIN_TOOLS`, `HOUSHO_BRAIN_REFLECT`, `HOUSHO_BRAIN_REFLECT_ASYNC`, `HOUSHO_BRAIN_PRINCIPLES`, `HOUSHO_BRAIN_MEDITATE`, `HOUSHO_BRAIN_RUMINATE`, `HOUSHO_BRAIN_DREAM`, `HOUSHO_BRAIN_CHAT_INJECT`, `HOUSHO_HISTORY_TOOLS`, `HOUSHO_SLEEP_MODE`, `HOUSHO_BRAIN_AUTO_INDEX`, `HOUSHO_BRAIN_TELEMETRY`, `engramer_brain_bridge`).

## 1. L0–L5 Memory Hierarchy
| Layer | Role | Implementation | Storage / Scope |
|---|---|---|---|
| **L0 Working Memory** | Active context window & paged KV prefix snapshots | Existing `Scheduler` + `AgentRuntime` | In-VRAM KV pages (unchanged) |
| **L1 Associative Memory** | Within-session query→segment co-occurrence prediction | Existing `AddressPredictor` (Engrammer) + optional `engramer_brain_bridge` | In-RAM per runtime (reset per session) |
| **L2 Episodic Memory** | Append-only chronological log of turns, tools, errors, benchmarks, corrections | `include/housho/episodic.h`, `src/memory/episodic.cpp` (`EpisodicLog`) | JSONL + O(1) byte-offset index, pre-write regex secret scrubber, `origin="background"` anti-self-ingestion, incremental Ruminate cursor, 11 `history_*` agentic search tools |
| **L3 Semantic Memory** | Obsidian-compatible Markdown knowledge vault with `[[wikilink]]` graph & YAML provenance | `include/housho/brain.h`, `src/memory/brain.cpp` (`BrainVault`) | `brain/{principles,knowledge,preferences,projects,experiments,failures,decisions,hypotheses,hardware,rules,codebase,backlog,archive}/`, 6-state truth guardrails (`hypothesis/observed/verified/disputed/obsolete/archived`), in-memory inverted index (`0.03 ms` at 10,050 notes), 2-tier hierarchical index, 10 `memory_*` tools (+ `brain_*` aliases) |
| **L4 Procedural Memory** | Versioned operational skills with safety & regression gates | `include/housho/skills.h`, `src/memory/skills.cpp` (`SkillStore`) | `skills/{active,candidates,history,rejected}/`; hard security guardrails block permission/security/external-send/credential/prompt-protection tampering and untrusted external direct promotion |
| **L5 Structural Memory** | Programmatic prevention before adding prose notes | Automated tests (`test_brain`, `test_memory_12cases`, `test_brain_e2e.py`, `eval_memory_ablation.py`), truth/safety guardrails, `agent_prompt_golden` | C++17 & Python test suites |

## 2. Prefix KV Cache Preservation (Fixed vs Dynamic Split)
To prevent memory writes from invalidating HOUSHO's parked system-prompt KV prefix snapshot:
- **Fixed cacheable prefix** (`BrainVault::read_stable_prefix`): contains only stable principles index, pinned notes, and preferences. Placed inside `Runtime::system_prompt()`.
- **Compact dynamic delta** (`BrainVault::read_dynamic_index`): contains O(categories) counts and active project links (`<2 KiB` even at 10,050 notes). Placed **after** the parked prefix boundary in the initial user turn.
- Verified in `test_memory_12cases` (Case 8: 200 distractor writes -> 0 bytes changed in `stable_prefix`) and in `eval_memory_ablation.py` (**93.7% KV prefix cache hit: 4,141 / 4,418 tokens** even immediately after post-session reflection adds new notes).

## 3. Sleep Mode — Preemptible Idle Self-Improvement (`include/housho/sleep.h`, `src/memory/sleep.cpp`)
- **7 states**: `ACTIVE` -> `IDLE` -> `REFLECTING` (60s) -> `RUMINATING` (5m) -> `MEDITATING` (15m) -> `DREAMING` (30m) -> `VALIDATING`. All thresholds configurable via `HOUSHO_SLEEP_*`.
- **Single-engine, zero double-load**: shares the existing `Scheduler` & `Engine`; never loads a second copy of weights.
- **Immediate user preemption**: RAII `SleepUserGuard` on `/v1/sessions` and `/v1/chat/completions` calls `on_user_request_start()`, cancelling `active_bg_ctx` via `Scheduler::cancel()`. Measured preemption latency: **1.06 ms**.
- **Resource & safety budgets**: caps on VRAM, KV cache fraction, GPU utilization/power (detects external GPU processes), per-run duration, per-run tokens, daily token budget, and `origin="background"` exclusion so background runs never recursively self-ingest.

## 4. Dream — Falsifiable Cross-Experience Hypothesis Generation
- Combines findings across projects/hardware into structured 8-field hypotheses (`hypothesis`, `inspirations`, `rationale`, `falsifiable_condition`, `verification_method`, `compute_resources`, `expected_improvement`, `diff_from_tried`).
- Always stored in `hypotheses/` with `status: hypothesis`; `BrainVault::verify_note()` and `write_note_locked()` strictly prevent in-place promotion to `observed`/`verified`. Only a separate `experiments/` note with `supersedes` can confirm or refute (marking refuted hypotheses `obsolete` and excluding them from default search).

## 5. Multi-User Isolation, Auth Boundary & Secret Purge (`include/housho/multi_user_memory.h`, `src/memory/multi_user_memory.cpp`)
- Isolated directory roots under `<data_dir>/memory_users/users/<uid>/{brain,skills,history}` plus `<data_dir>/memory_users/shared/{brain,skills}`.
- Default vault (`--brain`), multi-user stores, skills, and episodic logs live in strictly separate directory trees (no cross-directory scanning).
- 4 scopes (`session`, `project`, `user`, `shared`); private user notes never leak across users.
- **Explicit Security / Authentication Boundary**:
  - `user_id` by itself provides **namespace isolation**, NOT cryptographic authentication. Without `HOUSHO_USER_TOKENS_FILE`, deployment assumes a **trusted local loopback network (`--host 127.0.0.1`)**.
  - When `HOUSHO_USER_TOKENS_FILE=<path>` (`chmod 600`, `user_id=token` per line) is configured, the server enforces constant-time `Authorization: Bearer <token>` verification on `/v1/chat/completions`, `/v1/brain/note`, `/v1/memory/{dashboard,history,command}`, returning HTTP **401** on missing token and HTTP **403** on cross-user impersonation. Clients pass `--user-token` / `$HOUSHO_USER_TOKEN`.
- **Two-Layer Secret Defense & L2/L3 Emergency Purge**:
  - Pre-write scrubbing in both L2 `EpisodicLog` and L3 `BrainVault` combines explicit token patterns (`cfm_`, `cfp_`, `sk-`, `ghp_`, `AKIA`, `Bearer`, `CFMAIL_KEY`, PEM keys) with a **Shannon high-entropy detector** (`H >= 4.2`, length `>= 28`, `>= 3` char classes; skips pure-hex git SHAs and paths).
  - If any novel secret ever slips past pre-write scrubbing, purge atomically across **both L2 (`events.jsonl` + rebuilt `events.idx`) and L3 (`brain/**/*.md`)** via stdin (never putting the secret on CLI args):
    ```bash
    printf '%s\n' "$LEAKED_SECRET" | python3 scripts/purge_memory_secret.py --root <brain_dir> --root <data_dir>/memory_users --root <data_dir>/memory_history --dry-run
    printf '%s\n' "$LEAKED_SECRET" | python3 scripts/purge_memory_secret.py --root <brain_dir> --root <data_dir>/memory_users --root <data_dir>/memory_history
    ```
    Then reload/restart the server gracefully (and rotate the leaked credential immediately).

## 6. WebUI Memory Dashboard & 12 Commands
- WebUI: `GET /ui/memory` (linked from `/ui` live monitor) backed by `GET /v1/memory/dashboard`, `POST /v1/memory/note/action`, `POST /v1/memory/dream`, `GET/POST /v1/memory/skills`, `GET/POST /v1/memory/sleep`, `GET /v1/memory/history`.
- Interactive features: clickable note provenance drill-down to L2 `EpisodicLog`, live edit/pin/disable/archive/restore/delete, conflict & hypothesis inspection, Sleep Mode telemetry.
- Unified 12-command endpoint (`POST /v1/memory/command`): `/reflect`, `/ruminate`, `/meditate`, `/dream`, `/sleep`, `/wake`, `/brain`, `/memory`, `/forget`, `/skills`, `/hypotheses`, `/memory-stats`.

## 7. Verification Summary (CPU-Only — Zero GPU Contention)
All tests run on CPU using the real `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` tokenizer & chat template (all 8 A100 GPUs on `tsuginosuke` were occupied by other sessions).

| Suite | Result | Key Verified Metrics |
|---|---|---|
| `test_brain` | **45 / 45 PASS** | Normalization, 16-principle seed, BM25 + wikilink boost, audit, ruminate, reflect, freeze, toggles |
| `test_memory_12cases` | **32 / 32 PASS** (all 12 §13 cases) | Secret scrub; anti-self-promotion; 100-session L2 retrieval; refuted hypothesis exclusion; A100/GX10/B60 hardware isolation; **10,050 notes load=2.38s, search=0.03ms, root_index=222B**; 0 cross-user leakage; **Sleep preemption=1.06ms**; Skill security guardrail & regression block |
| `test_brain_e2e.py` | **30 / 30 PASS** | Live `housho-serve-mock` HTTP E2E: default OFF 404, 403 toggles, live agent session + reflect, meditate, ruminate, dream, skills, sleep/wake, pin/archive/restore, `/ui/memory`, all 12 commands, HTTP multi-user isolation, freeze 409 |
| `agent_prompt_golden` | **IDENTICAL** | **281,788 bytes** exact match when memory toggles are OFF |
| Existing regression suite (`test_experience`, `sampler_test`, `native_q4k_test`, `chat_format_test`, `sched_policy_test`, `prefix_wait_test_mock`) | **ALL PASS** | Zero regressions across scheduler, sampler, prefix sharing, chat formatting |
| `eval_memory_ablation.py` (3 trials × 5 conditions A–E, CPU mock engine) | **COMPLETE** | Verified plumbing & KV cache: C/D/E mistake recurrence `1.0 -> 0.0`, **KV prefix cache hit `93.7%` (4,141 / 4,418 tok)** after reflection. *(Note: real-GPU Muse Glimmer 1.5 30B model quality A/B/C/D/E evaluation awaits an idle A100 slot.)* |
