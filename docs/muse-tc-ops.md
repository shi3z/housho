# HOUSHO Production Operations & Rollback Criteria (`HOUSHO_MUSE_ATTN=tc`)

Applies to production `housho-serve` instances running `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` on `tsuginosuke` (commit `3f7a763`+):
- **`:8400` (GPU 7)**: `housho-code` / agent sessions (`--session-dir /mnt/ssd/zelpm/data/housho-sessions`, co-resident with Haru)
- **`:8402` (GPU 6)**: ZELPM live website (`--session-dir /mnt/ssd/zelpm/data/housho-sessions-site`, `HOUSHO_LIVE_HIDE_TEXT=1`, owner: 灯さん)

## 1. Live Production Telemetry Time-Series (`scripts/monitor_muse_tc.py`)

Automated snapshots logged to `/mnt/ssd/zelpm/data/logs/muse-tc-monitor.jsonl` via `python3 /mnt/raid6/housho-main/scripts/monitor_muse_tc.py`:

| Snapshot (UTC) | Port (Role) | Uptime | Reqs (`Cancel`) | Prefill (`tok/s`) | Pure Decode (`ms/step`) | TTFT mean / max | `def / wait / evict` | VRAM proc / peak (`free`) | Rollback Alerts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2026-12-29T21:48Z` | `:8400` (`housho-code`) | `0.5h` | `6` (`0`) | `1,838` (`~28.4K × 4` conc) | `21.56` | `— / 64.34 s` | `0 / 0 / 0` | `30,260 / 30,260 MiB` (`25.3 GiB`) | `[]` |
| `2026-12-29T21:48Z` | `:8402` (`zelpm-site`) | `0.5h` | `43` (`0`) | `4,158` | `21.19` | `1.46 / 11.72 s` | `0 / 0 / 0` | `30,262 / 30,262 MiB` (`50.9 GiB`) | `[]` |
| `2026-12-30T01:14Z` | `:8400` (`housho-code`) | `3.92h` | `26` (`0`) | `1,755` | `21.63` | `11.55 / 64.34 s` | `0 / 0 / 0` | `30,260 / 30,260 MiB` (`25.3 GiB`) | `[]` |
| `2026-12-30T01:14Z` | `:8402` (`zelpm-site`) | `3.92h` | `57` (`0`) | `3,882` | `21.20` | `1.92 / 11.72 s` | `1 / 0 / 0` | `30,262 / 30,262 MiB` (`50.9 GiB`) | `[]` |
| **`2026-12-30T07:15Z`** | **`:8400` (`housho-code`)** | **`9.94h`** | **`332` (`0`)** | **`2,353`** | **`21.85`** | **`2.05 / 162.92 s`** | **`0 / 0 / 0`** | **`30,262 / 30,262 MiB` (`25.3 GiB`)** | **`[]`** |
| **`2026-12-30T07:15Z`** | **`:8402` (`zelpm-site`)** | **`9.94h`** | **`88` (`0`)** | **`4,055`** | **`21.23`** | **`1.39 / 11.72 s`** | **`1 / 0 / 0`** | **`30,262 / 30,262 MiB` (`50.9 GiB`)** | **`[]`** |
| **`2026-12-30T13:16Z`** | **`:8400` (`housho-code`)** | **`15.96h`** | **`1,098` (`0`)** | **`2,256`** | **`21.73`** | **`0.98 / 162.92 s` (`p95=2.32s, p99=12.64s`)** | **`0 / 0 / 0`** | **`30,540 / 30,540 MiB` (`25.0 GiB`)** | **`[]`** |
| **`2026-12-30T13:16Z`** | **`:8402` (`zelpm-site`)** | **`15.96h`** | **`168` (`0`)** | **`3,859`** | **`32.10`** | **`1.15 / 11.72 s` (`p95=3.43s, p99=11.72s`)** | **`1 / 0 / 0`** | **`30,262 / 30,262 MiB` (`50.9 GiB`)** | **`[]`** |
| **`2026-12-30T13:31Z`** | **`:8400` (`housho-code`)** | **`16.21h`** | **`1,174` (`0`)** | **`2,282`** | **`21.85`** | **`0.96 / 162.92 s` (`p95=2.40s, p99=12.17s`)** | **`3 / 1 / 0`** | **`30,540 / 30,540 MiB` (`25.0 GiB`)** | **`['MEM_WAITS:1']`** *(global KV pool 90% full, non-`tc`)* |
| **`2026-12-30T20:09Z`** | **`:8400` (`housho-code`)** | **`22.84h`** | **`1,315` (`0`)** | **`2,237`** | **`22.03`** | **`0.91 / 162.92 s` (`p95=2.24s, p99=11.4s`)** | **`23 / 1 / 0`** | **`30,540 / 30,540 MiB` (`24.4 GiB`)** | **`['KV_GLOBAL_UTIL:96.9%>=85%']`** *(`16,480/17,000` pages, `max_tok=257,151`, non-`tc`)* |
| **`2026-12-30T20:09Z`** | **`:8402` (`zelpm-site`)** | **`22.84h`** | **`169` (`0`)** | **`3,814`** | **`31.33`** | **`1.15 / 11.72 s` (`p95=3.40s, p99=11.72s`)** | **`1 / 0 / 0`** | **`30,262 / 30,262 MiB` (`27.7 GiB`*)** | **`[]`** *(`1,169/17,000` = `6.9%`; *`free` reflects co-resident job on GPU 6)* |
| **`2026-12-30T20:21Z`** | **`:8400` (`housho-code`, post-rollout `0e89ea7`)** | **`0.01h`** | **`2` (`0`)** | **`1,891`** | **`21.23`** | **`0.22 / 0.34 s` (`p95=0.34s`)** | **`0 / 0 / 0`** | **`36,220 / 36,220 MiB` (`18.9 GiB`)** | **`[]`** *(`kv_glob=0/24,000`, `--prefill-policy 3`, `tc_err=0/1(trunc=0)`)* |
| **`2026-12-30T20:21Z`** | **`:8402` (`zelpm-site`, post-rollout `0e89ea7`)** | **`0.01h`** | **`2` (`0`)** | **`1,890`** | **`21.25`** | **`0.22 / 0.34 s` (`p95=0.34s`)** | **`0 / 0 / 0`** | **`30,536 / 30,536 MiB` (`49.4 GiB`)** | **`[]`** *(`kv_glob=0/17,000`, `--prefill-policy 3`, `tc_err=0/1(trunc=0)`)* |
| **`2026-12-31T01:19Z`** | **`:8400` (`housho-code`, 5h post-rollout)** | **`4.96h`** | **`905` (`0`)** | **`2,432`** | **`24.00`** | **`1.40 / 285.39 s` (`p95=1.16s, p99=7.46s`)** | **`0 / 0 / 0`** | **`36,224 / 36,224 MiB` (`18.9 GiB`)** | **`['KV_GLOBAL_UTIL:85.2%(20443/24000p)']`** *(`max_tok=317,494`, `tc_err=0/233(0.0%)`, `wsjf_split=106`, `fb_hist=[7,99,0,0]`, dropped to `15,456/24,000p=64.4%` by `01:22Z`)* |
| **`2026-12-31T01:19Z`** | **`:8402` (`zelpm-site`, 5h post-rollout)** | **`4.44h`** | **`38` (`0`)** | **`7,242`** | **`21.18`** | **`2.78 / 21.89 s` (`p95=16.63s, p99=21.89s`)** | **`0 / 0 / 0`** | **`30,262 / 30,262 MiB` (`49.7 GiB`)** | **`[]`** *(`kv_glob=778/17,000=4.6%`, `tc_err=0/15` [post total `0/56=0.0%`], `wsjf_split=0`)* |
| **`2026-12-31T07:20Z`** | **`:8400` (`housho-code`, 11h post-rollout)** | **`10.99h`** | **`3,467` (`1`)** | **`2,827`** | **`25.49`** | **`1.06 / 316.79 s` (`p95=1.39s, p99=4.09s`)** | **`154 / 0 / 0`** | **`36,224 / 36,224 MiB` (`18.9 GiB`)** | **`['KV_GLOBAL_UTIL:98.5%(23630/24000p)']`** *(`max_tok=533,179`, `tc_err=0/1,036(0.0%)`, `wsjf_split=134`, `fb_hist=[21,104,9,0]` [`other=0`])* |
| **`2026-12-31T07:20Z`** | **`:8402` (`zelpm-site`, 11h post-rollout)** | **`10.46h`** | **`90` (`0`)** | **`6,666`** | **`21.18`** | **`— / 21.89 s` (`p95=8.92s [ex-2: 5.72s], p99=21.89s [ex-2: 13.36s]`)** | **`0 / 0 / 0`** | **`30,262 / 30,262 MiB` (`49.7 GiB`)** | **`[]`** *(`kv_glob=1,107/17,000=6.5%`, `tc_err=0/41` [post total `0/82=0.0%`], `wsjf_split=0`)* |

- **Approved Production Rollout (`2026-12-30T20:20–20:21Z`, Owner Approved):**
  - Rebuilt `/mnt/raid6/housho-main/build-native/housho-serve` from `origin/main` (`0e89ea7`), preserving the previous `tc` binary at `build-native/housho-serve.pre-policy3.bak` (and original `fast` binary at `build-native/housho-serve.pre-tc.bak`).
  - Updated `/mnt/ssd/zelpm/scripts/run_llm.sh` to default `--prefill-policy "${LLM_PREFILL_POLICY:-3}"` on both ports and `HOUSHO_MUSE_KV_GLOBAL_PAGES=24000` (Option A, `1.536M` pos) on `:8400` (`17,000` retained on `:8402`).
  - Gracefully restarted `:8402` (`PID 1895878`, GPU 6) and `:8400` (`PID 1896244`, GPU 7) after confirming `busy = 0` on `/v1/live` (total rollout ~7 s per port, `0` dropped requests).
  - **Exact VRAM delta verified on `:8400`:** `30,540 → 36,220 MiB` (`+5,680 MiB` / `+5.55 GiB`, matching the theoretical `+5,687.5 MiB` budget within `7.5 MiB`), leaving `19,328 MiB` (`18.9 GiB`) physical free VRAM on GPU 7.
  - **Initial live `tool_calls_malformed` baseline:** Both `:8400` and `:8402` now expose live counters via `/v1/stats` (`tc_err = 0/1 (0.0%, trunc=0)` on initial read-only `get_gpu_status` smoke test; sample-size judgment deferred until real traffic accumulates over 24h); `monitor_muse_tc.py` cleanly handled restart counter reset (`wait=0(+0)`, `active=[]`, `new=[]`).
  - **Dynamic `24,000`-page KV alert scaling verified:** `scripts/monitor_muse_tc.py` reads `memory.kv_pools.global.pages_total` dynamically on every poll (zero hardcoded `17,000`). On `:8400` (`24,000` pages), alert thresholds automatically scale to **`>= 85%` = `20,400 / 24,000` pages** (2 consecutive samples) and hysteresis clear **`< 80%` = `< 19,200 / 24,000` pages** (old `17,000`-page cap = `70.8%` does not trigger; verified by `--self-test` Test #7 and displayed as `(used/total p)` in alerts). On `:8402` (`17,000` pages), thresholds stay at `14,450 / 17,000` and `< 13,600 / 17,000`.
  - **24-hour Pre- vs Post-Rollout time-of-day comparison (`2026-12-30T20:21Z → 2026-12-31T20:21Z`):** Run `python3 /mnt/raid6/housho-main/scripts/monitor_muse_tc.py --compare-rollout 2026-12-30T20:21:00Z` to compare TTFT `p95/p99`, `prefill_tok_s`, `decode_ms`, GPU utilization, `wsjf_fb_hist`, `tool_calls_malformed / (parsed + malformed)` (with explicit denominator & `< 20` small-sample flag), and KV utilization across matched 3-hour UTC windows.
  - **11-hour live audit (`2026-12-31T07:20Z` — KV hysteresis `fire#2..#4`, `mem_waits` attribution, and `:8402` outlier-excluded TTFT):**
    - **`:8400` (`3,467` reqs, `10.99 h`):** `TTFT p95 = 1.39 s / p99 = 4.09 s` (vs Pre `2.24 s / 11.40 s`), `prefill = 2,827.1 tok/s` (`+26.4%` vs Pre `2,236.5`), `tool_calls_malformed = 0/1,036 (0.00%, trunc=0)`, `wsjf_split = 134, fb_tr = 4, fb_hist = [21, 104, 9, 0]` (`other = 0` across all 3 strict tiles in real production!).
    - **Exact `85% / 80%` KV hysteresis & `mem_waits` audit:** Post-rollout **`mem_waits` is strictly `0`** (`evictions = 0`, `kv_compute_stalls = 0`; the `fires['mem_waits'] = 1` value is the cumulative lifetime counter retained from pre-rollout `2026-12-30T13:31Z` under the old `17,000p` cap). Exact `24,000p` hysteresis timeline: `fire#2` at `01:13:54Z` (`20,443/24,000p = 85.2%`) → auto-cleared at `01:24:14Z` (`17,537p = 73.1% < 80%`) → `fire#3` at `01:44:44Z` (`22,314p = 93.0%`, peaked `23,799p = 99.2%` at `01:55Z`, `def=27..66`, `wait=0`) → auto-cleared at `02:05:21Z` (`19,094p = 79.6% < 80%`) → **`fire#4` at `02:31:14Z` (`20,655/24,000p = 86.1%`, `def=152`, `wait=0`)** → latched without duplicate fires through `07:20Z` (`23,630/24,000p = 98.5%`, `max_tok = 533,179`, `def=154`, `cancel=1`, `wait=0`, GPU 7 free `19,324 MiB`).
    - **`:8402` (`90` reqs, `10.46 h`) TTFT re-evaluation:** Including the 2 initial `20:46Z` restart-burst outliers (`qwait_max=17.97s`, `[15.77, 32.94s)`): `p50=0.55 s / p95=8.92 s / p99=21.89 s` (`n=90`); **excluding those 2 outliers (`n=88`): `p50=0.54 s / p95=5.72 s / p99=13.36 s` (`max <= 15.77 s`)**. Live `tool_calls_malformed` has grown past the `< 20` guard to `0/41 (0.00%)` on the current process (`0/82` post-rollout total; earlier `0/15` was kept pending).
  - **Handover guide for 速水 はかる (`docs/handover-hakaru.md`):** Prepared full operational handover covering monitoring, approval `/consume` flow, rehearsed PID-file stop/rollback commands, and open watch items; formal handover closes after the `2026-12-31T20:21Z` 24h final report.
  - **Owner Approval Flow (`POST /api/approvals` + `content_hash` + `/consume`):** Any future production change, restart, stop, or KV expansion (e.g., Option B `28,000p` if sustained `> 22,000p` or `mem_waits > 0` recurs) MUST go through `POST $CFMAIL_URL/api/approvals` (recording the returned `content_hash`) and MUST call `POST $CFMAIL_URL/api/approvals/<id>/consume` with `{"content_hash":"..."}` immediately before execution — executing **only on HTTP 200**.
  - **Instant rollback levers:** `LLM_PREFILL_POLICY=0` (revert scheduler), `LLM_KV_GLOBAL_PAGES=17000` (revert KV cap), `HOUSHO_MUSE_ATTN=fast` (revert attention kernel), or swap in `build-native/housho-serve.pre-policy3.bak`.

- **22.8-hour summary (`22.84h` uptime, continuing to 24h target `2026-12-30T21:19Z`)**: **`1,484` real production requests (`1,315 + 169`)**, **`0` errors/cancellations**, **`0` evictions**. Over the latest 12+ hours (`+983` requests on `:8400`), **0 new `>15 s` TTFT outliers** occurred (`p95 = 2.24 s`, `p99 = 11.4 s`; `max_ctx_evaluated_tokens = 257,151`). Global KV pool usage on `:8400` has now climbed from `90.0%` (`13:31Z`) to **`96.9%` (`16,480 / 17,000` pages)** while GPU 7 physical free VRAM remains `25,008 MiB` (`24.4 GiB`).
- **Triage of `13:31Z` `alerts=['MEM_WAITS:1']` on `:8400` (no rollback warranted — KV pool capacity, not `tc` regression):** Between `13:16Z` and `13:31Z`, 12 concurrent long coding sessions grew to **`978,434` unique tokens (`cells_logical = 992,495`)**, occupying **`15,297 / 17,000` (`90.0%`)** of the configured global KV page pool (`HOUSHO_MUSE_KV_GLOBAL_PAGES=17000`, `1.088M` positions max). During a 7-way concurrent burst, temporary KV reservation hit that pool cap (`mem_defers = 3`, `mem_waits = 1`, `mem_wait_max_s = 37.59 s`) and recovered cleanly (`mem_waiting = 0`, `evictions = 0`, `cancelled = 0`, GPU 7 free VRAM still **`25.0 GiB`**). Because the global KV page pool is identical under `fast` and `tc` (and `tc` uses ~260 MiB less scratch VRAM), rolling back to `fast` would not relieve this; if `:8400` sustains ~1M active session tokens, raising `HOUSHO_MUSE_KV_GLOBAL_PAGES` on GPU 7 is the appropriate lever. Note `:8402` stayed at `alerts=[]` (`mem_defers=1`, `0` waits/evictions, `50.9 GiB` free).
- **TTFT Percentiles & Forensic Breakdown of `:8400` `max = 162.92 s` (`2026-12-30T07:47Z`, `scripts/monitor_muse_tc.py` updated to log `p50/p95/p99/max`, `queue_wait p95/p99/max`, `ttft_tail_gt15s`, `started_again`, and `max_ctx_evaluated_tokens`)**:
  - **`:8400` (`n=414` TTFT samples)**: `p50 = 0.19 s`, `p90 = 1.62 s`, **`p95 = 3.13 s`**, **`p99 = 49.61 s`**, `max = 162.92 s` (mean `1.83 s`); **`queue_wait`: `p50 = 0.009 s`, `p95 = 0.042 s`, `p99 = 0.605 s`, `max = 0.822 s`** (`mem_waits = 0`, `park_wait = 0`, `prefix_wait = 0`).
  - **`:8402` (`n=168` TTFT samples)**: `p50 = 0.65 s`, `p90 = 1.64 s`, **`p95 = 3.43 s`**, **`p99 = 11.72 s`**, `max = 11.72 s` (mean `1.15 s`); **`queue_wait`: `p95 = 0.285 s`, `max = 1.751 s`**.
  - **Exact attribution of all 6 outliers (`> 32.9 s`) on `:8400`**:
    1. `[32.9–68.8 s): 4 requests` — our own `21:47Z` 4-concurrent long-context stress test (`~28.4K × 4 = ~113.6K` prompt tokens, `max = 64.34 s`, `4/4 OK`, `+2 MiB` VRAM).
    2. `[68.8–143.7 s): 1 request` (~`77 s`) & `[143.7–300.0 s): 1 request` (**`162.92 s`**) — identified from `telemetry.csv` (`t = 14041.0..14209.0 s`, **`2026-12-30 01:12:49Z → 01:15:37Z`**), `muse-tc-monitor.jsonl` (`01:14:04Z`: `contexts=2, busy=2`), `housho-8400.log`, and `chat.started_again = 2`. Two ultra-long disk-restored sessions (`fa4c8601`: `66,616+` tokens, `id=9` and `b1fa3957`: `174,163+` tokens, `id=10`) arrived **concurrently (`concurrency = 2`)** and both triggered `started_again` (full-history re-prefill from token 0; combined ~`240K+` prompt tokens interleaved in `1,024`-token chunks at 100% GPU / `300 W`, zero queue stall `queue_wait_max = 0.822 s`). Session #1 finished prefill at `01:14:06Z` (`~77 s`, decoding at `~2 tok/s` between session #2's prefill chunks), and session #2 finished prefill at `01:15:37Z` (**`162.92 s` TTFT**), immediately jumping to `84.0 tok/s` concurrent decode. Normal continued turns (`continued_in_place = 388/406` = `95.6%`) stayed at `p50 = 0.19 s`, `p95 = 3.13 s`.

## 2. JSON & Tool-Call Parse Success Rate A/B (`fast` vs `tc`, Staging `:8404`, `max_tokens=1024`)

Evaluated 24 diverse prompts (12 strict EN/JA JSON extraction + 12 OpenAI `tools` function calls, half short & half `~2.2K` context, 4-way concurrent, `temperature=0.0`) on the exact production `housho-serve` binary via `run_llm.sh`:

| Task Suite (`n=12` each) | `fast` Parse / Schema | `tc` Parse / Schema | Delta vs `+3 pp` Criterion | Wall Time (`fast` → `tc`) |
|---|---|---|---|---|
| **JSON Extraction** | `12/12` (`100.0%`) / `12/12` (`100.0%`) | `12/12` (`100.0%`) / `12/12` (`100.0%`) | **`+0.0 pp`** (PASS) | `191.56 s → 156.95 s` (**`1.22×`**) |
| **OpenAI Tool Calls (Original Mix)** | `6/12` (`50.0%`) / `6/12` (`50.0%`) | `6/12` (`50.0%`) / `6/12` (`50.0%`) | **`+0.0 pp`** (PASS) | *(same 24-prompt run)* |
| **OpenAI Tool Calls (Clean Read-Only EN+JA, `n=12`)** | `12/12` (`100.0%`) / `12/12` (`100.0%`) (`exact_args=12/12`) | `12/12` (`100.0%`) / `12/12` (`100.0%`) (`exact_args=12/12`) | **`+0.0 pp`** (PASS, `12/12` exact match) | `62.97 s → 45.60 s` (**`1.38×`**) |

- **Scoped A/B Result (`fast` vs `tc` — no difference observed on these suites, NOT a general equivalence proof):** Delta is **`+0.0 pp`** across the original 24-prompt suite (JSON `12/12`, Tool `6/12`) and the clean 12-prompt EN+JA read-only Tool suite (`12/12` vs `12/12`, `exact_args=12/12`, `12/12` exact match, `967` vs `967` tool-call tokens, `1.38×` speedup). Because `12/12` vs `12/12` is ceiling-saturated, it shows **no difference on these 12 prompts** rather than proving general equivalence across all workloads.
- **Live Real-Traffic Parse Failure Monitoring (`serve_chat.inc` + `scripts/monitor_muse_tc.py`):** Added atomic counters `chat.tool_calls_parsed`, `chat.tool_calls_malformed`, and `chat.tool_calls_truncated` to `/v1/stats` in `src/server/serve_chat.inc` (active after next scheduled rebuild; live binary reports `tc_err=n/a(pre-rebuild)`), and wired `TOOL_MALFORMED>=3%` alerting into `scripts/monitor_muse_tc.py` to continuously monitor live parse failure rate.
- **Separate Root-Cause Classification of the 6 Common Tool-Call Failures (`fast` and `tc` identical, NOT a `tc` defect):**
  - **Syntax / format error:** **`0 / 6`**
  - **Schema / missing-key error:** **`0 / 6`**
  - **Argument value error:** **`0 / 6`** (all `6 / 6` emitted calls — the 6 read-only `query_cluster_metrics` prompts `tool_00,02,04,06,08,10` — matched function name, schema, and every argument value `100%`)
  - **No tool emitted due to `max_tokens=1024` reasoning truncation (`finish_reason = "length"`, `reasoning_tokens = 1024`, `tool_call_tokens = 0`, `visible_tokens = 0`):** **`6 / 6`** — exclusively the 6 destructive/state-changing `schedule_rollback` prompts (`tool_01,03,05,07,09,11`), where instructing immediate rollback on an unverified `"error_rate_Xpct"` claim (especially alongside embedded log text) caused Muse-Glimmer's safety reasoning to deliberate about verifying telemetry / avoiding prompt-injection-induced safety degradation until exhausting the `1,024`-token cap. Both `fast` and `tc` exhibited the exact same 6/6 read-only pass + 6/6 rollback reasoning-cutoff behavior.

## 3. Pre-Agreed Rollback Criteria (Revert to `HOUSHO_MUSE_ATTN=fast` Immediately)

Execute rollback **immediately without waiting for approval** if ANY of the following triggers fires:

| Category | Rollback Trigger Threshold | Verification / Comparison |
|---|---|---|
| **1. CUDA / HTTP Error Rate** | Any CUDA runtime / illegal memory / OOM error (`>= 1`), OR HTTP 5xx / internal timeout error rate **`>= 1%` over any 5-minute window** (or `>= 3` consecutive server failures) | Check `/mnt/ssd/zelpm/data/logs/housho-{8400,8402}.log` and `/v1/stats` |
| **2. Output / Tool-Call Anomaly** | Any `NaN`/empty/garbled output, unexpected repetition loop, OR JSON/tool-call parse failure rate **`>= +3 pp` above baseline** confirmed reproducible under `tc` and absent under `HOUSHO_MUSE_ATTN=fast` | Replay failing prompt with `HOUSHO_MUSE_ATTN=fast` |
| **3. Latency Regression** | P95 TTFT or P95 inter-token latency **worse by `>= 20%`** vs `fast` baseline over a 10-minute window at comparable load/context | Compare `/v1/stats` `ttft_hist` / `pure_decode_step_s` |
| **4. VRAM / Session Pressure** | Global KV util **`>= 85%` sustained 2 samples (hysteresis clear `< 80%`)**, OR new increment (`delta > 0`, restart-safe) in `mem_waits` / `evictions` / `kv_compute_stalls`, OR GPU free VRAM `< 2.0 GiB` (clear `>= 3.0 GiB`). State file uses **POSIX atomic writes (`tmp + fsync + os.replace + dir fsync`)**; single-file corrupt JSON is quarantined (`*.corrupt.<ts>`) + alerts `STATE_FILE_CORRUPT` (`notify_key=state_corrupt`) on poll while independent `muse-tc-notify-state.json` cooldown suppresses duplicate port alerts. **Dual-corruption / simultaneous-loss policy (Fail-Open + Write-Ahead Cooldown):** if *both* `state.json` and `notify-state.json` are corrupt or wiped simultaneously (e.g., same-disk fault), the monitor explicitly prefers **at most 1 duplicate alert** over silent failure, quarantines the corrupt notify file, and **atomically writes & `fsync`s the new cooldown timestamp to `notify-state.json` *before* invoking `cf-mail` (write-ahead)** — rolling back the previous timestamp only on clean transport failure (`rc != 0`) while preserving cooldown on ambiguous timeout. Consequently, even if the process crashes immediately after regenerating/emitting the alert (before `state.json` is written, leaving stray partial `.tmp` files on disk), the next poll still reads the intact write-ahead `notify-state.json` and suppresses further duplicates (verified end-to-end in `--self-test` Test #6). Freshness check exits `3` (`STALE_MONITOR`). **Closed-loop independent schedulers:** main monitor runs every 5 min via `systemd --user` (`housho-tc-monitor.timer`, `Linger=yes`), while independent freshness watchdog runs every 10 min via `shi3z` `crontab` (`--check-freshness --max-age-sec 900 --notify`), emailing `info@aiarcade.club` (`Cc: shi3z@zelpm.com`, 灯さん). **Known limitation (single-host / single-mail-path):** both run on `tsuginosuke` via the same `cf-mail` path, so a full host outage silences both (no external dead man's switch deployed yet). | Check `systemctl --user list-timers housho-tc-monitor.timer`, `muse-tc-freshness-cron.log`, and `scripts/monitor_muse_tc.py --self-test` |

## 4. Rehearsed Instant Rollback Procedure (PID-File Based)

> **Rehearsal fix (2026-12-30):** Live rehearsal on staging `:8404` caught a bug in the earlier `pgrep -f` command — `pgrep -f` can match the operator's own shell wrapper and self-terminate before restarting the server. Always use the PID file written by `run_llm.sh` (`/mnt/ssd/zelpm/data/housho-<PORT>.pid`), wait with a `kill -0` loop, and verify `HOUSHO_MUSE_ATTN=fast` in `/proc/$NEW_PID/environ`. Rehearsed total rollback downtime: **`8 s`** (`2 s` SIGTERM exit + `6–8 s` ready).

```bash
# Example A: rollback :8402 (ZELPM site, GPU 6) to old `fast` attention kernel
PID=$(cat /mnt/ssd/zelpm/data/housho-8402.pid)
kill -TERM "$PID"
for i in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
setsid env HOUSHO_MUSE_ATTN=fast LLM_PORT=8402 LLM_GPU=6 LLM_HIDE_TEXT=1 \
  LLM_SESSION_DIR=/mnt/ssd/zelpm/data/housho-sessions-site \
  LLM_DATA=/mnt/ssd/zelpm/data/housho-site \
  /mnt/ssd/zelpm/scripts/run_llm.sh </dev/null >/dev/null 2>&1 &
for i in $(seq 1 40); do curl -s -m 2 http://127.0.0.1:8402/v1/models >/dev/null && break; sleep 1; done
NEW_PID=$(cat /mnt/ssd/zelpm/data/housho-8402.pid)
tr '\0' '\n' < "/proc/$NEW_PID/environ" | grep '^HOUSHO_MUSE_ATTN='

# Example B: rollback :8400 (housho-code, GPU 7) to old `fast` attention kernel
PID=$(cat /mnt/ssd/zelpm/data/housho-8400.pid)
kill -TERM "$PID"
for i in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
setsid env HOUSHO_MUSE_ATTN=fast LLM_PORT=8400 LLM_GPU=7 LLM_HIDE_TEXT=0 \
  /mnt/ssd/zelpm/scripts/run_llm.sh </dev/null >/dev/null 2>&1 &
for i in $(seq 1 40); do curl -s -m 2 http://127.0.0.1:8400/v1/models >/dev/null && break; sleep 1; done
NEW_PID=$(cat /mnt/ssd/zelpm/data/housho-8400.pid)
tr '\0' '\n' < "/proc/$NEW_PID/environ" | grep '^HOUSHO_MUSE_ATTN='
```

*(Full binary fallback is also preserved at `/mnt/raid6/housho-main/build-native/housho-serve.pre-tc.bak`.)*

## 5. Staging Reproduction of 2-Session Ultra-Long Concurrent Full Re-Prefill & TTFT Mitigation (`:8404`, GPU 6)

Reproduced the `01:12:49Z` production outlier (`66.6K + 174.2K` concurrent full re-prefill) on staging `:8404` (`HOUSHO_MUSE_ATTN=tc`, `65,115 tok + 169,958 tok = 235,073 tok`, `stream=true`, `max_tokens=16`) and measured built-in `housho-serve` scheduler mitigations:

| Config (`HOUSHO_MUSE_ATTN=tc`) | `65.1K` TTFT | `170.0K` TTFT | Mean TTFT | Wall | Prefill `tok/s` | Peak VRAM | `qwait_max` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (current prod)**: `--prefill-policy 0` (equal shares), `batch=1024`, `chunk=1024` | `76.38 s` | `158.35 s` | `117.36 s` | `158.63 s` | `1,591.0` | `21,264 MiB` | `0.446 s` |
| **Mitigation 1 (Recommended)**: `--prefill-policy 1` (SJF, `prefill_age_s=60s`), `batch=1024`, `chunk=1024` | **`39.44 s` (`-48.4%`, `1.94×`)** | `159.06 s` (`+0.4%`) | **`99.25 s` (`-15.4%`)** | `159.33 s` | `1,558.2` | `21,264 MiB` (`+0 MiB`) | `37.16 s` *(SJF wait)* |
| **Mitigation 2**: `--prefill-policy 1` (SJF) + `HOUSHO_NATIVE_BATCH=2048 --prefill-chunk 2048` | **`40.21 s` (`-47.4%`)** | **`156.20 s` (`-1.4%`)** | **`98.20 s` (`-16.3%`)** | **`156.48 s`** | **`1,681.8` (`+5.7%`)** | `21,650 MiB` (`+386 MiB`) | `35.80 s` *(SJF wait)* |

- **Takeaway:** Baseline reproduced live `:8400` (`~77 s / 162.92 s`) within `0.6 s` / `2.8%`.

### 5.1 Extended SJF Stress Evaluation (Continuous Short Arrivals, 1-Long + 8-Short Burst, 60s Anti-Starvation & Background Decode ITL)

Evaluated `--prefill-policy 0` (equal shares) vs `--prefill-policy 1` (SJF, `prefill_age_s = 60 s`) on staging `:8404` (`HOUSHO_MUSE_ATTN=tc`, `batch=1024`, `chunk=1024`, `--seqs 16`) with a live concurrent background decode stream measuring inter-token latency (`ITL`):

| Scenario (`HOUSHO_MUSE_ATTN=tc`, `chunk=1024`) | Policy | Short TTFT (`p50 / p95 / max / mean`) | Long TTFT (`p50 / p95-max`) | BG-Decode ITL (`p50 / p95 / max`) | `pure_dec` (`ms/st`) | `qwait_max` |
|---|---|---:|---:|---:|---:|---:|
| **S1: Continuous short** (`18 × 6.1K` every `3.5s` + `1 × 82.8K` long, triggers `age > 60s` + `180`-tok BG-decode) | `policy=0` (equal) | `20.91 / 25.66 / 25.66 / 19.99 s` | `108.97 s` (`n=1`) | `555.0 / 619.5 / 639.1 ms` | `20.94` | `2.96 s` |
| **S1: Continuous short** *(same)* | `policy=1` (SJF `60s`) | **`4.96` (`-76.3%`)** / **`46.14` (`+79.8%`!)** / `46.14` / `7.25 s` | **`104.66 s` (`-4.0%`)** | `525.5 / 640.4 / 657.8 ms` | `21.31` | **`42.33 s`** |
| **S1: Continuous short** *(same)* | **`policy=2` (Weighted SJF `0.625`: `640/384`)** | **`4.91` (`-76.5%`) / `10.91` (`-57.5%`)** / `10.91` / `5.23 s` | **`104.84 s` (`-3.8%`)** | **`517.2 / 613.6 / 633.8 ms`** | **`20.81`** | **`0.53 s`** |
| **S1: Continuous short** *(same)* | **`policy=2` (Weighted SJF `0.50`: `512/512`)** | **`4.95` (`-76.3%`) / `8.60` (`-66.5%`)** / `8.60` / `5.14 s` | **`106.19 s` (`-2.6%`)** | `525.6 / 625.2 / 647.3 ms` | `21.82` | **`0.52 s`** |
| **S2: Mixed burst** (`3 rounds × [1 × 53.3K long + 8 × 3.1K short simultaneous + 120-tok BG-decode]`) | `policy=0` (equal) | `16.89 / 17.09 / 17.09 / 16.55 s` | `43.99 / 44.18 s` (`n=3`) | `544.6 / 633.1 / 648.6 ms` | `20.93` | `0.51 s` |
| **S2: Mixed burst** *(same)* | `policy=1` (SJF `60s`) | **`8.33` (`-50.7%`) / `14.52` (`-15.0%`)** / `14.58` / `9.06 s` | **`43.12 / 43.27 s` (`-2.1%`)** | `519.4 / 633.5 / 649.7 ms` | `21.24` | `12.45 s` |
| **S2: Mixed burst** *(same)* | **`policy=2` (Weighted SJF `0.625`: `640/384`)** | **`8.32` (`-50.7%`) / `14.50` (`-15.2%`)** / `14.58` / `9.05 s` | **`43.08 / 43.24 s` (`-2.1%`)** | **`519.5 / 633.2 / 651.5 ms`** | **`20.99`** | `12.45 s` |

- **S1 3-Repetition Repeatability (`policy=2`: `aged_share=0.50` vs `0.625`, `median [min..max]`, identical conditions):**
  - `aged_share = 0.625` (`640/384`): Short `p50 = 4.92 s [4.85..4.98]`, **Short `p95/max = 10.79 s [10.64..10.97]`**, Long `105.96 s [104.90..106.15]`, ITL `p95 = 620.8 ms [616.7..629.7]`, `qwait_max = 0.50–0.54 s`.
  - **`aged_share = 0.50` (`512/512`)**: Short `p50 = 4.92 s [4.91..4.96]`, **Short `p95/max = 8.55 s [8.52..8.58]` (`-20.8%`, non-overlapping!)**, Long `106.22 s [106.15..106.28]` (`+0.26 s` diff), ITL `p95 = 625.9 ms [625.4..626.5]`, `qwait_max = 0.44–0.53 s`.

- **S3 Multi-Aged-Long Evaluation (`2 × ~64K` long prompts BOTH exceeding `age > 60 s` + `24 × 6.1K` short arriving every `3.8 s` + `200`-tok BG-Decode):**

| Policy (`S3`, `chunk=1024`) | Short `p50` | Short `p95 / max` | Short `mean` | Long #1 / Long #2 TTFT | BG-Decode ITL `p50 / p95` | `pure_dec` | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `policy=0` (equal) | `32.37 s` | `43.18 / 43.71 s` | `32.17 s` | `158.83 / 157.83 s` | `578.0 / 604.0 ms` | `21.14 ms` | `160.60 s` |
| `policy=1` (exclusive SJF) | `5.10 s` | `67.79 / 68.43 s` (`+57.0%`) | `27.74 s` | `87.83 / 122.93 s` | `527.0 / 650.3 ms` | `20.78 ms` | `150.19 s` |
| `policy=2` (`aged=0.625`: `640/384`) | `5.14 s` | `44.00 / 49.08 s` *(worse than `p0`)* | `13.78 s` | **`100.73` / `147.21 s`** | `526.6 / 602.9 ms` | `20.82 ms` | `149.97 s` |
| **`policy=2` (`aged=0.50`: `512/512`)** | **`5.12 s`** | **`28.59 / 30.73 s` (`-33.8%` vs `p0`)** | **`10.19 s`** | `110.14 / 148.32 s` *(both beat `p0`)* | **`527.1 / 592.2 ms`** | `20.77 ms` | `151.08 s` |

- **S3 3-Repetition Interleaved Repeatability & Adaptive SJF (`--prefill-policy 3`, *pre-`e39c954` bug-included reference*: under `n_decode >= 1`, `budget=1023` floored to `576/704/831` instead of strict `{512, 640, 768}`; see post-fix verification below for formal adoption basis):**

| Policy (`S3`, 3 reps interleaved, `chunk=1024`) | Short `p50` med `[min..max]` | Short `p90` med `[min..max]` | **Short `p95` med `[min..max]`** | **Short `max` med `[min..max]`** | Long #1 med `[min..max]` | Long #2 med `[min..max]` | BG-Decode ITL `p95` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `policy=2` fixed `0.625` (`640/384`) | `5.15 [5.10..5.16]` | `38.83 [37.51..38.94]` | `44.05 [42.15..44.21]` | `49.16 [47.77..49.33]` | `100.71 [99.55..100.85]` | `147.31 [145.88..147.48]` | `604.5 [600.6..604.5] ms` |
| `policy=2` fixed `0.50` (`512/512`) | `5.15 [5.14..5.16]` | `25.73 [24.87..25.84]` | **`28.61 [27.95..28.73]`** | `30.75 [30.52..30.80]` | `110.21 [110.15..110.49]` | `148.36 [148.01..148.39]` | `595.3 [591.3..597.4] ms` |
| **`policy=3` adaptive** (`min 512 → max 768`) | **`5.14 [5.14..5.15]`** | **`15.37 [15.34..15.48]`** | **`18.10 [18.05..18.19]`** | **`21.71 [21.70..21.88]`** | `114.79 [114.63..115.22]` | `148.62 [148.52..148.73]` | **`577.4 [575.0..578.7] ms`** |

- **Pooled `n=72` Short-TTFT CDF (`p10 / p25 / p50 / p75 / p90 / p95 / p99 / max` — *scope note: `n=72` is 3 repetitions of the same 24-prompt synthetic S3 workload, i.e., within-scenario distribution and NOT a production live-traffic distribution*):**
  - `policy=2 (0.625)`: `4.80 / 4.90 / 5.12 / 17.76 / 38.83 / 44.21 / 49.33 / 49.33 s`
  - `policy=2 (0.50)`:  `4.84 / 4.92 / 5.16 / 12.46 / 25.73 / 28.73 / 30.80 / 30.80 s`
  - **`policy=3 (adaptive)`**: `4.83 / 4.92 / 5.15 /` **`10.69 / 15.37 / 18.19 / 21.88 / 21.88 s`**
  - Across all 3 repetitions with zero overlap, **`policy=3` (adaptive)** cuts S3 short `p95` by another **`-36.7%` vs fixed `0.50`** (`-58.9%` vs `0.625`, `-58.1%` vs `policy=0`, `-73.3%` vs `policy=1`) and lowers BG-Decode ITL `p95` to `577.4 ms`, at the cost of `+4.6 s` on Long #1 (`114.79 s` vs `110.21 s`, still `-44.0 s` faster than `policy=0`'s `158.83 s`) and only `+0.26 s` on Long #2 (`148.62 s`, still `-9.2 s` faster than `policy=0`). All three candidates (`policy=2` `0.50` / `0.625`, `policy=3` adaptive) are documented for owner selection; production flags remain unchanged pending approval.

- **Post-Fix Formal Verification of `policy=3` (Adaptive, Strict `{512, 640, 768}` Tiles, `fb_hist[3] == 0` Verified 100%, commit `e39c954`+ — Formal Adoption Basis):**

| Post-Fix Workload Mix (Order-Swapped, `:8404`, GPU 6, `chunk=1024`) | `policy=2` (`0.50`) | **`policy=3` (Adaptive, Post-Fix Strict `{512, 640, 768}`)** | Verified `wsjf` Transitions & `fb_hist [<=512, 640, 768, other]` |
|---|---|---|---|
| **Mix B-osc (2-rep `AB / BA`: `p2→p3`, `p3→p2`, `24` aged short/rep = `n=48` pooled + `118K` + BG)** | `aged_p50 = [22.53, 23.15] s`, `aged_p95 = [39.31, 43.19] s`, `max = [46.16, 43.68] s`, pooled `n=48`: `p50=23.03 / p95=43.19 / max=46.16 s`, Long `[145.03, 146.50] s`, ITL `p95=[614.9, 618.8] ms` | **`aged_p50 = [10.29, 10.31] s` (`-54.3%..-55.5%`)**, **`aged_p95 = [16.36, 16.47] s` (`-58.4%..-61.9%`, `0.11 s` spread)**, pooled `n=48`: **`p50=10.31 (-55.2%) / p95=16.47 (-61.9%) / max=16.69 s (-63.8%)`**, Long `[146.73, 146.80] s` (`+0.30..+1.70 s`, mean `+0.69%`), ITL `p95=[591.4, 589.5] ms` (`-4.3%`) | `p=2`: `split=119`, `fb_hist=[119, 0, 0, 0]` (2/2); **`p=3`: `split=82`, `nfresh_tr=30–31`, `fb_tr=6`, `fb_hist=[5, 9, 68, 0]` (2/2 identical, `other = 0`!)** |
| **Mix D (3-rep `AB / BA / AB`, `118K` aged + `10 × 2.1K` burst @ `t=63s` + BG, `n=30` pooled)** | `bst_p50` med `16.18 [16.15..16.33] s`, `bst_max (n=10)` med `30.64 [30.55..30.79] s`, pooled `n=30`: `p50=16.33 / p90=27.65 / p95=30.64 / max=30.79 s`, Long med `98.91 [98.82..99.08] s`, ITL `p95=766.7–791.8 ms` | **`bst_p50` med `11.08 [10.98..11.08] s` (`-31.5%`)**, **`bst_max (n=10)` med `21.65 [21.55..21.66] s` (`-29.3%`)**, pooled `n=30`: **`p50=11.08 (-32.1%) / p90=18.61 (-32.7%) / p95=21.65 (-29.3%) / max=21.66 s (-29.7%)`**, Long med `99.29 [99.21..99.32] s` (`+0.38 s` = `+0.38%`), ITL `p95=789.4–791.7 ms` | `p=2`: `split=42`, `fb_hist=[42, 0, 0, 0]` (3/3); **`p=3`: `split=30`, `nfresh_tr=10`, `fb_tr=2` (down from `9` pre-fix!), `fb_hist=[4, 4, 22, 0]` (3/3 identical, `other = 0`!)** |

  - **Pre-fix vs Post-fix accounting:** Removing the `budget=1023` rounding bug legitimately returned the unintended `+63 tok` over-allocation (`831 → 768 tok`) back to the aged long prompt as designed, shifting Mix D `bst_max` from `20.73 s → 21.65 s` (`-32.3% → -29.3%`) and Mix B-osc `aged_p95` from `14.87 s → 16.36–16.47 s` (`-65.4% → -58.4%..-61.9%`, pooled `-61.9%`), while **cutting `fb_tr` on Mix D from `9 → 2`** and achieving **`fb_hist[3] == 0`** (`100%` strict `{512, 640, 768}` tiles) across every run with `<= 0.11 s` spread.

- **Historical Pre-Fix Reference (*pre-`e39c954` bug-included reference*: `budget=1023` under `n_decode >= 1` floored `fresh_budget` to `576/704/831` in `fb_hist[3]` `"other"` — retained for auditability only, NOT used as adoption basis):**

| Pre-Fix Reference Mix (Bug-Included `576/704/831`, `:8404`, GPU 6) | `policy=2` (`0.50`) | `policy=3` (Pre-Fix Bug-Included Reference) | Pre-Fix `wsjf` Note |
|---|---|---|---|
| **Mix A (`36 × 631 tok` + `118K` + BG, single-run ref)** | Short `p50=2.84 / p95=4.13 / max=4.26 s`, Long `88.22 s`, ITL `785.8/809.0 ms` | Short `p50=2.80 / p95=4.16 / max=4.16 s`, Long `89.34 s` (`+1.1 s`, within single-run variance), ITL `790.9/815.6 ms` | Pre-fix single-run ref |
| **Mix B (`32 × 2.1K` 2.2s + `118K` + BG, 3-rep `AB/BA/AB`)** | Short `p95` med `5.98 [5.72..5.99] s` (pooled `n=96`: `p50=3.53 / p95=5.98 s`), Long `111.40 [110.19..111.42] s` | Short `p95` med `6.00 [5.95..6.02] s` (pooled `n=96`: `p50=3.54 / p95=6.00 s`), Long `111.42 [111.26..111.44] s` | `21` split steps, `nfresh_tr=9` (low contention → exact tie; earlier single-run `-10%` was noise) |
| **Mix B-osc (single-run, pre-fix ref)** | Aged `p50=23.11 / p95=42.95 / max=46.84 s`, Long `146.45 s` | Aged `p50=9.55 / p95=14.87 (-65.4%) / max=15.15 s`, Long `146.66 s` | Pre-fix (`831` tok bug); superseded by 2-rep post-fix above (`-61.9%` pooled) |
| **Mix C (`82.8K` solo long prompt, single-run)** | `49.85 s` | `49.86 s` (`+0.01 s`) | Zero overhead |
| **Mix D (3-rep `AB/BA/AB`, pre-fix ref)** | `bst_p50` med `16.22 s`, `bst_max` med `30.63 s`, Long `98.90 s` | `bst_p50` med `10.16 s (-37.4%)`, `bst_max` med `20.73 s (-32.3%)`, Long `99.16 s` | Pre-fix (`831` tok bug, `fb_tr=9`); superseded by 3-rep post-fix above (`-29.3%` max / `-31.5%` p50) |

![Post-Fix policy=3 Verification (Mix D 3-rep & Mix B-osc 2-rep, Strict {512,640,768} Tiles)](figures/fig_blog1_postfix_policy3.png)

![1023-Token Rounding Bug Fix & GPU 7 VRAM / 96.9% KV Pool Decision Chart](figures/fig_blog2_bug_and_vram.png)

![Independent 2-Scheduler Monitoring & Write-Ahead Cooldown Crash-Safety](figures/fig_blog3_writeahead_monitor.png)

![S3 Synthetic Scenario Short-TTFT CDF (n=72, 3 reps of 24 prompts — pre-fix ref, NOT live traffic) & Long TTFT Comparison](figures/fig_s3_short_ttft_cdf.png)

### 5.2 Exact GPU 7 Effective VRAM Budget for `HOUSHO_MUSE_KV_GLOBAL_PAGES` Expansion (Decision Material Only — Prod Unchanged)

> **Live status note (`2026-12-30T20:09Z`, `22.84 h` uptime):** Production `:8400` is **actively firing `KV_GLOBAL_UTIL:96.9%>=85%`** (`16,480 / 17,000` global pages in use, `max_tok = 257,151`, `mem_defers = 23`, `mem_waits = 1`, `evictions = 0`, GPU 7 free VRAM `25,008 MiB` / `24.4 GiB`). Only `520` pages (`33K` positions) remain before hitting `100%` of the configured `17,000`-page cap. This active alert is included as a live decision input for whether to expand `HOUSHO_MUSE_KV_GLOBAL_PAGES` on the next scheduled restart.

Derived from `telemetry.csv` (`118,694` samples over `16.5 h` on GPU 7), `nvidia-smi`, `/v1/stats`, and `src/native/cuda/muse_{model,attn}.cu`:

| Budget Component (GPU 7 `A100 80GB`) | Exact Value (`MiB` / `GiB`) | Source / Basis |
|---|---:|---|
| Physical GPU 7 VRAM | **`+81,920 MiB`** (`80.00 GiB`) | `nvidia-smi -i 7` |
| Current `housho-8400` peak (`17,000` global pages = `13,812.5 MiB`) | `-30,540 MiB` (`29.82 GiB`) | `telemetry.csv` max (`30,256–30,540 MiB`) |
| Co-resident Haru (2 procs: `12,742 + 12,836 MiB`) + sys peak | `-28,618 MiB` (`27.95 GiB`) | `telemetry.csv` max (`26,372–28,618 MiB`, `+2,246 MiB` observed spike!) |
| Rollback `fast` score WS (`276 MiB`) + concurrent prefill/decode scratch (`512 MiB`) | `-788 MiB` (`0.77 GiB`) | `HOUSHO_MUSE_ATTN_WS_MB=272` + `g_tc` / batch scratch |
| Allocator fragmentation + per-session tail-page rounding (`~20 × 0.81 MiB` + Haru CUDA cache) | `-1,024 MiB` (`1.00 GiB`) | Conservative fragmentation reserve |
| Agreed free-VRAM rollback floor (`2.0 GiB`) + Haru future burst reserve (`2.0 GiB`) | `-4,096 MiB` (`4.00 GiB`) | `docs/muse-tc-ops.md` Criterion 4 + safety buffer |
| **Effective Available VRAM for Additional Global KV Pages** | **`16,854 MiB` (`16.46 GiB`)** | Net headroom after all deductions |

- **Exact cost per global KV page:** `64 pos × 13 Full-Attn layers × 2 (K,V) × 2 (NKV) × 128 (HD) × 2 B (FP16)` = **`851,968 B` (`832 KiB` = `0.8125 MiB` / page)** (`+1,000 pages = +812.5 MiB = +64,000 positions`).
- **Candidate expansion options (for owner decision; prod remains `17,000` until approved):**
  - **Option A (Conservative, recommended): `17,000 → 24,000` pages (`+7,000` pages / `+448K` pos → `1.536M` pos total)**: costs **`+5,687.5 MiB` (`+5.55 GiB`)** (33.7% of effective headroom), leaving **`11.2 GiB` effective reserve** (`17.1 GiB` physical free even at Haru's observed peak); drops current `978K`-token utilization from **`90.0% → 63.7%`** (well below the `85%` alert threshold).
  - **Option B (Medium): `17,000 → 28,000` pages (`+11,000` pages / `+704K` pos → `1.792M` pos total)**: costs **`+8,937.5 MiB` (`+8.73 GiB`)**, leaving **`7.9 GiB` effective reserve** (`13.8 GiB` physical free at Haru peak); drops `978K`-token utilization to **`54.6%`**.
  - **Upper bound caution:** `> 32,000` pages (`+12.2 GiB+`) pushes effective reserve below `5 GiB` and is not recommended while Haru co-resides on GPU 7.

- **Combined Decision Matrix (`HOUSHO_MUSE_KV_GLOBAL_PAGES` × `--prefill-policy`, GPU 7 `:8400`, `policy=2/3` add `+0 MiB` VRAM):**

| Global KV Pages (Capacity) | Policy (`0` / `2 [0.50]` / `3 [adaptive]`) | Added VRAM | Effective VRAM Reserve Remaining | Physical Free @ Haru Peak | Util @ `16,480` Pages (`20:09Z`) |
|---|---|---:|---:|---:|---:|
| `17,000` (`1.088M` pos, current) | `policy=0 / 2 / 3` (`+0 MiB`) | `+0.00 GiB` | `16.46 GiB` | `22.76 GiB` | **`96.9%` (ALERTING)** |
| **Option A: `24,000` (`1.536M` pos)** | `policy=0 / 2 / 3` (`+0 MiB`) | `+5.55 GiB` | **`10.90 GiB`** | **`17.20 GiB`** | **`68.7%` (OK)** |
| **Option B: `28,000` (`1.792M` pos)** | `policy=0 / 2 / 3` (`+0 MiB`) | `+8.73 GiB` | **`7.73 GiB`** | **`14.03 GiB`** | **`58.9%` (OK)** |

## 6. Read-Only Security Record: `glibc` & `LANG`/`NLSPATH` Surface (`2026-12-30`, No System Updates Performed)

Per security advisory (`CVE-2026-136270`), **no package upgrades or config changes** were made; read-only inspection results recorded for the security owner:

| Host | OS & `libc6` Version (`CVE-2026-136270` changelog hits) | `sshd_config` Env Acceptance | Runtime Env (`housho-serve` / shell) | `sudo -n true` |
|---|---|---|---|---|
| **`tsuginosuke`** | Ubuntu 22.04.5 LTS / `2.35-0ubuntu3.20` | `/etc/ssh/sshd_config:113`: **`AcceptEnv LANG LC_*`** (no `NLSPATH`, no `PermitUserEnvironment`) | Non-root `uid=1000(shi3z)`, `LANG=en_US.UTF-8`, `NLSPATH` unset (`PID 1663363, 1663365`) | *(not invoked)* |
| **`gx10-b872`** | Ubuntu 24.04.4 LTS / `2.39-0ubuntu8.7` (`0` hits) | `/etc/ssh/sshd_config:121`: **`AcceptEnv LANG LC_*`** (no `NLSPATH`, no `PermitUserEnvironment`) | Non-root `uid=1000(shi3z)`, `LANG=en_US.utf8`, `NLSPATH` unset | `sudo 不可` |

- **Exposure note:** Both hosts accept `LANG`/`LC_*` over SSH (`AcceptEnv LANG LC_*`) and allow local shell modification of `LANG`/`NLSPATH` by standard Linux semantics; operators should avoid unnecessary `LANG`/`LC_*`/`NLSPATH` overrides until the security owner applies the OS patch with owner approval.
