#!/usr/bin/env python3
"""Production telemetry monitor for housho-serve (:8400 / :8402) under HOUSHO_MUSE_ATTN=tc.
Features:
  - TTFT & queue-wait p50/p95/p99/max + >15s tail bucket breakdown
  - Global/local KV pool utilization with hysteresis (fire >=85% x2 sustain, clear <80%)
  - Monotonic counter delta tracking (mem_waits / evictions / kv_stalls) with restart reset
    (uptime_h drop or counter reset never produces negative delta)
  - POSIX atomic state file writes (temp + flush + fsync + os.replace + dir fsync)
  - Explicit corrupt-JSON handling:
      * poll mode quarantines corrupt file (*.corrupt.<ts>), fires STATE_FILE_CORRUPT alert, recovers cleanly
      * --check-freshness exits 3 (STALE_MONITOR) on missing/corrupt/expired state
  - Closed-loop notification (`--notify`) via cf-mail to info@aiarcade.club
    (Cc: shi3z@zelpm.com, 灯さん) with independent cooldown state file so stale-monitor
    notifications work even when the main state file is missing or corrupt.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PORTS = [(8400, 7, "housho-code"), (8402, 6, "zelpm-site")]
NODE_BIN = "/home/shi3z/.nvm/versions/node/v20.19.6/bin/node"
CFMAIL_BRIDGE = "/home/shi3z/.cf-mail/session-bridge.mjs"
CFMAIL_ENV = "/home/shi3z/.cf-mail/tsuginosuke-a100-80gb-pcie-p5lm.env"
CFMAIL_FROM = "tsuginosuke-a100-80gb-pcie-p5lm@aiarcade.club"
CFMAIL_TO = "info@aiarcade.club"
CFMAIL_CC = "shi3z@zelpm.com,tsuginosuke-a100-80gb-pcie-36du@aiarcade.club"


def atomic_write_json(path: Path, data: dict) -> None:
    """Crash-safe POSIX atomic JSON write (temp file + flush + fsync + os.replace + dir fsync)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def load_state_checked(state_path: Path, quarantine_on_corrupt: bool = False) -> tuple[dict, str | None]:
    """Load JSON state file. Returns (state_dict, corrupt_reason_or_None)."""
    if not state_path.exists():
        return {}, None
    try:
        raw = state_path.read_text(encoding="utf-8")
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("top-level JSON is not an object")
        return obj, None
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"
        if quarantine_on_corrupt:
            ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup = state_path.with_name(f"{state_path.name}.corrupt.{ts}")
            try:
                os.replace(state_path, backup)
                reason = f"{reason} (quarantined to {backup.name})"
            except OSError:
                pass
        return {}, reason


def send_alert_mail(
    subject: str,
    body: str,
    notify_key: str,
    notify_state_path: Path,
    cooldown_sec: int = 3600,
    dry_run: bool = False,
    now_epoch: float | None = None,
) -> tuple[bool, str]:
    """Send alert via cf-mail with write-ahead atomic cooldown state.
    - Dual-corruption policy (Fail-Open): if notify_state_path is missing or corrupt,
      quarantine the corrupt file, allow at most ONE alert emission, and atomically write
      the new cooldown timestamp BEFORE invoking mail transport (write-ahead).
    - Crash-safety: if the process crashes right after mail emission (or before main state
      is updated), the write-ahead cooldown is already fsynced on disk so the next poll
      will NOT emit a second duplicate. If mail transport fails cleanly (rc!=0), the
      previous timestamp is restored so the next poll can retry.
    """
    now = time.time() if now_epoch is None else float(now_epoch)
    nst, n_corrupt = load_state_checked(notify_state_path, quarantine_on_corrupt=True)
    last_sent = float(nst.get(notify_key, 0.0))
    if last_sent > 0.0 and (now - last_sent) < cooldown_sec:
        rem = int(cooldown_sec - (now - last_sent))
        return False, f"NOTIFY_COOLDOWN({notify_key}, {rem}s remaining)"
    note = f", notify_state_recovered={n_corrupt}" if n_corrupt else ""

    # Write-ahead atomic persistence BEFORE sending so a post-send crash cannot cause duplicate storms
    prev_val = nst.get(notify_key)
    nst[notify_key] = round(now, 2)
    atomic_write_json(notify_state_path, nst)

    if dry_run:
        return True, f"NOTIFY_DRY_RUN(to={CFMAIL_TO}, cc={CFMAIL_CC}, subject={subject}{note})"

    env = os.environ.copy()
    env["PATH"] = f"/home/shi3z/.nvm/versions/node/v20.19.6/bin:{env.get('PATH', '')}"
    if Path(CFMAIL_ENV).exists():
        for line in Path(CFMAIL_ENV).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")

    cmd = [NODE_BIN, CFMAIL_BRIDGE, "send", CFMAIL_FROM, CFMAIL_TO, subject, "--cc", CFMAIL_CC]
    try:
        r = subprocess.run(cmd, input=body, text=True, env=env, capture_output=True, timeout=30)
    except subprocess.TimeoutExpired:
        # Mail server may already have queued the message -> keep write-ahead cooldown to prevent duplicate storms
        return False, f"NOTIFY_TIMEOUT(cooldown_kept=True{note})"
    if r.returncode != 0:
        # Transport failed cleanly (mail not sent) -> roll back write-ahead timestamp so next poll retries
        if prev_val is None:
            nst.pop(notify_key, None)
        else:
            nst[notify_key] = prev_val
        atomic_write_json(notify_state_path, nst)
        return False, f"NOTIFY_FAILED(rc={r.returncode}, err={r.stderr.strip()[:160]})"
    return True, f"NOTIFY_SENT({r.stdout.strip()}{note})"


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def hist_percentile(counts: list, edges: list, q: float, max_val: float) -> float:
    total = sum(counts)
    if total <= 0 or not edges:
        return 0.0
    target = total * q
    cum = 0
    for i, c in enumerate(counts):
        prev = cum
        cum += c
        if cum >= target:
            lo = 0.0 if i == 0 else float(edges[i - 1])
            hi = float(edges[i]) if i < len(edges) else max(float(edges[-1]), max_val)
            frac = (target - prev) / c if c > 0 else 0.0
            est = lo + frac * (hi - lo)
            return min(est, max_val) if max_val > 0.0 else est
    return max_val


def ttft_tail_buckets(counts: list, edges: list) -> dict:
    out = {}
    for i, c in enumerate(counts):
        if not c:
            continue
        lo = 0.0 if i == 0 else float(edges[i - 1])
        if lo >= 15.0:
            hi = float(edges[i]) if i < len(edges) else float("inf")
            key = f"{lo:.1f}-{hi:.1f}s" if hi != float("inf") else f">{lo:.1f}s"
            out[key] = int(c)
    return out


def query_gpu(idx: int) -> dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(idx),
            "--query-gpu=utilization.gpu,memory.used,memory.free,temperature.gpu,clocks.sm,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "util_pct": int(parts[0]),
        "mem_used_mib": int(parts[1]),
        "mem_free_mib": int(parts[2]),
        "temp_c": int(parts[3]),
        "sm_clock_mhz": int(parts[4]),
        "power_w": float(parts[5]),
    }


def evaluate_alerts_with_state(
    rec: dict,
    pstate: dict,
    kv_hi: float = 85.0,
    kv_lo: float = 80.0,
    kv_sustain: int = 2,
    vram_lo_mib: int = 2048,
    vram_clear_mib: int = 3072,
    now_epoch: float | None = None,
) -> tuple[list, list, dict]:
    now = time.time() if now_epoch is None else float(now_epoch)
    st = {
        "kv_active": bool(pstate.get("kv_active", False)),
        "kv_streak": int(pstate.get("kv_streak", 0)),
        "kv_ge85_since_epoch": pstate.get("kv_ge85_since_epoch"),
        "kv_ge95_since_epoch": pstate.get("kv_ge95_since_epoch"),
        "vram_active": bool(pstate.get("vram_active", False)),
        "prev_uptime_h": pstate.get("prev_uptime_h"),
        "prev_mem_waits": pstate.get("prev_mem_waits"),
        "prev_evictions": pstate.get("prev_evictions"),
        "prev_kv_stalls": pstate.get("prev_kv_stalls"),
        "restart_count": int(pstate.get("restart_count", 0)),
        "fire_counts": dict(
            pstate.get(
                "fire_counts",
                {"kv_global_util": 0, "mem_waits": 0, "evictions": 0, "kv_stalls": 0, "low_vram": 0, "tool_malformed": 0},
            )
        ),
    }
    for k in ("kv_global_util", "mem_waits", "evictions", "kv_stalls", "low_vram", "tool_malformed"):
        st["fire_counts"].setdefault(k, 0)

    cur_up = rec.get("uptime_h")
    restarted = False
    if cur_up is not None and st["prev_uptime_h"] is not None and float(cur_up) + 1e-4 < float(st["prev_uptime_h"]):
        restarted = True
    if not restarted:
        for field, prev_key in (
            ("mem_waits", "prev_mem_waits"),
            ("evictions", "prev_evictions"),
            ("kv_compute_stalls", "prev_kv_stalls"),
        ):
            if st[prev_key] is not None and int(rec.get(field, 0)) < int(st[prev_key]):
                restarted = True
                break
    if cur_up is not None:
        st["prev_uptime_h"] = float(cur_up)
    if restarted:
        st["restart_count"] += 1
        st["kv_active"] = False
        st["kv_streak"] = 0
        st["kv_ge85_since_epoch"] = None
        st["kv_ge95_since_epoch"] = None
        st["vram_active"] = False

    rec["server_restarted"] = restarted
    rec["restart_count"] = st["restart_count"]

    active = []
    new_alerts = []

    g_pct = float(rec.get("kv_global_util_pct", 0.0))
    g_used = int(rec.get("kv_global_pages_used", 0) or 0)
    g_tot = int(rec.get("kv_global_pages_total", 0) or 0)
    if g_tot > 0 and g_pct == 0.0 and g_used > 0:
        g_pct = round(100.0 * g_used / g_tot, 1)

    if g_pct >= kv_hi:
        if st["kv_ge85_since_epoch"] is None:
            st["kv_ge85_since_epoch"] = round(now, 2)
        kv_ge85_min = round(max(0.0, now - float(st["kv_ge85_since_epoch"])) / 60.0, 1)
    else:
        st["kv_ge85_since_epoch"] = None
        kv_ge85_min = 0.0
    if g_pct >= 95.0:
        if st["kv_ge95_since_epoch"] is None:
            st["kv_ge95_since_epoch"] = round(now, 2)
        kv_ge95_min = round(max(0.0, now - float(st["kv_ge95_since_epoch"])) / 60.0, 1)
    else:
        st["kv_ge95_since_epoch"] = None
        kv_ge95_min = 0.0
    rec["kv_ge85_min"] = kv_ge85_min
    rec["kv_ge95_min"] = kv_ge95_min
    page_tag = f"({g_used}/{g_tot}p)" if g_tot > 0 else ""
    clear_tag = f"<{kv_lo:.0f}%({int(round(g_tot * kv_lo / 100.0))}p)" if g_tot > 0 else f"<{kv_lo:.0f}%"
    if not st["kv_active"]:
        if g_pct >= kv_hi:
            st["kv_streak"] += 1
            if st["kv_streak"] >= kv_sustain:
                st["kv_active"] = True
                st["fire_counts"]["kv_global_util"] += 1
                new_alerts.append(
                    f"KV_GLOBAL_UTIL:{g_pct}%{page_tag}>={kv_hi:.0f}%(fire#{st['fire_counts']['kv_global_util']})"
                )
        else:
            st["kv_streak"] = 0
    else:
        if g_pct < kv_lo:
            st["kv_active"] = False
            st["kv_streak"] = 0
    if st["kv_active"]:
        active.append(f"KV_GLOBAL_UTIL:{g_pct}%{page_tag}>={kv_hi:.0f}%(clear{clear_tag})")

    free_mib = int(rec.get("gpu", {}).get("mem_free_mib", 999999))
    if not st["vram_active"]:
        if free_mib < vram_lo_mib:
            st["vram_active"] = True
            st["fire_counts"]["low_vram"] += 1
            new_alerts.append(f"LOW_FREE_VRAM:{free_mib}MiB<{vram_lo_mib}MiB")
    else:
        if free_mib >= vram_clear_mib:
            st["vram_active"] = False
    if st["vram_active"]:
        active.append(f"LOW_FREE_VRAM:{free_mib}MiB<{vram_lo_mib}MiB")

    def check_delta(field: str, prev_key: str, count_key: str, tag: str) -> int:
        cur = max(0, int(rec.get(field, 0)))
        prev = st[prev_key]
        if prev is None or restarted or cur < int(prev):
            delta = cur
        else:
            delta = cur - int(prev)
        st[prev_key] = cur
        if delta > 0:
            st["fire_counts"][count_key] += 1
            msg = f"{tag}:+{delta}(total={cur},fire#{st['fire_counts'][count_key]})"
            new_alerts.append(msg)
            active.append(msg)
        return delta

    rec["mem_waits_delta"] = check_delta("mem_waits", "prev_mem_waits", "mem_waits", "MEM_WAITS")
    rec["evictions_delta"] = check_delta("evictions", "prev_evictions", "evictions", "EVICTIONS")
    rec["kv_stalls_delta"] = check_delta("kv_compute_stalls", "prev_kv_stalls", "kv_stalls", "KV_STALLS")

    tc_pct = rec.get("tool_call_malformed_pct")
    if tc_pct is not None:
        denom = int(rec.get("tool_calls_parsed") or 0) + int(rec.get("tool_calls_malformed") or 0)
        if denom >= 20 and float(tc_pct) >= 3.0:
            st["fire_counts"]["tool_malformed"] += 1
            msg = f"TOOL_MALFORMED:{tc_pct}%>=3%"
            new_alerts.append(msg)
            active.append(msg)

    rec["kv_streak"] = st["kv_streak"]
    rec["active_alerts"] = active
    rec["new_alerts"] = new_alerts
    rec["alerts"] = active
    rec["alert_fire_counts"] = dict(st["fire_counts"])
    return active, new_alerts, st


def check_freshness(state_path: Path, max_age_sec: int, now_epoch: float | None = None) -> tuple[int, str]:
    now = time.time() if now_epoch is None else float(now_epoch)
    if not state_path.exists():
        return 3, f"STALE_MONITOR: state file missing ({state_path})"
    st, corrupt = load_state_checked(state_path, quarantine_on_corrupt=False)
    if corrupt is not None:
        return 3, f"STALE_MONITOR: corrupt state file ({corrupt})"
    last_ep = float(st.get("last_poll_epoch", 0.0))
    last_utc = st.get("last_poll_utc", "unknown")
    age = now - last_ep
    if last_ep <= 0.0 or age > max_age_sec:
        return 3, f"STALE_MONITOR: last_poll={last_utc} age={age:.1f}s > max_age={max_age_sec}s"
    return 0, f"FRESH_MONITOR: last_poll={last_utc} age={age:.1f}s <= max_age={max_age_sec}s"


def format_alert_line(p: dict) -> str:
    """Format single-port alert line including KV sustained duration and queue depth."""
    g_used = p.get("kv_global_pages_used")
    g_tot = p.get("kv_global_pages_total")
    kv_pages = f"({g_used}/{g_tot}p)" if g_tot else ""
    sustain = f"sustain[>=85%={p.get('kv_ge85_min', 0.0):.1f}m,>=95%={p.get('kv_ge95_min', 0.0):.1f}m]"
    queue = (
        f"queue[busy={p.get('busy', 0)}/{p.get('contexts', 0)},"
        f"mem_waiting={p.get('mem_waiting', 0)},"
        f"mem_deferred={p.get('mem_deferred', 0)},"
        f"qwait_max={p.get('queue_wait_max_s', 0.0)}s]"
    )
    return (
        f":{p['port']} ({p['role']}) new={p['new_alerts']} "
        f"kv={p.get('kv_global_util_pct')}%{kv_pages} {sustain} {queue} "
        f"fires={p.get('alert_fire_counts')}"
    )


def collect_port(
    port: int,
    gpu_idx: int,
    role: str,
    pstate: dict,
    kv_hi: float,
    kv_lo: float,
    kv_sustain: int,
    now_epoch: float | None = None,
) -> tuple[dict, dict]:
    rec = {"port": port, "gpu": gpu_idx, "role": role, "ok": False, "alerts": [], "active_alerts": [], "new_alerts": []}
    try:
        st = fetch_json(f"http://127.0.0.1:{port}/v1/stats")
        lv = fetch_json(f"http://127.0.0.1:{port}/v1/live")
        gpu = query_gpu(gpu_idx)
        ctxs = lv.get("contexts", [])
        busy_ctxs = [c for c in ctxs if c.get("decoding") or c.get("job") or c.get("owner", {}).get("busy")]
        busy = len(busy_ctxs)
        max_ctx_eval = max((int(c.get("evaluated", 0)) for c in ctxs), default=0)
        busy_ctx_evals = sorted((int(c.get("evaluated", 0)) for c in busy_ctxs), reverse=True)
        chat = st.get("chat", {})
        ttft_cnt = max(1, int(st.get("ttft_count", 0)))
        ttft_max = float(st.get("ttft_max_s", 0.0))
        q_max = float(st.get("queue_wait_max_s", 0.0))
        edges = st.get("wait_hist_edges_s", [])
        th = st.get("ttft_hist", [])
        qh = st.get("queue_wait_hist", [])
        dec_steps = max(1, int(st.get("pure_decode_steps", 0)))
        pre_s = float(st.get("prefill_only_step_s", 0.0))
        pre_tok = int(st.get("prefill_tokens", 0))
        mem = st.get("memory", {})
        pools = mem.get("kv_pools", {})
        gp = pools.get("global", {})
        lp = pools.get("local", {})
        g_used = int(gp.get("gpu_pages_in_use", 0))
        g_tot = int(gp.get("pages_total", 0))
        g_pct = round(100.0 * g_used / g_tot, 1) if g_tot > 0 else 0.0
        l_used = int(lp.get("gpu_pages_in_use", 0))
        l_tot = int(lp.get("pages_total", 0))
        l_pct = round(100.0 * l_used / l_tot, 1) if l_tot > 0 else 0.0

        tc_parsed = chat.get("tool_calls_parsed")
        tc_malformed = chat.get("tool_calls_malformed")
        tc_truncated = chat.get("tool_calls_truncated")
        tc_fail_pct = None
        if tc_parsed is not None and tc_malformed is not None:
            denom = int(tc_parsed) + int(tc_malformed)
            tc_fail_pct = round(100.0 * int(tc_malformed) / denom, 2) if denom > 0 else 0.0

        rec.update(
            {
                "ok": True,
                "uptime_h": round(float(st.get("uptime_s", 0.0)) / 3600.0, 2),
                "contexts": len(ctxs),
                "busy": busy,
                "max_ctx_evaluated_tokens": max_ctx_eval,
                "busy_ctx_evaluated_tokens": busy_ctx_evals,
                "requests": int(chat.get("requests", 0)),
                "cancelled": int(chat.get("cancelled", 0)),
                "continued_in_place": int(chat.get("continued_in_place", 0)),
                "started_again": int(chat.get("started_again", 0)),
                "prefill_tokens": pre_tok,
                "prefill_tok_s": round(pre_tok / pre_s, 1) if pre_s > 0.1 else 0.0,
                "decode_tokens": int(st.get("decode_tokens", 0)),
                "decode_ms_per_step": round(float(st.get("pure_decode_step_s", 0.0)) * 1000.0 / dec_steps, 2),
                "ttft_count": int(st.get("ttft_count", 0)),
                "ttft_mean_s": round(float(st.get("ttft_sum_s", 0.0)) / ttft_cnt, 2),
                "ttft_p50_s": round(hist_percentile(th, edges, 0.50, ttft_max), 2),
                "ttft_p95_s": round(hist_percentile(th, edges, 0.95, ttft_max), 2),
                "ttft_p99_s": round(hist_percentile(th, edges, 0.99, ttft_max), 2),
                "ttft_max_s": round(ttft_max, 2),
                "ttft_tail_gt15s": ttft_tail_buckets(th, edges),
                "queue_wait_p95_s": round(hist_percentile(qh, edges, 0.95, q_max), 3),
                "queue_wait_p99_s": round(hist_percentile(qh, edges, 0.99, q_max), 3),
                "queue_wait_max_s": round(q_max, 3),
                "kv_global_pages_used": g_used,
                "kv_global_pages_total": g_tot,
                "kv_global_util_pct": g_pct,
                "kv_local_util_pct": l_pct,
                "tool_calls_parsed": tc_parsed,
                "tool_calls_malformed": tc_malformed,
                "tool_calls_truncated": tc_truncated,
                "tool_call_malformed_pct": tc_fail_pct,
                "wsjf_split_steps": st.get("wsjf_split_steps"),
                "wsjf_nfresh_transitions": st.get("wsjf_nfresh_transitions"),
                "wsjf_fb_transitions": st.get("wsjf_fb_transitions"),
                "wsjf_fb_hist": st.get("wsjf_fb_hist"),
                "generated": chat.get("generated", {}),
                "mem_defers": int(st.get("mem_defers", 0)),
                "mem_deferred": int(st.get("mem_deferred", 0)),
                "mem_waits": int(st.get("mem_waits", 0)),
                "mem_waiting": int(st.get("mem_waiting", 0)),
                "evictions": int(mem.get("evictions", 0)),
                "kv_compute_stalls": int(st.get("kv_compute_stalls", 0)),
                "vram_proc_mib": int(st.get("gpu_process_used", 0)) // 1048576,
                "vram_peak_mib": int(st.get("gpu_peak_process_used", 0)) // 1048576,
                "gpu": gpu,
            }
        )
        _, _, new_pstate = evaluate_alerts_with_state(
            rec, pstate, kv_hi=kv_hi, kv_lo=kv_lo, kv_sustain=kv_sustain, now_epoch=now_epoch
        )
        return rec, new_pstate
    except Exception as e:
        rec["error"] = str(e)
        rec["alerts"] = [f"ENDPOINT_ERROR:{e}"]
        rec["active_alerts"] = list(rec["alerts"])
        rec["new_alerts"] = list(rec["alerts"])
        return rec, pstate


def self_test() -> int:
    """Verify hysteresis, restart reset, atomic write, corrupt JSON handling, freshness check, and notify cooldown."""
    st = {}
    seq = [
        (1.0, 84.0, 0, False, False, 0, 0, 0, False),
        (2.0, 85.5, 0, False, False, 0, 0, 0, False),
        (3.0, 86.0, 5, True,  True,  1, 5, 1, False),
        (4.0, 82.0, 5, True,  False, 1, 0, 1, False),
        (0.1, 10.0, 0, False, False, 1, 0, 1, True),
        (0.2, 85.0, 0, False, False, 1, 0, 1, False),
        (0.3, 86.0, 2, True,  True,  2, 2, 2, False),
        (0.05, 5.0, 1, False, False, 2, 1, 3, True),
    ]
    for idx, (up, g_pct, mw, exp_kv_act, exp_kv_new, exp_kv_cnt, exp_mw_d, exp_mw_cnt, exp_rst) in enumerate(seq):
        rec = {"uptime_h": up, "kv_global_util_pct": g_pct, "mem_waits": mw, "evictions": 0, "kv_compute_stalls": 0, "gpu": {"mem_free_mib": 25000}}
        active, new_a, st = evaluate_alerts_with_state(rec, st, kv_hi=85.0, kv_lo=80.0, kv_sustain=2)
        assert rec["mem_waits_delta"] == exp_mw_d and rec["mem_waits_delta"] >= 0
        assert rec["server_restarted"] == exp_rst
        assert any(a.startswith("KV_GLOBAL_UTIL:") for a in active) == exp_kv_act
        assert any(a.startswith("KV_GLOBAL_UTIL:") for a in new_a) == exp_kv_new
        assert st["fire_counts"]["kv_global_util"] == exp_kv_cnt
        assert st["fire_counts"]["mem_waits"] == exp_mw_cnt
    assert st["restart_count"] == 2

    # Atomic write + corrupt JSON + freshness + notify cooldown tests
    tmp_dir = Path("/tmp/muse-tc-selftest")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_st = tmp_dir / "state.json"
    tmp_nst = tmp_dir / "notify.json"
    try:
        # 1. Atomic write leaves no .tmp files and reads cleanly
        atomic_write_json(tmp_st, {"last_poll_epoch": 1000.0, "last_poll_utc": "2026-12-30T00:00:00Z"})
        assert not list(tmp_dir.glob("*.tmp.*")), "leftover tmp file after atomic write"
        rc_ok, _ = check_freshness(tmp_st, max_age_sec=900, now_epoch=1500.0)
        rc_stale, _ = check_freshness(tmp_st, max_age_sec=900, now_epoch=2500.0)
        assert rc_ok == 0 and rc_stale == 3

        # 2. Truncated / corrupt JSON -> freshness returns exit 3; poll quarantines file and reports corrupt reason
        tmp_st.write_text('{"last_poll_epoch": 1000.0, "broken": ', encoding="utf-8")
        rc_corrupt, msg_corrupt = check_freshness(tmp_st, max_age_sec=900, now_epoch=1010.0)
        assert rc_corrupt == 3 and "corrupt" in msg_corrupt, f"unexpected corrupt freshness: {rc_corrupt} {msg_corrupt}"
        loaded, reason = load_state_checked(tmp_st, quarantine_on_corrupt=True)
        assert loaded == {} and reason is not None and "quarantined" in reason
        assert list(tmp_dir.glob("state.json.corrupt.*")), "corrupt state file was not quarantined"

        # 3. Notify dry-run + cooldown suppression
        sent1, m1 = send_alert_mail("subj", "body", "stale", tmp_nst, cooldown_sec=3600, dry_run=True, now_epoch=5000.0)
        sent2, m2 = send_alert_mail("subj", "body", "stale", tmp_nst, cooldown_sec=3600, dry_run=True, now_epoch=5100.0)
        sent3, m3 = send_alert_mail("subj", "body", "stale", tmp_nst, cooldown_sec=3600, dry_run=True, now_epoch=8700.0)
        assert sent1 and (not sent2) and sent3, f"cooldown mismatch: {m1} / {m2} / {m3}"

        # 4. End-to-end corrupt-JSON recovery MUST NOT re-send duplicate port alert when independent notify cooldown is active
        # Simulate prior alert already sent at t=10000 for "new_alerts"
        s_init, _ = send_alert_mail("prior", "body", "new_alerts", tmp_nst, cooldown_sec=3600, dry_run=True, now_epoch=10000.0)
        assert s_init
        # Corrupt the main state file while notify state file remains intact
        tmp_st.write_text('{"last_poll_epoch": 10000, "ports": {TRUNCATED', encoding="utf-8")
        rec_state, creason = load_state_checked(tmp_st, quarantine_on_corrupt=True)
        assert rec_state == {} and creason is not None
        # Recovery poll #1 sees existing mem_waits=5 and kv=90%: port new_alerts fires internally,
        # but independent notify-state.json suppresses duplicate "new_alerts" notification within cooldown!
        r1 = {"uptime_h": 18.0, "kv_global_util_pct": 90.0, "mem_waits": 5, "evictions": 0, "kv_compute_stalls": 0, "gpu": {"mem_free_mib": 25000}}
        _, new1, p_after1 = evaluate_alerts_with_state(r1, rec_state)
        assert new1  # mem_waits=5 re-evaluated on blank state
        s_dup1, m_dup1 = send_alert_mail("dup1", "body", "new_alerts", tmp_nst, cooldown_sec=3600, dry_run=True, now_epoch=10300.0)
        assert not s_dup1 and "NOTIFY_COOLDOWN" in m_dup1, f"expected cooldown suppression after corrupt recovery: {m_dup1}"
        # Recovery poll #2 (next 5-min tick): mem_waits delta=0 (quiet), KV re-latches on streak=2 -> STILL suppressed by cooldown!
        r2 = {"uptime_h": 18.1, "kv_global_util_pct": 90.0, "mem_waits": 5, "evictions": 0, "kv_compute_stalls": 0, "gpu": {"mem_free_mib": 25000}}
        _, new2, _ = evaluate_alerts_with_state(r2, p_after1)
        assert r2["mem_waits_delta"] == 0 and any(a.startswith("KV_GLOBAL_UTIL:") for a in new2)
        s_dup2, m_dup2 = send_alert_mail("dup2", "body", "new_alerts", tmp_nst, cooldown_sec=3600, dry_run=True, now_epoch=10600.0)
        assert not s_dup2 and "NOTIFY_COOLDOWN" in m_dup2, f"expected cooldown suppression on poll#2 after corrupt recovery: {m_dup2}"

        # 5. Dual corruption / simultaneous loss (BOTH state.json AND notify-state.json corrupt or missing):
        #    Fail-Open policy: quarantine corrupt notify-state, permit ONE re-emission (no silent failure),
        #    atomically recreate notify-state, and immediately re-engage cooldown on the next poll!
        tmp_st.write_text("{CORRUPT_MAIN", encoding="utf-8")
        tmp_nst.write_text("{CORRUPT_NOTIFY", encoding="utf-8")
        rec_dual, reason_dual = load_state_checked(tmp_st, quarantine_on_corrupt=True)
        assert rec_dual == {} and reason_dual is not None
        s_dual1, m_dual1 = send_alert_mail("dual1", "body", "new_alerts", tmp_nst, cooldown_sec=3600, dry_run=True, now_epoch=20000.0)
        assert s_dual1 and "notify_state_recovered=" in m_dual1, f"expected fail-open single emit on dual corrupt: {m_dual1}"
        assert list(tmp_dir.glob("notify.json.corrupt.*")), "corrupt notify-state was not quarantined"
        # Next poll 5 min later: cooldown is immediately re-engaged!
        s_dual2, m_dual2 = send_alert_mail("dual2", "body", "new_alerts", tmp_nst, cooldown_sec=3600, dry_run=True, now_epoch=20300.0)
        assert (not s_dual2) and "NOTIFY_COOLDOWN" in m_dual2, f"expected cooldown re-engaged after dual corrupt: {m_dual2}"
        # Dual missing (both files wiped): identical Fail-Open 1 emit then cooldown
        tmp_st.unlink(missing_ok=True)
        tmp_nst.unlink(missing_ok=True)
        s_wipe1, _ = send_alert_mail("wipe1", "body", "new_alerts", tmp_nst, cooldown_sec=3600, dry_run=True, now_epoch=30000.0)
        s_wipe2, m_wipe2 = send_alert_mail("wipe2", "body", "new_alerts", tmp_nst, cooldown_sec=3600, dry_run=True, now_epoch=30300.0)
        assert s_wipe1 and (not s_wipe2) and "NOTIFY_COOLDOWN" in m_wipe2

        # 6. Post-regeneration crash simulation (both files wiped -> Fail-Open regenerates notify.json
        #    via write-ahead atomic write + emits alert, then process crashes BEFORE state.json is
        #    committed, leaving half-written orphan .tmp files on disk):
        #    Next poll starts with missing state.json (so port new_alerts fires again), yet intact
        #    write-ahead notify.json MUST suppress any second duplicate alert!
        tmp_st.unlink(missing_ok=True)
        tmp_nst.unlink(missing_ok=True)
        rec_c1, _ = load_state_checked(tmp_st, quarantine_on_corrupt=True)
        r_c1 = {"uptime_h": 19.0, "kv_global_util_pct": 90.0, "mem_waits": 5, "evictions": 0, "kv_compute_stalls": 0, "gpu": {"mem_free_mib": 25000}}
        _, new_c1, _ = evaluate_alerts_with_state(r_c1, rec_c1)
        assert new_c1, "expected alert on wiped state"
        s_crash1, _ = send_alert_mail("crash1", "body", "new_alerts", tmp_nst, cooldown_sec=3600, dry_run=True, now_epoch=40000.0)
        assert s_crash1 and tmp_nst.exists()
        # Simulate crash immediately after notify emit: state.json never replaced + stray partial .tmp files remain
        orphan_st_tmp = tmp_dir / ".state.json.tmp.99998"
        orphan_nst_tmp = tmp_dir / ".notify.json.tmp.99999"
        orphan_st_tmp.write_text('{"8400": PARTIAL_CRASH', encoding="utf-8")
        orphan_nst_tmp.write_text('{"new_alerts": PARTIAL_CRASH', encoding="utf-8")
        # Next poll 5 min later: state.json is STILL missing -> evaluate_alerts_with_state fires new_alerts again,
        # yet write-ahead notify.json is intact despite crash & orphan tmps -> duplicate MUST be suppressed!
        rec_c2, _ = load_state_checked(tmp_st, quarantine_on_corrupt=True)
        r_c2 = {"uptime_h": 19.1, "kv_global_util_pct": 90.0, "mem_waits": 5, "evictions": 0, "kv_compute_stalls": 0, "gpu": {"mem_free_mib": 25000}}
        _, new_c2, _ = evaluate_alerts_with_state(r_c2, rec_c2)
        assert new_c2, "expected new_alerts to re-fire while state.json is still missing"
        s_crash2, m_crash2 = send_alert_mail("crash2", "body", "new_alerts", tmp_nst, cooldown_sec=3600, dry_run=True, now_epoch=40300.0)
        assert (not s_crash2) and "NOTIFY_COOLDOWN" in m_crash2, f"post-crash duplicate not suppressed: {m_crash2}"
        orphan_st_tmp.unlink(missing_ok=True)
        orphan_nst_tmp.unlink(missing_ok=True)

        # 7. Dynamic 24,000-page KV threshold & hysteresis verification (:8400 Option A):
        #    Old 17,000-page cap (70.8% of 24,000) MUST NOT fire; 85% = 20,400p sustained 2 samples fires
        #    with "(20400/24000p)" tag; 81.2% = 19,500p stays latched; <80% = 19,100p (79.6%) clears.
        st24 = {}
        cases24 = [
            (1.0, 17000, 24000, False, False),  # 70.8% (old cap) -> quiet
            (1.1, 20000, 24000, False, False),  # 83.3% (<85%) -> quiet
            (1.2, 20400, 24000, False, False),  # 85.0% streak 1 -> quiet
            (1.3, 20400, 24000, True,  True),   # 85.0% streak 2 -> FIRES on 24k base!
            (1.4, 19500, 24000, True,  False),  # 81.2% -> hysteresis latched (no new fire)
            (1.5, 19100, 24000, False, False),  # 79.6% (<80% = 19,200p) -> clears!
        ]
        for up, used, tot, exp_act, exp_new in cases24:
            r24 = {
                "uptime_h": up,
                "kv_global_pages_used": used,
                "kv_global_pages_total": tot,
                "kv_global_util_pct": round(100.0 * used / tot, 1),
                "mem_waits": 0, "evictions": 0, "kv_compute_stalls": 0,
                "gpu": {"mem_free_mib": 19300},
            }
            act24, new24, st24 = evaluate_alerts_with_state(r24, st24, kv_hi=85.0, kv_lo=80.0, kv_sustain=2)
            assert any(a.startswith("KV_GLOBAL_UTIL:") for a in act24) == exp_act, f"24k active mismatch at {used}/{tot}: {act24}"
            assert any(a.startswith("KV_GLOBAL_UTIL:") for a in new24) == exp_new, f"24k new mismatch at {used}/{tot}: {new24}"
            if exp_new:
                assert "(20400/24000p)" in new24[0], f"missing 24k page tag in alert: {new24}"

        # 8. Sustained KV duration (>=85% / >=95% in minutes) & queue depth in alert mail format
        st_dur = {}
        r_d0 = {
            "port": 8400, "role": "housho-code", "uptime_h": 1.0,
            "contexts": 20, "busy": 3, "mem_waiting": 1, "mem_deferred": 2, "queue_wait_max_s": 12.5,
            "kv_global_pages_used": 21600, "kv_global_pages_total": 24000, "kv_global_util_pct": 90.0,
            "mem_waits": 0, "evictions": 0, "kv_compute_stalls": 0, "gpu": {"mem_free_mib": 19300},
        }
        _, _, st_dur = evaluate_alerts_with_state(r_d0, st_dur, now_epoch=1000.0)
        assert r_d0["kv_ge85_min"] == 0.0 and r_d0["kv_ge95_min"] == 0.0
        r_d1 = dict(r_d0, uptime_h=1.1, kv_global_pages_used=23700, kv_global_util_pct=98.8, mem_waits=1)
        _, _, st_dur = evaluate_alerts_with_state(r_d1, st_dur, now_epoch=1600.0)  # +10m >=85%, 0m >=95%
        assert r_d1["kv_ge85_min"] == 10.0 and r_d1["kv_ge95_min"] == 0.0
        r_d2 = dict(r_d1, uptime_h=1.2, kv_global_pages_used=23750, kv_global_util_pct=99.0, mem_waits=2)
        _, _, st_dur = evaluate_alerts_with_state(r_d2, st_dur, now_epoch=2500.0)  # +25m >=85%, +15m >=95%
        assert r_d2["kv_ge85_min"] == 25.0 and r_d2["kv_ge95_min"] == 15.0
        aline = format_alert_line(r_d2)
        assert "sustain[>=85%=25.0m,>=95%=15.0m]" in aline, f"missing sustain duration: {aline}"
        assert "queue[busy=3/20,mem_waiting=1,mem_deferred=2,qwait_max=12.5s]" in aline, f"missing queue depth: {aline}"
        # Drop to 88% clears >=95% timer while preserving >=85% timer
        r_d3 = dict(r_d2, uptime_h=1.3, kv_global_pages_used=21120, kv_global_util_pct=88.0)
        _, _, st_dur = evaluate_alerts_with_state(r_d3, st_dur, now_epoch=2800.0)
        assert r_d3["kv_ge85_min"] == 30.0 and r_d3["kv_ge95_min"] == 0.0
        # Restart clears both timers
        r_d4 = dict(r_d3, uptime_h=0.05, kv_global_pages_used=12000, kv_global_util_pct=50.0, mem_waits=0)
        _, _, st_dur = evaluate_alerts_with_state(r_d4, st_dur, now_epoch=3100.0)
        assert r_d4["kv_ge85_min"] == 0.0 and r_d4["kv_ge95_min"] == 0.0
    finally:
        for p in tmp_dir.glob("*"):
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()

    print("SELF-TEST PASS: hysteresis, 24k dynamic KV scaling, sustain duration & queue-depth alert formatting, restart reset, atomic write, single/dual corrupt/wipe, post-regen crash + orphan-tmp write-ahead cooldown, and freshness all verified")
    return 0


def compare_rollout(log_path: Path, cutoff_utc: str) -> int:
    """Compare Pre-Rollout vs Post-Rollout metrics by UTC time-of-day (3h buckets) & overall."""
    if not log_path.exists():
        print(f"Log not found: {log_path}")
        return 1
    cutoff = datetime.datetime.strptime(cutoff_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
    snaps = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            ts = datetime.datetime.strptime(d["ts_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
            snaps.append((ts, d))
        except Exception:
            continue

    print(f"=== Pre- vs Post-Rollout Comparison (cutoff={cutoff_utc}, total_snaps={len(snaps)}) ===")
    for port, _, role in PORTS:
        pre, post = [], []
        for ts, d in snaps:
            for p in d.get("ports", []):
                if p.get("port") == port and p.get("ok"):
                    (post if ts >= cutoff else pre).append((ts, p))
        print(f"\n--- :{port} ({role}) | pre_snaps={len(pre)} | post_snaps={len(post)} ---")

        def summarize(items):
            if not items:
                return "no samples"
            # Track per-process-epoch max for cumulative counters (handles server restarts cleanly)
            tot_reqs, tot_parsed, tot_mal, tot_trunc = 0, 0, 0, 0
            ep_req, ep_p, ep_m, ep_t, prev_up = 0, 0, 0, 0, -1.0
            for _, p in items:
                up = float(p.get("uptime_h", 0.0))
                if prev_up >= 0 and up + 1e-4 < prev_up:
                    tot_reqs += ep_req; tot_parsed += ep_p; tot_mal += ep_m; tot_trunc += ep_t
                    ep_req = ep_p = ep_m = ep_t = 0
                prev_up = up
                ep_req = max(ep_req, int(p.get("requests", 0) or 0))
                if p.get("tool_calls_parsed") is not None:
                    ep_p = max(ep_p, int(p.get("tool_calls_parsed", 0) or 0))
                    ep_m = max(ep_m, int(p.get("tool_calls_malformed", 0) or 0))
                    ep_t = max(ep_t, int(p.get("tool_calls_truncated", 0) or 0))
            tot_reqs += ep_req; tot_parsed += ep_p; tot_mal += ep_m; tot_trunc += ep_t
            p95s = [float(p.get("ttft_p95_s", 0.0)) for _, p in items if p.get("ttft_p95_s") is not None]
            p99s = [float(p.get("ttft_p99_s", 0.0)) for _, p in items if p.get("ttft_p99_s") is not None]
            pres = [float(p.get("prefill_tok_s", 0.0)) for _, p in items if float(p.get("prefill_tok_s", 0.0)) > 0.0]
            decs = [float(p.get("decode_ms_per_step", 0.0)) for _, p in items if float(p.get("decode_ms_per_step", 0.0)) > 0.0]
            gutils = [int(p.get("gpu", {}).get("util_pct", 0)) for _, p in items if p.get("gpu") is not None]
            g_act = [u for u in gutils if u > 0]
            kvs  = [float(p.get("kv_global_util_pct", 0.0)) for _, p in items]
            last = items[-1][1]
            denom = tot_parsed + tot_mal
            if items[-1][1].get("tool_calls_parsed") is None and denom == 0:
                tc_s = "n/a (pre-rebuild)"
            else:
                rate = (100.0 * tot_mal / denom) if denom > 0 else 0.0
                note = " [小標本・保留]" if denom < 20 else ""
                tc_s = f"{tot_mal}/{denom} ({rate:.2f}%, trunc={tot_trunc}){note}"
            p95_s = f"{min(p95s):.2f}..{max(p95s):.2f}s (last {last.get('ttft_p95_s')}s)" if p95s else "n/a(pre-hist)"
            p99_s = f"{min(p99s):.2f}..{max(p99s):.2f}s (last {last.get('ttft_p99_s')}s)" if p99s else "n/a(pre-hist)"
            pre_s = f"{min(pres):.0f}..{max(pres):.0f} (last {last.get('prefill_tok_s')}) tok/s" if pres else "n/a"
            dec_s = f"{min(decs):.2f}..{max(decs):.2f}ms" if decs else "n/a"
            gpu_s = (
                f"mean={sum(gutils)/len(gutils):.1f}% max={max(gutils)}% (active_n={len(g_act)}/{len(gutils)}"
                + (f", act_mean={sum(g_act)/len(g_act):.1f}%)" if g_act else ")")
            ) if gutils else "n/a"
            wsjf_s = (
                f"split={last.get('wsjf_split_steps')} hist={last.get('wsjf_fb_hist')}"
                if last.get("wsjf_fb_hist") is not None else "n/a"
            )
            return (
                f"reqs~{tot_reqs} | TTFT p95={p95_s} p99={p99_s} | "
                f"pre={pre_s} dec={dec_s} | gpu={gpu_s} | "
                f"KV={min(kvs):.1f}..{max(kvs):.1f}% (last {last.get('kv_global_pages_used')}/{last.get('kv_global_pages_total')}p) | "
                f"tool_malformed={tc_s} | wsjf={wsjf_s}"
            )

        print(f"  [PRE  overall] {summarize(pre)}")
        print(f"  [POST overall] {summarize(post)}")

        # Time-of-day matched 3-hour UTC buckets (00-03, 03-06, ..., 21-24)
        print("  [UTC 3h-bucket matched comparison]")
        for h0 in range(0, 24, 3):
            b_pre  = [x for x in pre  if h0 <= x[0].hour < h0 + 3]
            b_post = [x for x in post if h0 <= x[0].hour < h0 + 3]
            if not b_pre and not b_post:
                continue
            print(f"    {h0:02d}-{h0+3:02d}Z PRE ({len(b_pre):2d}): {summarize(b_pre)}")
            print(f"    {h0:02d}-{h0+3:02d}Z POST({len(b_post):2d}): {summarize(b_post)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="/mnt/ssd/zelpm/data/logs/muse-tc-monitor.jsonl")
    ap.add_argument("--state", default="/mnt/ssd/zelpm/data/logs/muse-tc-monitor-state.json")
    ap.add_argument("--notify-state", default="/mnt/ssd/zelpm/data/logs/muse-tc-notify-state.json")
    ap.add_argument("--kv-hi", type=float, default=85.0)
    ap.add_argument("--kv-lo", type=float, default=80.0)
    ap.add_argument("--kv-sustain", type=int, default=2)
    ap.add_argument("--check-freshness", action="store_true", help="Exit 0 if last poll <= max-age-sec, else exit 3")
    ap.add_argument("--max-age-sec", type=int, default=900)
    ap.add_argument("--notify", action="store_true", help="Send cf-mail alert on STALE_MONITOR or new_alerts (with cooldown)")
    ap.add_argument("--notify-dry-run", action="store_true", help="Evaluate notify/cooldown without actually sending mail")
    ap.add_argument("--notify-cooldown-sec", type=int, default=3600)
    ap.add_argument("--compare-rollout", metavar="ISO_UTC", help="Compare pre- vs post-rollout metrics by UTC time-of-day")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if args.compare_rollout:
        return compare_rollout(Path(args.log), args.compare_rollout)

    state_path = Path(args.state)
    notify_state_path = Path(args.notify_state)

    if args.check_freshness:
        rc, msg = check_freshness(state_path, args.max_age_sec)
        print(msg)
        if rc != 0 and (args.notify or args.notify_dry_run):
            _, nmsg = send_alert_mail(
                "[housho-monitor] STALE_MONITOR 検知 (:8400/:8402 監視停止)",
                f"tsuginosuke の housho-serve 監視鮮度チェックが異常を検知しました。\n\n詳細: {msg}\n状態ファイル: {state_path}\n",
                "stale_monitor",
                notify_state_path,
                cooldown_sec=args.notify_cooldown_sec,
                dry_run=args.notify_dry_run,
            )
            print(nmsg)
        return rc

    state, corrupt_reason = load_state_checked(state_path, quarantine_on_corrupt=True)
    now_ep = time.time()
    ts_utc = datetime.datetime.fromtimestamp(now_ep, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    port_recs = []
    ports_state = state.get("ports", state) if isinstance(state.get("ports"), dict) else state
    new_ports_state = {}
    for port, gpu_idx, role in PORTS:
        rec, pstate = collect_port(
            port, gpu_idx, role, ports_state.get(str(port), {}), args.kv_hi, args.kv_lo, args.kv_sustain, now_epoch=now_ep
        )
        port_recs.append(rec)
        new_ports_state[str(port)] = pstate

    global_new = []
    if corrupt_reason:
        global_new.append(f"STATE_FILE_CORRUPT:{corrupt_reason}")

    snap = {"ts_utc": ts_utc, "ts_epoch": round(now_ep, 2), "state_corrupt": corrupt_reason, "ports": port_recs}
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(snap, ensure_ascii=False) + "\n")

    new_state = {"last_poll_utc": ts_utc, "last_poll_epoch": round(now_ep, 2), "ports": new_ports_state}
    atomic_write_json(state_path, new_state)

    any_port_new = False
    alert_lines = []
    for p in snap["ports"]:
        if p.get("new_alerts"):
            any_port_new = True
            alert_lines.append(format_alert_line(p))
        g = p.get("gpu", {})
        if p.get("tool_calls_parsed") is not None:
            tc_denom = int(p["tool_calls_parsed"]) + int(p.get("tool_calls_malformed") or 0)
            tc_pct = p.get("tool_call_malformed_pct", 0.0)
            tc_str = f"tc_err={p['tool_calls_malformed']}/{tc_denom}({tc_pct}%,trunc={p['tool_calls_truncated']})"
        else:
            tc_str = "tc_err=n/a(pre-rebuild)"
        print(
            f"[{snap['ts_utc']}] :{p['port']} ({p['role']}) up={p.get('uptime_h')}h "
            f"reqs={p.get('requests')} cancel={p.get('cancelled')} "
            f"ctx={p.get('contexts')}(busy={p.get('busy')},max_tok={p.get('max_ctx_evaluated_tokens')}) "
            f"pre={p.get('prefill_tok_s')}tok/s dec={p.get('decode_ms_per_step')}ms/st "
            f"ttft[p50/p95/p99/max]={p.get('ttft_p50_s')}/{p.get('ttft_p95_s')}/{p.get('ttft_p99_s')}/{p.get('ttft_max_s')}s "
            f"(mean={p.get('ttft_mean_s')}s,tail>15s={p.get('ttft_tail_gt15s')}) "
            f"qwait[p95/max]={p.get('queue_wait_p95_s')}/{p.get('queue_wait_max_s')}s "
            f"kv_glob={p.get('kv_global_pages_used')}/{p.get('kv_global_pages_total')}({p.get('kv_global_util_pct')}%,streak={p.get('kv_streak')},>=85={p.get('kv_ge85_min',0.0)}m,>=95={p.get('kv_ge95_min',0.0)}m) "
            f"def={p.get('mem_defers')}(cur={p.get('mem_deferred',0)}) wait={p.get('mem_waits')}(+{p.get('mem_waits_delta',0)},cur={p.get('mem_waiting',0)}) evict={p.get('evictions')} {tc_str} "
            f"vram={p.get('vram_proc_mib')}/{p.get('vram_peak_mib')}MiB(free={g.get('mem_free_mib')}MiB) "
            f"active={p.get('active_alerts')} new={p.get('new_alerts')} fires={p.get('alert_fire_counts')}"
        )

    if global_new and (args.notify or args.notify_dry_run):
        _, cmsg = send_alert_mail(
            f"[housho-monitor] 状態ファイル破損復旧 ({ts_utc})",
            "状態ファイルが破損していたため退避・再構築しました。\n\n" + "\n".join(global_new) + "\n",
            "state_corrupt",
            notify_state_path,
            cooldown_sec=args.notify_cooldown_sec,
            dry_run=args.notify_dry_run,
        )
        print(cmsg)
    if any_port_new and (args.notify or args.notify_dry_run):
        _, nmsg = send_alert_mail(
            f"[housho-monitor] 新規アラート検知 ({ts_utc})",
            "tsuginosuke の housho-serve (:8400/:8402) 監視で新規アラートを検知しました。\n\n" + "\n".join(alert_lines) + "\n",
            "new_alerts",
            notify_state_path,
            cooldown_sec=args.notify_cooldown_sec,
            dry_run=args.notify_dry_run,
        )
        print(nmsg)
    return 2 if (any_port_new or bool(global_new)) else 0


if __name__ == "__main__":
    sys.exit(main())
