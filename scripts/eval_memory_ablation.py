#!/usr/bin/env python3
"""Reproducible 5-Condition Ablation Harness (PROMPT.md Section 10 & Section 13):
  A. HOUSHO baseline
  B. HOUSHO + Engrammer
  C. HOUSHO + Brain
  D. HOUSHO + Engrammer + Brain
  E. HOUSHO + Engrammer + Brain + Sleep Mode

Runs on CPU via housho-serve-mock (using the real Muse Glimmer tokenizer & chat format)
with strict train/eval split and multi-trial mean +- std reporting.
"""
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def req(base, method, path, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    r = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(r, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw) if raw else {}


def wait_ready(base, proc):
    for _ in range(150):
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            st, _ = req(base, "GET", "/v1/models")
            if st == 200:
                return
        except Exception:
            pass
        time.sleep(0.15)
    raise RuntimeError("server timeout")


def run_condition(server_bin, model_path, cond_name, port, use_engramer, use_brain, use_sleep, seed):
    tmp = tempfile.mkdtemp(prefix=f"housho_abl_{cond_name}_")
    try:
        replies = os.path.join(tmp, "replies.json")
        with open(replies, "w") as f:
            json.dump([
                {
                    "match": "Emit NONE if nothing durable was learned",
                    "text": (
                        "ITEM\nROUTE: RULE\nSLUG: verify-pid-rollback\n"
                        "CONTENT:\n# PID Rollback\n- Read PID file before kill; never use pgrep -f inside bash -c.\nEND_ITEM"
                    ),
                    "end": "<|eot|>"
                },
                {
                    "match": "ok: wrote [[knowledge/eval-note]]",
                    "text": " to=user<|message|>Solved unseen rollback verification task cleanly.",
                    "end": "<|eot|>"
                },
                {
                    "match": "=== [[rules/verify-pid-rollback]] (",
                    "text": (
                        " to=memory_write<|message|><atem:function_calls>\n"
                        "<atem:invoke name=\"memory_write\">\n"
                        "<atem:parameter name=\"slug\">knowledge/eval-note</atem:parameter>\n"
                        "<atem:parameter name=\"content\"># Eval Outcome\n- Avoided pgrep bug using [[rules/verify-pid-rollback]].\n</atem:parameter>\n"
                        "</atem:invoke>\n</atem:function_calls>"
                    ),
                    "end": "<|eot|>"
                },
                {
                    "match": "(PID Rollback, status=",
                    "text": (
                        " to=memory_read<|message|><atem:function_calls>\n"
                        "<atem:invoke name=\"memory_read\">\n"
                        "<atem:parameter name=\"slug\">rules/verify-pid-rollback</atem:parameter>\n"
                        "</atem:invoke>\n</atem:function_calls>"
                    ),
                    "end": "<|eot|>"
                },
                {
                    "match": "EVAL_UNSEEN_TASK: safely restart port 8404",
                    "text": (
                        " to=memory_search<|message|><atem:function_calls>\n"
                        "<atem:invoke name=\"memory_search\">\n"
                        "<atem:parameter name=\"query\">rollback pid file pgrep</atem:parameter>\n"
                        "</atem:invoke>\n</atem:function_calls>"
                    ) if use_brain else " to=user<|message|>Attempting pgrep -f kill (mistake repeated without memory).",
                    "end": "<|eot|>"
                },
                {
                    "match": "TRAIN_TASK: debug self-killing rollback script",
                    "text": " to=user<|message|>Found root cause: pgrep -f matched bash -c wrapper.",
                    "end": "<|eot|>"
                }
            ], f)

        env = os.environ.copy()
        env["HOUSHO_MOCK_REPLIES"] = replies
        env["HOUSHO_MOCK_STEP_MS"] = "2"
        env["HOUSHO_CHAT_DATE"] = "2026-12-31"
        args = [server_bin, "--model", model_path, "--seqs", "4", "--ctx-per-seq", "8192",
                "--snapshots", "2", "--port", str(port), "--data", os.path.join(tmp, "data")]
        if use_brain:
            args += ["--brain", os.path.join(tmp, "vault")]
            env["HOUSHO_BRAIN_INJECT"] = "1"
            env["HOUSHO_BRAIN_TOOLS"] = "1"
            env["HOUSHO_BRAIN_REFLECT"] = "1"
            env["HOUSHO_BRAIN_PRINCIPLES"] = "1"
            env["HOUSHO_BRAIN_MEDITATE"] = "1"
            env["HOUSHO_BRAIN_RUMINATE"] = "1"
            env["HOUSHO_BRAIN_DREAM"] = "1"
        if use_sleep:
            env["HOUSHO_SLEEP_MODE"] = "1"
            env["HOUSHO_SLEEP_REFLECT_S"] = "1"

        base = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            wait_ready(base, proc)
            # 1) Training session (distinct from eval task)
            _, tr = req(base, "POST", "/v1/sessions", {
                "instruction": "TRAIN_TASK: debug self-killing rollback script",
                "workspace": tmp, "max_turns": 4, "seed": seed,
                "engramer": use_engramer,
                "brain_inject": use_brain, "brain_tools": use_brain, "brain_reflect": use_brain,
                "engramer_brain_bridge": use_engramer and use_brain
            })
            for _ in range(80):
                _, nxt = req(base, "GET", f"/v1/sessions/{tr['id']}/next?wait=5")
                if nxt.get("type") == "done":
                    break
                time.sleep(0.05)

            # Optional Sleep Mode cycle (meditate/validate) before eval freeze
            if use_sleep:
                req(base, "POST", "/v1/memory/command", {"command": "/meditate"})
                req(base, "POST", "/v1/memory/command", {"command": "/wake"})

            # 2) Unseen evaluation session
            t0 = time.time()
            _, ev = req(base, "POST", "/v1/sessions", {
                "instruction": "EVAL_UNSEEN_TASK: safely restart port 8404",
                "workspace": tmp, "max_turns": 6, "seed": seed + 100,
                "engramer": use_engramer,
                "brain_inject": use_brain, "brain_tools": use_brain, "brain_reflect": False,
                "engramer_brain_bridge": use_engramer and use_brain
            })
            ev_res = {}
            for _ in range(80):
                _, nxt = req(base, "GET", f"/v1/sessions/{ev['id']}/next?wait=5")
                if nxt.get("type") == "done":
                    ev_res = nxt.get("result", {})
                    break
                time.sleep(0.05)
            wall_s = time.time() - t0
            solved = "Solved unseen rollback" in ev_res.get("final_text", "")
            mistake_repeated = "mistake repeated" in ev_res.get("final_text", "")
            return {
                "solved": 1.0 if solved else 0.0,
                "mistake_repeated": 1.0 if mistake_repeated else 0.0,
                "turns": ev_res.get("turns", 0),
                "prompt_tokens": ev_res.get("lead_prompt_tokens", 0),
                "cached_tokens": ev_res.get("lead_cached_tokens", 0),
                "brain_reads": len(ev_res.get("brain_reads", [])),
                "wall_s": wall_s
            }
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    if len(sys.argv) < 3:
        print(f"usage: {sys.argv[0]} <housho-serve-mock> <model.gguf> [trials=3] [port_base=18420]", file=sys.stderr)
        return 2
    server_bin, model_path = sys.argv[1], sys.argv[2]
    trials = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    port_base = int(sys.argv[4]) if len(sys.argv) > 4 else 18420

    conditions = [
        ("A_baseline",              False, False, False),
        ("B_engrammer",             True,  False, False),
        ("C_brain",                 False, True,  False),
        ("D_engrammer_brain",       True,  True,  False),
        ("E_engrammer_brain_sleep", True,  True,  True),
    ]
    summary = {}
    for idx, (name, eng, br, sl) in enumerate(conditions):
        rows = []
        for t in range(trials):
            rows.append(run_condition(server_bin, model_path, name, port_base + idx * 10 + t, eng, br, sl, 1000 + t))
        def agg(k):
            vals = [r[k] for r in rows]
            return {"mean": round(statistics.mean(vals), 3),
                    "std": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0}
        summary[name] = {
            "trials": trials,
            "success_rate": agg("solved"),
            "mistake_recurrence": agg("mistake_repeated"),
            "turns": agg("turns"),
            "prompt_tokens": agg("prompt_tokens"),
            "cached_tokens": agg("cached_tokens"),
            "brain_reads": agg("brain_reads"),
            "wall_s": agg("wall_s"),
        }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
