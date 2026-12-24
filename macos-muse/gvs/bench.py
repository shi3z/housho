#!/usr/bin/env python3
"""単発生成、テスト結果で書き直す単発、Ledger 方式 (KV 共有なし / あり) の比較。途中で止めても続きから走る。

  ../.venv/bin/python bench.py                 # 全条件を順に実行して集計
  ../.venv/bin/python bench.py --summary

条件ごとに推論サーバー (muse-inference) を起動し直す。KV 共有の有無は --prefix-cache-entries だけで切り替える。
実行ログ (問題文と生成文) は ~/.museagent/gvs/runs/ に、数値だけを results/ に書く。
"""
import argparse
import json
import os
import random
import re
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
import agent  # noqa: E402
import judge  # noqa: E402
import ledger  # noqa: E402

RUNS = os.path.join(judge.DATA, "runs")
RESULT = os.path.join(HERE, "results", "bench.json")
PORT = 8011
LIMITS = {"effort": "low", "per_call": 16000, "total": 60000, "iters": 5}
N = {"medium": 6, "hard": 10}
# 値は --prefix-cache-entries。single-retry は Ledger の効果とテスト結果が返る効果を分けるための対照
CONDITIONS = {"single": 0, "ledger": 0, "ledger-kv": 8, "single-retry": 0}
SOLVERS = {"single": ledger.single, "single-retry": ledger.single_retry}
SEED = 1


def select():
    """AtCoder の v6 から難度ごとに固定の乱数で選ぶ (一覧は選んだ後に results/ に残る)"""
    allp = judge.load_problems()
    ids = []
    for difficulty, n in N.items():
        pool = sorted(p for p in allp if allp[p]["difficulty"] == difficulty)
        ids += random.Random(2026).sample(pool, n)
    return ids


class ExperimentServer:
    def __init__(self, entries, extra=()):
        self.entries, self.extra = entries, list(extra)

    def __enter__(self):
        client = agent.Server(PORT, 131072)
        if client.healthy():
            sys.exit(f"ポート {PORT} で別のサーバーが動いています")
        os.makedirs(RUNS, exist_ok=True)
        with open(os.path.join(judge.DATA, "server.log"), "ab") as log:
            self.proc = subprocess.Popen(
                [os.path.join(ROOT, ".venv", "bin", "python"), os.path.join(ROOT, "muse_serve.py"), "serve",
                 "--port", str(PORT), "--context", "131072", "--helion-attention", "--device-optimized-linears",
                 "--prefix-cache-entries", str(self.entries), *self.extra],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        start = time.time()
        while not client.healthy():
            if self.proc.poll() is not None or time.time() - start > 600:
                sys.exit("推論サーバーを起動できませんでした (~/.museagent/gvs/server.log)")
            time.sleep(1)
        client.chat([{"role": "user", "content": "hi"}], 4, "low")  # 初回の準備時間を測定に含めない
        return client

    def memory(self):
        """サーバーのプロセス群の phys_footprint の最大値 (MB)。Mac はユニファイドメモリで VRAM と区別が無い"""
        table = subprocess.run(["ps", "-axo", "pid=,pgid="], capture_output=True, text=True).stdout.split("\n")
        total = 0
        for row in table:
            f = row.split()
            if len(f) == 2 and int(f[1]) == self.proc.pid:
                out = subprocess.run(["footprint", "-p", f[0]], capture_output=True, text=True).stdout
                m = re.search(r"phys_footprint_peak:\s*([\d.]+)\s*([KMG]B)", out)
                if m:
                    total += float(m.group(1)) * {"KB": 1 / 1024, "MB": 1, "GB": 1024}[m.group(2)]
        return round(total)

    def __exit__(self, *exc):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)


def log_path(cond):
    return os.path.join(RUNS, cond + ".jsonl")


def rows(cond):
    if not os.path.exists(log_path(cond)):
        return []
    with open(log_path(cond), encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def run_condition(cond, problems, ids):
    done = {r["id"] for r in rows(cond)}
    todo = [i for i in ids if i not in done]
    if not todo:
        return
    server = ExperimentServer(CONDITIONS[cond])
    with server as client:
        for pid in todo:
            p = problems[pid]
            run = ledger.Run(client, os.path.join(RUNS, "ws", cond, pid), LIMITS, SEED)
            start = time.monotonic()
            code, info = SOLVERS.get(cond, ledger.orchestrate)(run, p)
            e2e = time.monotonic() - start
            run.write("solution.py", code)
            ok = bool(code) and judge.run_tests(code, p["private"])[1] is None
            row = {"id": pid, "difficulty": p["difficulty"], "pass": ok, "e2e": round(e2e, 1), **info,
                   "memory_peak_mb": server.memory(), "calls": run.calls}
            with open(log_path(cond), "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{cond:9} {pid:10} {p['difficulty']:6} pass={ok!s:5} calls={len(run.calls)} "
                  f"gen={run.generated()} {e2e:.0f}s stop={info['stop']}", flush=True)


def summarize(ids):
    out = {"limits": LIMITS, "seed": SEED, "problems": ids, "conditions": {}, "rows": {}}
    for cond in CONDITIONS:
        rs = [r for r in rows(cond) if r["id"] in ids]
        if not rs:
            continue

        def total(key, role=""):
            return sum(c[key] or 0 for r in rs for c in r["calls"] if c["role"].startswith(role))

        calls = sum(len(r["calls"]) for r in rs)
        s = {"n": len(rs), "pass": sum(r["pass"] for r in rs),
             "pass_by_difficulty": {d: [sum(r["pass"] for r in rs if r["difficulty"] == d),
                                        sum(r["difficulty"] == d for r in rs)] for d in N},
             "e2e_total_s": round(sum(r["e2e"] for r in rs)), "calls": calls,
             "generated_tok": total("completion"), "prompt_tok": total("prompt"), "cached_tok": total("cached"),
             "manager_s": round(total("sec", "manager")), "worker_s": round(total("sec", "worker")),
             "single_s": round(total("sec", "single")),
             "ttft_total_s": round(total("ttft"), 1), "session_close_total_s": round(total("close"), 2),
             "memory_peak_mb": max(r["memory_peak_mb"] for r in rs),
             "cut_off_calls": sum(c["finish"] != "stop" for r in rs for c in r["calls"]),
             "stops": {k: sum(r["stop"] == k for r in rs) for k in sorted({r["stop"] for r in rs})}}
        out["conditions"][cond] = s
        out["rows"][cond] = [{**{k: r[k] for k in ("id", "difficulty", "pass", "e2e", "iters", "stop")},
                              "calls": len(r["calls"]), "generated": sum(c["completion"] for c in r["calls"])}
                             for r in rs]
    a, b = (out["rows"].get(c, []) for c in ("ledger", "ledger-kv"))
    by = {r["id"]: r for r in b}
    same = [r["id"] for r in a if r["id"] in by and (r["calls"], r["generated"]) == (by[r["id"]]["calls"], by[r["id"]]["generated"])]
    out["kv_same_trajectory"] = {"ids": same, "e2e_off_s": round(sum(r["e2e"] for r in a if r["id"] in same)),
                                 "e2e_on_s": round(sum(by[i]["e2e"] for i in same))}
    os.makedirs(os.path.dirname(RESULT), exist_ok=True)
    with open(RESULT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for cond, s in out["conditions"].items():
        print(cond, s)
    print("kv_same_trajectory", out["kv_same_trajectory"])


def main():
    global RUNS, RESULT, SEED
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # サーバーを止めてから終了する
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED, help="乱数を変えて解き直す。結果は seed ごとに分ける")
    args = ap.parse_args()
    if args.seed != SEED:
        SEED, RUNS, RESULT = args.seed, f"{RUNS}-seed{args.seed}", RESULT.replace(".json", f"-seed{args.seed}.json")
    ids = select()
    if not args.summary:
        problems = judge.load_problems(set(ids))
        for cond in args.conditions.split(","):
            run_condition(cond, problems, ids)
    summarize(ids)


if __name__ == "__main__":
    main()
