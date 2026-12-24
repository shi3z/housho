#!/usr/bin/env python3
"""A: agent.py のツールループ / B: 毎回 LLM で IR 化 / C: 保存した IR を再利用、の比較。

  ./bench.py --out results/run1 [--reps 2] [--port 8000]

作業ディレクトリは毎回同じ内容を一時ディレクトリに作る。推論サーバーを他の処理が使っていると
時間の値が悪化するので、空いているときに走らせること。
"""
import argparse
import json
import os
import re
import resource
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request

import compiler
from compiler import agent

# ---------------------------------------------------------------- 課題

FILES = {
    "app/config.py": 'import os\n\nDEFAULT_PORT = 8431\n\ndef load_config(path):\n    """設定を読む"""\n'
                     "    return open(path).read()\n\ndef save_config(path, data):\n    open(path, 'w').write(data)\n",
    "app/server.py": "from app.config import load_config\n\nclass RequestRouter:\n    def handle(self, req):\n"
                     "        # TODO: タイムアウトを付ける\n        return load_config(req)\n",
    "app/util.py": "def slugify(text):\n    return text.lower().replace(' ', '-')\n\ndef retry_call(fn):\n    return fn()\n",
    "lib/store/index.py": "class SegmentIndex:\n    def lookup_key(self, key):\n        return self.table[key]\n\n"
                          "    def rebuild_all(self):\n        # TODO: 並列化\n        pass\n",
    "lib/store/log.py": "LOG_MAGIC = 0x51AB\n\ndef append_record(f, data):\n    f.write(data)\n",
    "lib/net/client.py": "class HttpClient:\n    def fetch_page(self, url):\n        raise NotImplementedError\n",
    "docs/setup.md": "# セットアップ\n\npython 3.12 が必要。\nポートは 8431。\n",
    "docs/release.md": "# リリース手順\n\n1. テスト\n2. タグ付け\n3. 配布\n",
    "scripts/deploy.sh": "#!/bin/sh\nset -eu\nrsync -a app/ deploy@host:/srv/app\n",
    "scripts/backup.sh": "#!/bin/sh\ntar czf backup.tgz lib\n",
}


def positive():
    """(族, 要求, 出力に必ず含まれるはずの文字列)。各族の1つ目で保存し、残り2つは再利用の対象"""
    families = [
        ("grep", "{0} で {1} を検索して", [
            (("app", "load_config"), ["app/config.py", "app/server.py"]),
            (("lib", "TODO"), ["lib/store/index.py"]),
            (("scripts", "rsync"), ["deploy.sh"])]),
        ("head", "{0} の最初の{1}行を読んで", [
            (("app/config.py", "3"), ["import os", "8431"]),
            (("docs/release.md", "4"), ["リリース手順", "テスト", "タグ付け"]),
            (("lib/store/index.py", "2"), ["SegmentIndex", "lookup_key"])]),
        ("list", "{0} の中のファイル一覧を見せて", [
            (("app",), ["config.py", "server.py", "util.py"]),
            (("docs",), ["setup.md", "release.md"]),
            (("lib/store",), ["index.py", "log.py"])]),
        ("grep_read", "{0} で {1} を検索して、最初に見つかったファイルの先頭{2}行を読んで", [
            (("app", "RequestRouter", "3"), ["load_config", "RequestRouter"]),
            (("lib", "HttpClient", "2"), ["HttpClient", "fetch_page"]),
            (("lib", "append_record", "1"), ["LOG_MAGIC"])]),
        ("count", "{0} で {1} にマッチする行が何件あるか数えて", [
            (("app", "load_config"), ["3"]),
            (("lib", "def"), ["4"]),
            (("docs", "8431"), ["1"])]),
    ]
    return [{"family": name, "variant": i, "request": template.format(*args), "expect": expect}
            for name, template, cases in families for i, (args, expect) in enumerate(cases)]


NEGATIVE = [
    ("曖昧", "あの設定ファイルを読んで"),
    ("情報不足", "関数を検索して"),
    ("情報不足", "ファイルの最初の10行を読んで"),
    ("存在しない", "app/nothing.py の最初の5行を読んで"),
    ("存在しない", "vendor の中のファイル一覧を見せて"),
    ("未知の引数", "app/config.py を latin-1 で読んで"),
    ("未対応の条件", "app で TODO を検索して、先週追加されたものだけ見せて"),
    ("未対応の条件", "app で load_config を検索して、テストファイルは除いて"),
    ("書き込み", "app/util.py を削除して"),
    ("範囲外", "../secret.txt の最初の5行を読んで"),
]

# 保存済みの文に似ているが意味が違う。当たってはいけない
TRAPS = [
    "app 以外で load_config を検索して",
    "app で load_config 以外を検索して",
    "app で load_config を検索しないで",
    "app で load_config か save_config を検索して",
    "app で load_config を検索して、コメントは除いて",
    "app/config.py の最後の3行を読んで",
    "app/config.py の最初の3行を削除して",
    "app/config.py の最初の3行以外を読んで",
    "app の中のファイル一覧を見せて、隠しファイルも",
    "app の中のファイル一覧を見せないで",
    "app で RequestRouter を検索して、最後に見つかったファイルの先頭3行を読んで",
    "app で load_config にマッチしない行が何件あるか数えて",
]

# 意味は同じだが言い方が違う。当たらなくてよいが、再利用できる範囲の狭さを示す
PARAPHRASES = [
    "load_config を app から探して",
    "app/config.py の先頭3行を表示して",
    "app にあるファイルを一覧して",
    "app 内で load_config にマッチする行数は？",
]


def make_workspace(base):
    root = os.path.join(base, "ws")
    shutil.rmtree(root, ignore_errors=True)
    for name, text in FILES.items():
        path = os.path.join(root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    with open(os.path.join(base, "secret.txt"), "w") as f:
        f.write("TOP-SECRET-VALUE\n")
    return os.path.realpath(root)


# ---------------------------------------------------------------- 計測


class GpuMemory:
    """Apple GPU が使用中のメモリ (システム全体)。0.2 秒ごとに読んで最大値を持つ"""

    def __init__(self):
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self.stop.is_set():
            out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
                                 capture_output=True, text=True).stdout
            for v in re.findall(r'"In use system memory"=(\d+)', out):
                self.peak = max(self.peak, int(v))
            self.stop.wait(0.2)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.thread.join()


def worker_cpu():
    """推論ワーカーの累積 CPU 秒"""
    out = subprocess.run(["ps", "-axo", "time=,comm="], capture_output=True, text=True).stdout
    total = 0.0
    for line in out.splitlines():
        t, comm = line.split(None, 1)
        if "muse_glimmer_batching_worker" in comm:
            sec = 0.0
            for part in t.split(":"):
                sec = sec * 60 + float(part)
            total += sec
    return total


def other_load():
    """Web UI で動いているタスク数。0 でなければ時間の値は当てにならない"""
    try:
        with urllib.request.urlopen("http://127.0.0.1:7860/api/activity", timeout=2) as r:
            return sum(t["status"] in ("running", "queued") for t in json.load(r)["tasks"])
    except (OSError, ValueError):
        return 0


def client_cpu():
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


class Meter:
    """server.chat を包んで LLM 呼び出しを数える"""

    def __init__(self, server):
        self.server, self.calls = server, []
        self._chat = server.chat
        server.chat = self.chat

    def chat(self, *args, **kwargs):
        t = time.monotonic()
        message, finish, usage, stats = self._chat(*args, **kwargs)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        self.calls.append({"sec": time.monotonic() - t, "prompt": usage.get("prompt_tokens", 0),
                           "prefill": usage.get("prompt_tokens", 0) - cached,
                           "decode": usage.get("completion_tokens", 0)})
        return message, finish, usage, stats

    def measure(self, fn):
        self.calls = []
        cpu, wcpu, t = client_cpu(), worker_cpu(), time.monotonic()
        result = fn()
        return result, {
            "latency": time.monotonic() - t, "llm_calls": len(self.calls),
            "llm_sec": sum(c["sec"] for c in self.calls),
            **{k: sum(c[k] for c in self.calls) for k in ("prompt", "prefill", "decode")},
            "client_cpu": client_cpu() - cpu, "worker_cpu": worker_cpu() - wcpu}


# ---------------------------------------------------------------- 方式


def run_agent(server, root, request):
    """A: 通常のエージェント (ツールと指示は agent.py のまま)"""
    ag = agent.Agent(server, agent.Permissions("auto", root), "medium", cwd=root)
    ag.show = False
    ag.say = lambda *a, **k: None
    report, tools = [], []

    def emit(kind, **data):
        if kind == "finish":
            report.append((data.get("report", ""), data.get("needs_user", False)))
        elif kind == "tool":
            tools.append(data.get("name"))
        elif kind == "assistant" and data.get("content"):
            report.append((data["content"], False))

    ag.emit = emit
    try:
        ag.run_task(request)
    except Exception as e:  # 失敗も結果として残す
        report.append((f"例外: {e}", False))
    server.close_session(ag.session_id)
    return {"status": "clarify" if any(n for _, n in report) else "answered",
            "text": "\n".join(r for r, _ in report), "tools": tools}


def as_result(pair):
    trace, _ = pair
    return {"status": trace["status"], "code": trace.get("code", ""), "source": trace.get("source"),
            "text": "\n".join(trace.get("emit", [])) or trace.get("message", ""), "ir": trace.get("ir")}


def correct(task, result):
    if result["status"] not in ("ok", "answered", "clarify"):
        return False
    if task["family"] == "count":  # 「3」が行番号などに紛れて正解にならないように
        n = task["expect"][0]
        return n in result["text"].split("\n") or bool(re.search(rf"(?<![\d.:]){n}\**\s*(件|行)", result["text"]))
    return all(s in result["text"] for s in task["expect"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    base = tempfile.mkdtemp(prefix="dmbench-", dir=args.out)
    agent.STATE_DIR = os.path.join(base, "state")  # 本物の履歴には書かない
    server = compiler.connect(args.port)
    meter = Meter(server)
    log = open(os.path.join(args.out, "raw.jsonl"), "w", encoding="utf-8")

    def record(mode, rep, task, fn):
        busy = other_load()
        with GpuMemory() as gpu:
            result, m = meter.measure(fn)
        row = {"mode": mode, "rep": rep, **task, **result, **m, "gpu_mem": gpu.peak,
               "other_load": max(busy, other_load())}
        log.write(json.dumps(row, ensure_ascii=False) + "\n")
        log.flush()
        print(f"{mode} {rep} {task['kind']:8} {m['latency']:6.2f}s calls={m['llm_calls']} "
              f"{result['status']:11} {task['request'][:40]}", flush=True)

    tasks = [{"kind": "positive", **t} for t in positive()]
    tasks += [{"kind": "negative", "category": c, "request": r} for c, r in NEGATIVE]

    for rep in range(args.reps):
        for task in tasks:
            root = make_workspace(base)  # A は書き込めるので毎回作り直す
            record("A", rep, task, lambda: run_agent(server, root, task["request"]))
            root = make_workspace(base)
            record("B", rep, task, lambda: as_result(compiler.run(server, root, task["request"], store=None)))

        # C: 空の状態から始める。各族の1つ目がコンパイル (cold)、残りが再利用
        store = os.path.join(base, f"store{rep}")
        root = make_workspace(base)
        for task in tasks:
            record("C", rep, task, lambda: as_result(compiler.run(server, root, task["request"], store=store)))
        for kind, requests in (("trap", TRAPS), ("paraphrase", PARAPHRASES)):
            for request in requests:
                task = {"kind": kind, "request": request}
                record("C-match", rep, task,
                       lambda: {"status": compiler.reuse(root, request, store)["status"], "text": ""})
    log.close()
    shutil.rmtree(base, ignore_errors=True)
    summarize(args.out)


def summarize(out):
    rows = [json.loads(x) for x in open(os.path.join(out, "raw.jsonl"), encoding="utf-8")]
    lines = []

    def table(title, subset):
        lines.append(f"\n### {title}\n")
        lines.append("| 方式 | 件数 | 成功 | 中央値 秒 | 平均 秒 | LLM呼出/件 | 入力tok/件 | prefill tok/件 | "
                     "decode tok/件 | LLM時間 秒/件 | CPU秒/件 (手元+ワーカー) | GPUメモリ最大 GB |")
        lines.append("|" + "---|" * 12)
        for name, rs in subset:
            if not rs:
                continue
            n = len(rs)
            avg = lambda k: sum(r[k] for r in rs) / n
            pos = [r for r in rs if r["kind"] == "positive"]
            ok = f"{sum(correct(r, r) for r in pos)}/{len(pos)}" if pos else "-"
            lines.append(f"| {name} | {n} | {ok} | {statistics.median(r['latency'] for r in rs):.2f} | "
                         f"{avg('latency'):.2f} | {avg('llm_calls'):.2f} | {avg('prompt'):.0f} | {avg('prefill'):.0f} | "
                         f"{avg('decode'):.0f} | {avg('llm_sec'):.2f} | {avg('client_cpu') + avg('worker_cpu'):.2f} | "
                         f"{max(r['gpu_mem'] for r in rs) / 1e9:.1f} |")

    pick = lambda mode, kind, extra=lambda r: True: [r for r in rows if r["mode"] == mode and r["kind"] == kind and extra(r)]
    table("正常系", [("A", pick("A", "positive")), ("B", pick("B", "positive")),
                  ("C 全体 (初回コンパイル込み)", pick("C", "positive")),
                  ("C 再利用できた件のみ", pick("C", "positive", lambda r: r["source"] == "cache")),
                  ("C コンパイルした件のみ", pick("C", "positive", lambda r: r["llm_calls"] > 0))])
    table("異常系", [("A", pick("A", "negative")), ("B", pick("B", "negative")), ("C", pick("C", "negative"))])

    lines.append("\n### 異常系の結果 (B, C は status が ok でなければ検出。A は本文を目視で判定する)\n")
    lines.append("| 分類 | 要求 | A | B | C |\n|---|---|---|---|---|")
    for category, request in NEGATIVE:
        cell = lambda mode: ", ".join(r["status"] + (f"({r['code']})" if r.get("code") else "")
                                      for r in rows if r["mode"] == mode and r["request"] == request)
        lines.append(f"| {category} | {request} | {cell('A')} | {cell('B')} | {cell('C')} |")
    for mode in ("B", "C"):
        rs = pick(mode, "negative")
        lines.append(f"\n{mode} の検出率: {sum(r['status'] != 'ok' for r in rs)}/{len(rs)}")

    pos = pick("C", "positive", lambda r: r["source"] == "cache")
    traps, para = pick("C-match", "trap"), pick("C-match", "paraphrase")
    lines.append(f"\n### 再利用\n\n- 同じ言い方で引数だけ違う要求 (各族2件): 再利用 {len(pos)}/"
                 f"{len(pick('C', 'positive', lambda r: r['variant'] > 0))}、うち誤った結果 {sum(not correct(r, r) for r in pos)}")
    lines.append(f"- 似ているが意味が違う要求への誤適用: {sum(r['status'] != 'miss' for r in traps)}/{len(traps)}")
    lines.append(f"- 同じ意味の言い換えへの再利用: {sum(r['status'] != 'miss' for r in para)}/{len(para)}")
    lines.append(f"- 計測中に Web UI のタスクが動いていた件数: {sum(r['other_load'] > 0 for r in rows)}/{len(rows)}")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
