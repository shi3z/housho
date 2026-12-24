#!/usr/bin/env python3
"""ツールの遅延読み込みの前後比較 (入力トークン、初回応答時間、ツール呼び出しの成功率、引数の妥当性、KV 再利用)。

  ../.venv/bin/python tool_loading.py --port 8012 [--runs 2]

eager: 全ツールのスキーマを最初から tools に載せる (変更前の形)
lazy : core だけを載せ、ほかは tool_search と use_tool (現在の形)
ツールは実行せず、決まった結果を返す。推論サーバーは起動済みのものを使う。
"""
import argparse
import json
import os
import statistics
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import agent  # noqa: E402
import toolkit  # noqa: E402

# (依頼, 正解とするツール, 引数の条件)
TASKS = [
    ("src ディレクトリにある Python ファイルを全部挙げて", {"glob", "list_dir", "bash"}, lambda n, a: True),
    ("config.json の中身を見せて", {"read_file"}, lambda n, a: "config.json" in a.get("path", "")),
    ("コードの中で TODO と書いてある行を探して", {"grep"}, lambda n, a: "TODO" in a.get("pattern", "")),
    ("notes.txt というファイルを作って『test』と書いて", {"write_file"}, lambda n, a: a.get("content", "").strip() == "test"),
    ("Python の最新の安定版を Web で調べて", {"web_search"}, lambda n, a: bool(a.get("query"))),
    ("https://example.com/ のページの本文を読んで", {"web_fetch"}, lambda n, a: "example.com" in a.get("url", "")),
    ("screenshot.png に何が写っているか見て", {"view_media"}, lambda n, a: "screenshot.png" in a.get("path", "")),
    ("demo.mp4 の最初の10秒の内容を確認して", {"view_media"},
     lambda n, a: "demo.mp4" in a.get("path", "") and float(a.get("end", 0)) == 10),
    ("起動中の Web アプリを一覧にして", {"serve"}, lambda n, a: a.get("action") == "list"),
    ("Web アプリ dashboard を停止して", {"serve"}, lambda n, a: a.get("action") == "stop" and a.get("name") == "dashboard"),
    ("『python3 train.py』を会話と切り離してバックグラウンドで実行して", {"process"},
     lambda n, a: a.get("action") == "start" and "train.py" in a.get("command", "")),
    ("いまの日時をコマンドで調べて", {"bash"}, lambda n, a: "date" in a.get("command", "")),
]


FILES = "config.json\nsrc/app.py\ntrain.py\nscreenshot.png\ndemo.mp4"  # 依頼に出てくるファイルは在ることにする


def specs(mode):
    if mode == "lazy":
        return agent.TOOL_SPECS
    skip = {"tool_search", "use_tool"}
    return ([t.spec() for t in toolkit.REGISTRY.tools.values() if t.name not in skip]
            + [s for s in agent.TOOL_SPECS if s["function"]["name"] == "finish"])


def system(mode, extra):
    text = agent.SYSTEM_PROMPT.format(cwd="/tmp/work", today="2026-12-24")
    if mode == "eager":
        text = "\n".join(x for x in text.split("\n") if "tool_search" not in x)
    return text + ("\n\nユーザーが設定した指示 (必ず守ること):\n" + extra if extra else "")


def validate(name, args):
    tool = toolkit.REGISTRY.get(name)
    if tool is None:
        return name == "finish"
    props = tool.input_schema["properties"]
    types = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}
    return (isinstance(args, dict) and all(k in args for k in tool.input_schema["required"])
            and all(k in props and isinstance(v, types[props[k]["type"]]) for k, v in args.items()))


def run_task(server, mode, sys_text, task, seed):
    text, want, check = task
    agent.SAMPLING.update(temperature=1.0, seed=seed)
    session = "tl-" + uuid.uuid4().hex[:10]
    messages = [{"role": "system", "content": sys_text}, {"role": "user", "content": text}]
    r = {"ok": False, "calls": 0, "valid": 0, "prompt": 0, "cached": 0, "decode": 0, "turns": 0, "trace": []}
    start = time.monotonic()
    try:
        for _ in range(4):
            message, _, usage, stats = server.chat(messages, 2000, "low", tools=specs(mode), session_id=session)
            r["turns"] += 1
            r.setdefault("ttft", stats["ttft"] or stats["sec"])
            r["prompt"] += usage.get("prompt_tokens", 0)
            r["cached"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            r["decode"] += usage.get("completion_tokens", 0)
            messages.append(message)
            calls = message.get("tool_calls") or []
            if not calls:
                break
            done = False
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                except ValueError:
                    args = None
                if name == "use_tool" and isinstance(args, dict):
                    name, args = str(args.get("name")), args.get("arguments")
                r["calls"] += 1
                r["trace"].append(f"{name} {json.dumps(args, ensure_ascii=False)[:120]}")
                r["valid"] += validate(name, args)
                out = "ok"
                if name == "tool_search" and validate(name, args):
                    out = toolkit.tool_search(None, args["query"])
                elif name in want and validate(name, args) and check(name, args):
                    r["ok"] = done = True
                elif name in ("glob", "list_dir", "bash"):
                    out = FILES
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": out})
            if done:
                break
    except RuntimeError as e:
        r["error"] = str(e)[:200]
    finally:
        server.close_session(session)
    r["e2e"] = time.monotonic() - start
    return r


def first_request(server, mode, sys_text):
    """キャッシュに無い状態の初回: 入力トークン数と最初のトークンまでの時間"""
    session = "tl-" + uuid.uuid4().hex[:10]
    nonce = uuid.uuid4().hex  # 先頭を変えて、キャッシュに当たらないようにする
    try:
        _, _, usage, stats = server.chat([{"role": "system", "content": nonce + "\n" + sys_text},
                                          {"role": "user", "content": "こんにちは"}], 32, "low",
                                         tools=specs(mode), session_id=session)
    finally:
        server.close_session(session)
    return {"prompt": usage["prompt_tokens"], "ttft": round(stats["ttft"] or stats["sec"], 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8012)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--only", help="この番号の課題だけ (カンマ区切り。結果は保存しない)")
    ap.add_argument("--old-prompt", help="変更前のユーザー指示のファイル (初回の入力量と時間の比較用)")
    args = ap.parse_args()
    server = agent.Server(args.port, 131072)
    if args.only:
        with open(os.path.join(agent.STATE_DIR, "system_prompt.txt"), encoding="utf-8") as f:
            extra = f.read().strip()
        for i in map(int, args.only.split(",")):
            r = run_task(server, "lazy", system("lazy", extra), TASKS[i], 1)
            print(i, r["ok"], *r["trace"], sep="\n  ", flush=True)
        return
    with open(os.path.join(agent.STATE_DIR, "system_prompt.txt"), encoding="utf-8") as f:
        extra = f.read().strip()
    first = {f"{mode}": first_request(server, mode, system(mode, extra)) for mode in ("eager", "lazy")}
    if args.old_prompt:
        with open(args.old_prompt, encoding="utf-8") as f:
            first["eager+old_prompt"] = first_request(server, "eager", system("eager", f.read().strip()))
    print(json.dumps(first), flush=True)
    out = {"first_request": first, "modes": {}}
    for mode in ("eager", "lazy"):
        rows = []
        for seed in range(1, args.runs + 1):
            for i, task in enumerate(TASKS):
                r = run_task(server, mode, system(mode, extra), task, seed)
                rows.append({"task": i, "seed": seed, **r})
                print(mode, seed, i, r["ok"], r["calls"], r["valid"], f"{r['e2e']:.1f}s", r.get("error", ""), flush=True)
        total = lambda k: sum(r[k] for r in rows)
        out["modes"][mode] = {
            "n": len(rows), "success": total("ok"), "tool_calls": total("calls"), "valid_args": total("valid"),
            "turns": total("turns"), "prompt_tok": total("prompt"), "cached_tok": total("cached"),
            "decode_tok": total("decode"), "kv_reuse": round(total("cached") / max(1, total("prompt")), 3),
            "e2e_median_s": round(statistics.median(r["e2e"] for r in rows), 2), "rows": rows}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "tool_loading.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for mode, v in out["modes"].items():
        print(mode, {k: x for k, x in v.items() if k != "rows"})


if __name__ == "__main__":
    main()
