#!/usr/bin/env python3
"""エージェンティックサーチの比較。LLM と道具は同じで、mem_search の順位の付け方だけを変える。

  .venv/bin/python agentbench.py --out results/agent.json [--tasks 30]
  .venv/bin/python agentbench.py --out results/contention.json --contention

記憶の採否は LLM が mem_read で確かめて決める。UCE は候補と順序を変えるだけ。
--contention は、UCE の符号化を裏で走らせると LLM の生成がどれだけ遅くなるかを測る。
"""
import argparse
import json
import os
import re
import statistics
import sys
import threading
import time

import common
import retrieval

sys.path.insert(0, os.path.dirname(common.HERE))
import agent  # noqa: E402

SYSTEM = """あなたは過去の作業記録を調べて質問に答える係です。記録は記憶にあります。
mem_search で探し、当たりを mem_read で確かめ、answer で短く答えてください。source には根拠にした記録の番地を書きます。答えは記録の表記のまま書きます。
見つからなければ言葉を変えて探し直し、それでも無ければ answer に「不明」と書いてください。推測は不可。"""


def tool(name, description, **props):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": list(props)}}}


TOOLS = [
    tool("mem_search", "Search archived memory. Returns addresses with snippets; read a hit with mem_read before relying on it.",
         query={"type": "string", "description": "Words to look for"}),
    tool("mem_read", "Read the archived segment at an address.", addr={"type": "integer"}),
    tool("mem_prev", "Read the segment that precedes an address.", addr={"type": "integer"}),
    tool("mem_next", "Read the segment that follows an address.", addr={"type": "integer"}),
    tool("answer", "Give the final answer.", text={"type": "string"},
         source={"type": "integer", "description": "Address of the segment the answer comes from (0 if none)"}),
]
KIND_NAMES = {v: k for k, v in common.KINDS.items()}


def snippet(text, query):
    """memory.cpp と同じく、最初に見つかった語の周りを 240 字。全方式で同じ語の切り方を使う"""
    lower, at = text.lower(), None
    for term in re.findall(r"\w{2,}", common.bigrams(query).lower()):
        i = lower.find(term)
        if i >= 0 and (at is None or i < at):
            at = i
    begin = max(0, (at or 0) - 80)
    cut = text[begin:begin + 240].replace("\n", " ")
    return ("..." if begin else "") + cut + ("..." if begin + 240 < len(text) else "")


def run_task(server, r, mode, params, task):
    chunks = r.chunks
    store = r.bg if mode.endswith("-bg") else r.plain
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["question"]}]
    session = f"ucebench-{os.getpid()}-{time.monotonic_ns()}"
    m = {"llm_calls": 0, "prompt": 0, "prefill": 0, "decode": 0, "searches": 0, "uce_sec": 0.0,
         "candidates": [], "reads": [], "answer": "", "adopted": 0, "events": []}
    last_query, proposed = "", set()
    start = time.monotonic()
    for _ in range(8):
        t = time.monotonic()
        message, _, usage, _ = server.chat(messages, 4096, "low", tools=TOOLS, session_id=session)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        m["llm_calls"] += 1
        m["prompt"] += usage.get("prompt_tokens", 0)
        m["prefill"] += usage.get("prompt_tokens", 0) - cached
        m["decode"] += usage.get("completion_tokens", 0)
        m["events"].append(("llm", time.monotonic() - t))
        messages.append(message)
        calls = message.get("tool_calls") or []
        if not calls:
            m["answer"] = message.get("content") or ""
            break
        done = False
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
                if name == "answer":
                    m["answer"], done, out = str(args.get("text", "")), True, "ok"
                    m["adopted"] = int(args.get("source") or 0)
                elif name == "mem_search":
                    q = last_query = str(args["query"])
                    encoded = None
                    if mode not in ("A", "A-bg"):
                        t = time.monotonic()
                        encoded = r.encode_query(q)
                        m["uce_sec"] += time.monotonic() - t
                    hits = r.rank(mode, q, encoded, params, n=8)
                    m["searches"] += 1
                    m["candidates"] += hits
                    out = "".join(f"#{a} [{KIND_NAMES.get(chunks[a - 1]['kind'])}]\n  {snippet(chunks[a - 1]['text'], q)}\n"
                                  for a in hits)
                    extra = [a for a in store.predict(q, 4) if a not in hits]  # Engramer の手掛かり (既存と同じ)
                    proposed.update(extra)
                    if extra:
                        out += "Addresses read after similar searches before (hints, not matches):\n" + "".join(
                            f"#{a}\n  {chunks[a - 1]['text'][:160]}\n" for a in extra)
                    out = out or "no hits: nothing like that is in memory."
                elif name in ("mem_read", "mem_prev", "mem_next"):
                    addr = int(args["addr"]) + {"mem_read": 0, "mem_prev": -1, "mem_next": 1}[name]
                    if 1 <= addr <= len(chunks):
                        out = f"#{addr}\n{chunks[addr - 1]['text']}"
                        m["reads"].append(addr)
                        if last_query:
                            store.observe(last_query, addr)
                    else:
                        out = "error: no segment at that address"
                else:
                    out = "error: unknown tool"
            except (ValueError, KeyError, TypeError) as e:
                out = f"error: {e}"
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": out})
        if done:
            break
    server.close_session(session)
    m["latency"] = time.monotonic() - start
    squash = lambda s: re.sub(r"\s+", "", s).lower()
    gold = set(task["gold"])
    m["gold"] = sorted(gold)
    m["success"] = squash(task["answer"]) in squash(m["answer"])
    m["found"] = bool(gold & (set(m["candidates"]) | set(m["reads"])))
    m["read_gold"] = bool(gold & set(m["reads"]))
    m["wrong_reads"] = sum(a not in gold for a in m["reads"])
    return m


def summarize(rows):
    n = len(rows)
    mean = lambda k: sum(r[k] for r in rows) / n
    reads = sum(len(r["reads"]) for r in rows)
    return {"tasks": n, "success": sum(r["success"] for r in rows), "found": sum(r["found"] for r in rows),
            "read_gold": sum(r["read_gold"] for r in rows),
            "adopted_wrong": sum(bool(r["adopted"]) and r["adopted"] not in r["gold"] for r in rows),
            "wrong_read_ratio": round(sum(r["wrong_reads"] for r in rows) / max(reads, 1), 3),
            "latency_median": round(statistics.median(r["latency"] for r in rows), 2),
            **{k: round(mean(k), 2) for k in ("latency", "llm_calls", "searches", "prompt", "prefill", "decode", "uce_sec")}}


def contention(server, out):
    """裏で符号化を回したときの LLM の速さ"""
    chunks = [json.loads(x) for x in open(os.path.join(common.DATA, "corpus.jsonl"), encoding="utf-8")]
    result = {}
    ask = [{"role": "user", "content": "1から200まで、1行に1つずつ数字を書いてください。"}]

    def measure():
        rates = []
        for _ in range(4):
            t = time.monotonic()
            _, _, usage, stats = server.chat(ask, 800, "low")
            first = stats["ttft"] or 0
            rates.append(usage.get("completion_tokens", 0) / (time.monotonic() - t - first))
        return statistics.median(rates)

    for device in (None, "mps", "cpu"):
        stop, count = threading.Event(), [0]
        worker = None
        if device:
            encoder = common.Encoder(device)

            def loop():
                i = 0
                while not stop.is_set():
                    encoder([chunks[i % len(chunks)]["text"]])
                    count[0] += 1
                    i += 1

            worker = threading.Thread(target=loop)
            worker.start()
        t = time.monotonic()
        rate = measure()
        stop.set()
        if worker:
            worker.join()
        result[device or "none"] = {"llm_tok_s": rate, "uce_chunks_per_s": count[0] / (time.monotonic() - t)}
        print(device or "none", result[device or "none"], flush=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", type=int, default=30)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--modes", default="A,A-bg,B,C,U-bg")
    ap.add_argument("--contention", action="store_true")
    args = ap.parse_args()
    server = agent.Server(args.port, 131072)
    server.start()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.contention:
        return contention(server, args.out)
    chunks = [json.loads(x) for x in open(os.path.join(common.DATA, "corpus.jsonl"), encoding="utf-8")]
    tasks = json.load(open(os.path.join(common.DATA, "tasks.json"), encoding="utf-8"))
    tasks = [t for t in tasks if t["split"] == "test"][:args.tasks]
    params = json.load(open(os.path.join(common.HERE, "results", "retrieval.json")))["params"]
    modes = args.modes.split(",")
    # 方式ごとに Engramer の学習を分けるため、記憶を作り直す
    retrievers = {}
    base = retrieval.Retriever(chunks, args.device)
    for mode in modes:
        r = retrieval.Retriever.__new__(retrieval.Retriever)
        r.__dict__.update(base.__dict__)
        r.plain = common.MemoryStore(os.path.join(os.path.dirname(base.index_path), "p-" + mode))
        r.bg = common.MemoryStore(os.path.join(os.path.dirname(base.index_path), "b-" + mode), common.bigrams)
        for c in chunks:
            r.plain.write(c["kind"], c["text"])
            r.bg.write(c["kind"], c["text"])
        retrievers[mode] = r
    rows = []
    for i, task in enumerate(tasks):
        # 順番の有利不利が出ないように、課題ごとに方式の順を回す
        for mode in modes[i % len(modes):] + modes[:i % len(modes)]:
            row = {"mode": mode, "task": i, **run_task(server, retrievers[mode], mode, params, task)}
            rows.append(row)
            print(f"{i:2} {mode:5} ok={row['success']!s:5} found={row['found']!s:5} calls={row['llm_calls']} "
                  f"{row['latency']:.1f}s", flush=True)
    summary = {m: summarize([r for r in rows if r["mode"] == m]) for m in modes}
    with open(args.out, "w", encoding="utf-8") as f:
        # 質問や記録の文は書かない (利用者の文章なので)
        json.dump({"params": params, "summary": summary,
                   "rows": [{k: v for k, v in r.items() if k != "answer"} for r in rows]}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(common.DATA, "agent-answers.json"), "w", encoding="utf-8") as f:
        json.dump([{**{k: r[k] for k in ("mode", "task", "answer", "success")},
                    "question": tasks[r["task"]]["question"], "gold": tasks[r["task"]]["answer"]} for r in rows],
                  f, ensure_ascii=False, indent=1)
    for m, s in summary.items():
        print(m, s)


if __name__ == "__main__":
    main()
