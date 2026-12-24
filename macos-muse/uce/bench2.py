#!/usr/bin/env python3
"""複数の seed と2つの評価セットでのエージェント探索。途中で止めても続きから走る。

  .venv/bin/python bench2.py --name main --modes A,M3,H --seeds 1,2,3
  .venv/bin/python bench2.py --summary --name main

M3      現在の検索と文字 trigram 検索の順位を合成
H       M3 の2つと Gemma 埋め込みの順位を合成
X+info  X に、記録の出所 (どの作業の何番目か) の表示と、版を確かめる指示を足す
実行ログ (質問、回答、記録の本文を含む) は利用者のデータ置き場の runs/ に、数値だけを results/ に書く。
"""
import argparse
import json
import signal
import os
import random
import re
import statistics
import sys
import tempfile
import time
import unicodedata

import agentbench
import common
import retrieval

sys.path.insert(0, os.path.dirname(common.HERE))
import agent  # noqa: E402

SETS = {"web": ("~/.museagent/uce-bench", 30), "indep": ("~/.museagent/uce-bench2", 60)}
RUNS = os.path.expanduser("~/.museagent/uce-bench/runs")
INFO = ("\n記録には出所 (作業名と、その作業の中の順番。順番が大きいほど新しい) が付きます。似た値が複数の作業や版にあるときは、"
        "mem_prev / mem_next で前後を読んで質問がどれを指すか確かめてください。区別できなければ最も新しいものを答え、"
        "ほかの版があることを一言添えてください。")
JUDGE = """質問への回答を採点します。正解は作業記録の表記そのままです。
区切りや単位、言い換え、前後の語の省略といった表記の違いは正しいとします。値が違う、別の対象や別の版の値、「不明」、空は誤りです。
回答に候補が並んでいるときは、主な答えとして示したものだけを見ます。
JSON だけを出力: {{"correct": true または false}}

質問: {q}
正解: {gold}
回答: {answer}"""


def norm(s):
    return re.sub(r"[\s、，,。・\"'`「」『』*：:]+", "", unicodedata.normalize("NFKC", s)).lower()


def grade(server, question, gold, answer):
    """(正否, 判定方法)"""
    if norm(gold) in norm(answer):
        return True, "rule"
    if not answer.strip():
        return False, "empty"
    agent.SAMPLING["seed"] = 1
    message, *_ = server.chat([{"role": "user", "content": JUDGE.format(q=question, gold=gold, answer=answer[:1500])}],
                              1024, "low")
    found = re.search(r'"correct"\s*:\s*(true|false)', message.get("content") or "")
    if not found:
        return False, "judge-unreadable"
    return found.group(1) == "true", "judge"


class Set:
    def __init__(self, name, device):
        path, n = SETS[name]
        self.name, self.dir = name, os.path.expanduser(path)
        self.chunks = [json.loads(x) for x in open(os.path.join(self.dir, "corpus.jsonl"), encoding="utf-8")]
        tasks = json.load(open(os.path.join(self.dir, "tasks.json"), encoding="utf-8"))
        self.tasks = [t for t in tasks if t["split"] == "test"][:n]
        # 出所の表示用: 記録ごとの (作業番号, 作業内の順番)
        sessions, count, self.where = {}, {}, []
        for c in self.chunks:
            f = c["source"].split("#")[0]
            sessions.setdefault(f, len(sessions) + 1)
            count[f] = count.get(f, 0) + 1
            self.where.append((f, count[f]))
        self.where = [f"作業{sessions[f]} の {i}/{count[f]}" for f, i in self.where]

    def retriever(self, mode, base):
        """方式ごとに記憶を作り直し、Engramer の学習が混ざらないようにする"""
        method = mode.split("+")[0]
        r = retrieval.Retriever.__new__(retrieval.Retriever)
        r.chunks = self.chunks
        r.plain = common.MemoryStore(tempfile.mkdtemp(prefix="b2-"))
        for c in self.chunks:
            r.plain.write(c["kind"], c["text"])
        r.bg = r.plain
        if method in ("M3", "ng3", "H"):
            r.tri = common.MemoryStore(tempfile.mkdtemp(prefix="b2-"), ngram="3")
            for c in self.chunks:
                r.tri.write(c["kind"], c["text"])
        if method in ("U", "H"):
            r.encoder, r.index, r.dense = base
        return r


class Retriever(retrieval.Retriever):
    def rank(self, method, query, encoded=None, params=retrieval.PARAMS, n=20):
        method = method.split("+")[0]
        if method == "ng3":
            return self.tri.search(query, n)
        if method == "M3":
            return retrieval.rrf(self.plain.search(query, 50), self.tri.search(query, 50))[:n]
        if method == "H":
            dense = super().rank("dense", query, encoded, params, 50)
            return retrieval.rrf(self.plain.search(query, 50), self.tri.search(query, 50), dense)[:n]
        return super().rank(method, query, encoded, params, n)


def run_task(server, s, r, mode, params, task):
    info = mode.endswith("+info")
    system = agentbench.SYSTEM + (INFO if info else "")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": task["question"]}]
    session = f"b2-{os.getpid()}-{time.monotonic_ns()}"
    gold = set(task["gold"])
    m = {"llm_calls": 0, "prompt": 0, "prefill": 0, "decode": 0, "candidates": [], "reads": [], "answer": "",
         "adopted": 0, "steps": []}
    start = time.monotonic()
    last_query = ""

    def step(type_, **data):
        m["steps"].append({"t": round(time.monotonic() - start, 2), "type": type_, **data})

    def head(a):
        return f"#{a} [{agentbench.KIND_NAMES.get(s.chunks[a - 1]['kind'])}]" + (f" {s.where[a - 1]}" if info else "")

    try:
        for _ in range(8):
            message, _, usage, _ = server.chat(messages, 4096, "low", tools=agentbench.TOOLS, session_id=session)
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            m["llm_calls"] += 1
            m["prompt"] += usage.get("prompt_tokens", 0)
            m["prefill"] += usage.get("prompt_tokens", 0) - cached
            m["decode"] += usage.get("completion_tokens", 0)
            messages.append(message)
            calls = message.get("tool_calls") or []
            if not calls:
                m["answer"] = message.get("content") or ""
                step("answer", text=m["answer"], source=0)
                break
            done = False
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                    if name == "answer":
                        m["answer"], done, out = str(args.get("text", "")), True, "ok"
                        m["adopted"] = int(args.get("source") or 0)
                        step("answer", text=m["answer"], source=m["adopted"])
                    elif name == "mem_search":
                        q = last_query = str(args["query"])
                        encoded = r.encode_query(q) if mode.split("+")[0] in ("U", "H") else None
                        hits = r.rank(mode, q, encoded, params, n=8)
                        m["candidates"] += hits
                        step("search", query=q, hits=hits)
                        out = "".join(f"{head(a)}\n  {agentbench.snippet(s.chunks[a - 1]['text'], q)}\n" for a in hits)
                        extra = [a for a in r.plain.predict(q, 4) if a not in hits]
                        if extra:
                            out += "Addresses read after similar searches before (hints, not matches):\n" + "".join(
                                f"{head(a)}\n  {s.chunks[a - 1]['text'][:160]}\n" for a in extra)
                        out = out or "no hits: nothing like that is in memory."
                    elif name in ("mem_read", "mem_prev", "mem_next"):
                        addr = int(args["addr"]) + {"mem_read": 0, "mem_prev": -1, "mem_next": 1}[name]
                        if 1 <= addr <= len(s.chunks):
                            out = f"{head(addr)}\n{s.chunks[addr - 1]['text']}"
                            m["reads"].append(addr)
                            step("read", tool=name, addr=addr)
                            if last_query:
                                r.plain.observe(last_query, addr)
                        else:
                            out = "error: no segment at that address"
                    else:
                        out = "error: unknown tool"
                except (ValueError, KeyError, TypeError) as e:
                    out = f"error: {e}"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": out})
            if done:
                break
    finally:
        server.close_session(session)
    m["latency"] = time.monotonic() - start
    m["found"] = bool(gold & (set(m["candidates"]) | set(m["reads"])))
    m["read_gold"] = bool(gold & set(m["reads"]))
    m["gold"] = sorted(gold)
    return m, messages


def summarize(rows, seed=0):
    out = {}
    modes = list(dict.fromkeys(r["mode"] for r in rows))
    for name in ["all"] + list(dict.fromkeys(r["set"] for r in rows)):
        sub = [r for r in rows if name in ("all", r["set"])]
        out[name] = {}
        per_task = {}
        for r in sub:
            per_task.setdefault((r["set"], r["task"], r["mode"]), {})[r["seed"]] = r["success"]
        for mode in modes:
            x = [r for r in sub if r["mode"] == mode]
            mean = lambda k: round(sum(r[k] for r in x) / len(x), 3)
            v = {"runs": len(x), "success_rate": mean("success"), "found_rate": mean("found"),
                 "read_gold_rate": mean("read_gold"),
                 "success_by_seed": {str(k): sum(r["success"] for r in x if r["seed"] == k)
                                     for k in sorted({r["seed"] for r in x})},
                 "latency_median": round(statistics.median(r["latency"] for r in x), 2),
                 **{k: mean(k) for k in ("latency", "llm_calls", "prompt", "prefill", "decode")}}
            # A との差: 課題を単位にした bootstrap の95%区間 (seed は課題内で平均する)
            diffs = [statistics.mean(per_task[s, t, mode].values()) - statistics.mean(per_task[s, t, "A"].values())
                     for s, t, m in per_task if m == mode and (s, t, "A") in per_task]
            if mode != "A" and diffs:
                rng = random.Random(seed)
                boot = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(4000))
                v["diff_vs_A"] = [round(statistics.mean(diffs), 3), round(boot[100], 3), round(boot[3899], 3)]
            out[name][mode] = v
    return out


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # finally を通して終了する
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--modes", default="A,M3,H")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--sets", default="web,indep")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--summary", action="store_true", help="記録済みの実行を集計するだけ")
    args = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    log = os.path.join(RUNS, args.name + ".jsonl")
    done = [json.loads(x) for x in open(log, encoding="utf-8")] if os.path.exists(log) else []
    if not args.summary:
        server = agent.Server(args.port, 131072)
        server.start()
        modes, seeds = args.modes.split(","), [int(x) for x in args.seeds.split(",")]
        sets = [Set(n, "mps") for n in args.sets.split(",")]
        params = json.load(open(os.path.join(common.HERE, "results", "retrieval.json")))["params"]
        bases = {}
        if any(m.split("+")[0] in ("U", "H") for m in modes):
            encoder = common.Encoder("mps")
            for s in sets:
                index = common.ConceptIndex(os.path.join(tempfile.mkdtemp(prefix="b2-"), "c.jsonl"))
                concepts, dense = encoder([c["text"] for c in s.chunks])
                for i, (c, chunk) in enumerate(zip(concepts, s.chunks)):
                    index.add(i + 1, c, chunk["source"])
                bases[s.name] = (encoder, index, dense)
        finished = {(r["set"], r["task"], r["mode"], r["seed"]) for r in done}
        with open(log, "a", encoding="utf-8") as f:
            for seed in seeds:
                for s in sets:
                    retrievers = {}
                    for mode in modes:
                        retrievers[mode] = s.retriever(mode, bases.get(s.name))
                        retrievers[mode].__class__ = Retriever
                    for i, task in enumerate(s.tasks):
                        for mode in modes[i % len(modes):] + modes[:i % len(modes)]:
                            if (s.name, i, mode, seed) in finished:
                                continue
                            agent.SAMPLING["seed"] = seed
                            m, messages = run_task(server, s, retrievers[mode], mode, params, task)
                            ok, how = grade(server, task["question"], task["answer"], m["answer"])
                            row = {"set": s.name, "task": i, "mode": mode, "seed": seed, "success": ok, "graded_by": how,
                                   **m, "question": task["question"], "expected": task["answer"], "messages": messages}
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            f.flush()
                            done.append(row)
                            print(f"seed={seed} {s.name} {i:2} {mode:6} ok={ok!s:5} ({how}) found={m['found']!s:5} "
                                  f"calls={m['llm_calls']} {m['latency']:.1f}s", flush=True)
    keys = ("set", "task", "mode", "seed", "success", "graded_by", "found", "read_gold", "llm_calls", "prompt",
            "prefill", "decode", "latency")
    summary = summarize(done)
    with open(os.path.join(common.HERE, "results", f"bench2-{args.name}.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": [{k: r[k] for k in keys} for r in done]}, f, ensure_ascii=False, indent=1)
    for name, table in summary.items():
        print("==", name)
        for mode, v in table.items():
            print(f"{mode:7}", v)


if __name__ == "__main__":
    main()
