#!/usr/bin/env python3
"""推論サーバーのスループット計測。プリフィル / デコード / 同時実行の合計。"""
import json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import agent

WORDS = "alpha river stone cloud python memory window garden signal orbit".split()
CODE = "\nWrite a Python implementation of a red-black tree with insert and delete."

def ask(server, n_words, max_tokens, seed, session=None):
    r = random.Random(seed)
    text = f"[{seed}] " + " ".join(r.choice(WORDS) for _ in range(n_words))
    t0 = time.time()
    _, _, u, st = server.chat([{"role": "user", "content": text + CODE}], max_tokens, "low", session_id=session)
    return {"prompt": u["prompt_tokens"], "out": u["completion_tokens"], "ttft": st["ttft"],
            "sec": st["sec"], "t0": t0, "t1": time.time()}

server = agent.Server(8000, 131072)
server.start()
results = {"single": [], "concurrent": []}
ask(server, 200, 50, seed=time.time_ns())  # ウォームアップ
for n in (1000, 4000, 16000):
    x = ask(server, n, 500, seed=time.time_ns())
    x["prefill_tps"] = x["prompt"] / x["ttft"]
    x["decode_tps"] = x["out"] / (x["sec"] - x["ttft"])
    results["single"].append(x)
    print(f"prompt {x['prompt']:6d}: prefill {x['prefill_tps']:.0f} tok/s, decode {x['decode_tps']:.1f} tok/s", flush=True)
for k in (1, 2, 3):
    with ThreadPoolExecutor(k) as pool:
        xs = list(pool.map(lambda i: ask(server, 100, 500, i * 7919 + k, f"bench-{k}-{i}"), range(k)))
    wall = max(x["t1"] for x in xs) - min(x["t0"] for x in xs)
    total = sum(x["out"] for x in xs)
    for i in range(k):
        server.close_session(f"bench-{k}-{i}")
    results["concurrent"].append({"n": k, "out": total, "wall": wall, "tps": total / wall})
    print(f"同時 {k}: 出力合計 {total}tok / {wall:.1f}s = {total / wall:.1f} tok/s", flush=True)
json.dump(results, open(os.path.join(ROOT, "bench/results/throughput.json"), "w"), indent=1)
