#!/usr/bin/env python3
"""並列で遅くなる理由の切り分け: 生成を同時に1件 / 2件、投機的生成 (DFlash) あり / なし、会話の短い / 長いで比べる。

速度は生成区間 (最初のトークンから終了まで) の tok/s。2件のときは合計も出す。
"""
import json
import os
import signal
import sys
import threading
import time
import uuid

import bench  # agent.py のある場所を検索パスに加えるので、先に読み込む
import agent

PROMPTS = ("Write a Python LRU cache with TTL support, then explain each method in detail.",
           "Write a JavaScript event emitter with once/off support, then explain each method in detail.")
PADS, TOKENS = (0, 3000), 700  # 会話に足す行数 (1行は約15トークン)、生成トークン数


def one(client, lines, prompt, out, i):
    system = "".join(f"log {i}-{n}: request {n * 7919 % 100003} handled with status ok\n" for n in range(lines))
    session = "pl-" + uuid.uuid4().hex[:10]
    messages = [{"role": "system", "content": system or "You are a helpful assistant."}, {"role": "user", "content": prompt}]
    try:
        client.chat(messages, 1, "low", session_id=session)  # prefill を済ませ、生成だけを測る
        start = time.monotonic()
        _, _, usage, stats = client.chat(messages, TOKENS, "low", session_id=session)
        out[i] = (usage.get("completion_tokens", 0), start + (stats["ttft"] or 0), start + stats["sec"],
                  usage.get("prompt_tokens", 0))
    finally:
        client.close_session(session)


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    agent.SAMPLING.update(temperature=0, seed=1)
    results = []
    for dflash in ("--dflash", "--no-dflash"):
        with bench.ExperimentServer(8, [dflash]) as client:
            for lines in PADS:
                for n in (1, 2):
                    out = {}
                    threads = [threading.Thread(target=one, args=(client, lines, PROMPTS[i], out, i)) for i in range(n)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join()
                    each = [round(tok / (end - first), 1) for tok, first, end, _ in out.values()]
                    wall = max(v[2] for v in out.values()) - min(v[1] for v in out.values())
                    total = round(sum(v[0] for v in out.values()) / wall, 1)
                    results.append({"dflash": dflash == "--dflash", "prompt_tok": out[0][3], "parallel": n,
                                    "each_tps": each, "total_tps": total})
                    print(results[-1], flush=True)
    with open(os.path.join(bench.HERE, "results", "parallel.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
