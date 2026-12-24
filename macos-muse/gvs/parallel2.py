#!/usr/bin/env python3
"""長い会話の並列が遅い理由: (A) 2件とも生成だけ、(B) 1件が生成中にもう1件が長い prefill、を分けて測る。"""
import json
import os
import signal
import sys
import threading
import time
import uuid

import bench  # agent.py のある場所を検索パスに加えるので、先に読み込む
import agent
from parallel import PROMPTS

LINES, TOKENS = 3000, 900


def messages(i, prompt):
    system = "".join(f"log {i}-{n}: request {n * 7919 % 100003} handled with status ok\n" for n in range(LINES))
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    agent.SAMPLING.update(temperature=0, seed=1)
    with bench.ExperimentServer(8) as client:
        def session():
            return "pp-" + uuid.uuid4().hex[:10]

        def generate(i, sid, stamps, ready=None):
            client.chat(messages(i, PROMPTS[i]), 1, "low", session_id=sid)
            if ready:
                ready.wait()
            client.chat(messages(i, PROMPTS[i]), TOKENS, "low", session_id=sid,
                        on_delta=lambda k, t: stamps.append(time.monotonic()))

        def rate(stamps, start, end):  # 区間内に届いた断片の数 / 秒 (断片はほぼ1トークン)
            return round(sum(start <= s < end for s in stamps) / (end - start), 1) if end > start else None

        # A: prefill を両方済ませてから、同時に生成する
        for n in (1, 2):
            ready, stamps = threading.Barrier(n), [[] for _ in range(n)]
            ids = [session() for _ in range(n)]
            threads = [threading.Thread(target=generate, args=(i, ids[i], stamps[i], ready)) for i in range(n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            start, end = max(s[0] for s in stamps), min(s[-1] for s in stamps)
            print(f"A 生成だけ {n}件: 1件ごと {[rate(s, start, end) for s in stamps]} tok/s", flush=True)
            for sid in ids:
                client.close_session(sid)
        # B: 1件の生成中に、もう1件が新しい長い会話を読み込む
        stamps, sid, other = [], session(), session()
        worker = threading.Thread(target=generate, args=(0, sid, stamps))
        worker.start()
        while len(stamps) < 100 and worker.is_alive():
            time.sleep(0.1)
        start = time.monotonic()
        client.chat(messages(7, PROMPTS[1]), 1, "low", session_id=other)
        end = time.monotonic()
        worker.join()
        before = rate(stamps, stamps[0], start)
        print(f"B 相手の prefill ({end - start:.1f}s) の前 {before} tok/s → 最中 {rate(stamps, start, end)} tok/s "
              f"→ 後 {rate(stamps, end, stamps[-1])} tok/s", flush=True)
        client.close_session(sid)
        client.close_session(other)


if __name__ == "__main__":
    main()
