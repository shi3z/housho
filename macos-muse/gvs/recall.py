#!/usr/bin/env python3
"""再利用した KV が正しいかの確認: 共通の前置きに置いたランダムな値を、後の呼び出しで正確に読み出せるか。"""
import os
import random
import re
import signal
import sys
import uuid

import bench  # agent.py のある場所を検索パスに加えるので、先に読み込む
import agent

SIZES, ASK, TRIALS = (100, 400, 1500), 20, 4


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    for name, entries in (("off", 0), ("on", 8)):
        with bench.ExperimentServer(entries) as client:
            def chat(system, user):
                session = "rc-" + uuid.uuid4().hex[:10]
                agent.SAMPLING.update(temperature=0, seed=1)
                try:
                    message, _, usage, _ = client.chat(
                        [{"role": "system", "content": system}, {"role": "user", "content": user}], 1500, "low",
                        session_id=session)
                finally:
                    client.close_session(session)
                return message.get("content") or "", (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            for size in SIZES:
                rng = random.Random(size)
                table = {f"K{i:04d}": f"{rng.randrange(10**8):08d}" for i in range(size)}
                system = "You answer from this table.\n" + "".join(f"{k} = {v}\n" for k, v in table.items())
                chat(system, "Reply with the single word OK.")  # 前置きを KV に載せる
                right = total = cached = 0
                for _ in range(TRIALS):
                    keys = rng.sample(sorted(table), ASK)
                    text, hit = chat(system, f"List the values of {', '.join(keys)}. One per line as KEY = VALUE.")
                    got = dict(re.findall(r"(K\d{4})\s*=\s*(\d+)", text))
                    right += sum(got.get(k) == table[k] for k in keys)
                    total += len(keys)
                    cached += hit
                print(f"{name} 表{size}行: 正解 {right}/{total} (再利用 平均{cached // TRIALS}tok)", flush=True)


if __name__ == "__main__":
    main()
