#!/usr/bin/env python3
"""KV 共有の効果だけを測る: ledger 条件で実際に送った入力を、同じ順に共有なし / ありへ送り直す。

生成は1トークンに固定するので、生成内容の違いに左右されず、入力の処理時間 (最初のトークンまで) を比べられる。
bench.py の ledger 条件の実行ログ (~/.museagent/gvs/runs/ws/ledger/) が必要。
"""
import json
import os
import signal
import sys
import time
import uuid

import bench

RESULT = os.path.join(bench.HERE, "results", "replay.json")


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    calls = []
    for pid in bench.select():
        with open(os.path.join(bench.RUNS, "ws", "ledger", pid, "transcript.jsonl"), encoding="utf-8") as f:
            calls += [(pid, json.loads(x)) for x in f]
    out = {}
    for name, entries in (("off", 0), ("on", 8), ("off2", 0), ("on2", 8)):  # 2回ずつ、交互に
        with bench.ExperimentServer(entries) as client:
            rows, start = [], time.monotonic()
            for pid, c in calls:
                session = "rp-" + uuid.uuid4().hex[:10]
                try:
                    _, _, usage, stats = client.chat(
                        [{"role": "system", "content": c["system"]}, {"role": "user", "content": c["user"]}], 1,
                        bench.LIMITS["effort"], session_id=session)
                finally:
                    closing = time.monotonic()
                    client.close_session(session)
                rows.append((stats["ttft"] or stats["sec"], time.monotonic() - closing, usage.get("prompt_tokens", 0),
                             (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)))
            out[name] = {"calls": len(rows), "wall_s": round(time.monotonic() - start, 1),
                         "ttft_s": round(sum(r[0] for r in rows), 1), "close_s": round(sum(r[1] for r in rows), 2),
                         "prompt_tok": sum(r[2] for r in rows), "cached_tok": sum(r[3] for r in rows)}
        print(name, out[name], flush=True)
    with open(RESULT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
