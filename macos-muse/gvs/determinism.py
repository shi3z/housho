#!/usr/bin/env python3
"""KV の再利用で出力が変わるかを確かめる: 同じ入力を温度 0 で、共有なし (2回) と共有ありへ送って比べる。

共有なし同士も食い違うなら、差は KV の再利用ではなくサーバーの非決定性による。
bench.py の ledger 条件の実行ログが必要。
"""
import json
import os
import signal
import sys
import uuid

import bench  # agent.py のある場所を検索パスに加えるので、先に読み込む
import agent

PROBLEMS = ("arc192_a", "abc394_g", "arc191_d", "abc389_g")  # 共有ありだけが解けなかった問題
CALLS, TOKENS = 4, 400  # 1問あたりの呼び出し数、1回の生成上限


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    calls = []
    for pid in PROBLEMS:
        pid = next(p for p in bench.select() if p.endswith(pid))
        with open(os.path.join(bench.RUNS, "ws", "ledger", pid, "transcript.jsonl"), encoding="utf-8") as f:
            calls += [(pid, json.loads(x)) for x in f][:CALLS]
    out = {}
    for name, entries in (("off", 0), ("off2", 0), ("on", 8)):
        with bench.ExperimentServer(entries, sys.argv[1:]) as client:  # 例: --no-dflash
            rows = []
            for pid, c in calls:
                session, streamed = "dt-" + uuid.uuid4().hex[:10], []
                agent.SAMPLING.update(temperature=0, seed=1)
                try:
                    _, _, usage, _ = client.chat(
                        [{"role": "system", "content": c["system"]}, {"role": "user", "content": c["user"]}], TOKENS,
                        bench.LIMITS["effort"], session_id=session, on_delta=lambda k, t: streamed.append(t))
                finally:
                    client.close_session(session)
                rows.append(("".join(streamed), (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                             pid, c["role"]))
            out[name] = rows
        print(name, "done", flush=True)
    for a, b in (("off", "off2"), ("off", "on")):
        same = [x[0] == y[0] for x, y in zip(out[a], out[b])]
        print(f"{a} vs {b}: 一致 {sum(same)}/{len(same)}")
        for x, y, ok in zip(out[a], out[b], same):
            if not ok:
                n = len(os.path.commonprefix([x[0], y[0]]))
                print(f"  {x[2]} {x[3]}: {n}字目で分岐 (再利用 {y[1]}tok) {x[0][n:n+40]!r} / {y[0][n:n+40]!r}")
    with open(os.path.join(bench.HERE, "results", f"determinism{''.join(sys.argv[1:])}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
