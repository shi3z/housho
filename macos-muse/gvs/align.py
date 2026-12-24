#!/usr/bin/env python3
"""KV 再利用で出力が変わるのは区切り位置のずれか: 再利用を 512 の倍数にそろえた場合とずらした場合で、共有なしと比べる。"""
import os
import signal
import sys
import uuid

import bench  # agent.py のある場所を検索パスに加えるので、先に読み込む
import agent

TARGETS = (512, 1024, 1536, 2048, 700, 1300)  # 再利用させたいトークン数 (512 の倍数4つと、ずれた2つ)
QUESTIONS = ("Explain step by step how to find the k-th smallest element in two sorted arrays.",
             "Design a rate limiter for a web API and discuss the trade-offs.")


def system(words):
    return "Background notes: " + " ".join("data" for _ in range(words))


def chat(client, words, user, max_tokens):
    session, streamed = "al-" + uuid.uuid4().hex[:10], []
    agent.SAMPLING.update(temperature=0, seed=1)
    try:
        _, _, usage, _ = client.chat([{"role": "system", "content": system(words)}, {"role": "user", "content": user}],
                                     max_tokens, "low", session_id=session, on_delta=lambda k, t: streamed.append(t))
    finally:
        client.close_session(session)
    return "".join(streamed), (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    words, warm = {}, {}
    with bench.ExperimentServer(8) as client:
        for target in TARGETS:  # 再利用トークン数が target になる長さを探してから、本番の出力を取る
            n = target - 40
            for _ in range(8):
                chat(client, n, "warm up", 1)
                hit = chat(client, n, QUESTIONS[0], 1)[1]
                if hit == target:
                    break
                n += target - hit
            words[target] = n
            for i, q in enumerate(QUESTIONS):
                chat(client, n, "warm up", 1)
                warm[target, i] = chat(client, n, q, 400)
    with bench.ExperimentServer(0) as client:
        for target in TARGETS:
            for i, q in enumerate(QUESTIONS):
                cold = chat(client, words[target], q, 400)[0]
                text, hit = warm[target, i]
                same = len(os.path.commonprefix([cold, text]))
                print(f"再利用 {hit}tok (512で割った余り {hit % 512}) 質問{i + 1}: "
                      + ("一致" if cold == text else f"{same}字目で分岐"), flush=True)


if __name__ == "__main__":
    main()
