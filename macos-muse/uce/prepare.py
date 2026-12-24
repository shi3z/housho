#!/usr/bin/env python3
"""実際の履歴を固定し、そこから探索の課題を作る (推論サーバーの LLM を使う)。

  .venv/bin/python prepare.py [--questions 80]

課題は「ある記録を後で探す利用者の質問」と「その記録にそのまま現れる答え」。UCE の結果は見ずに作る。
出力は ~/.museagent/uce-bench/ (利用者の文章を含むのでリポジトリに入れない)。
"""
import argparse
import json
import os
import random
import re
import sys

import common

sys.path.insert(0, os.path.dirname(common.HERE))
import agent  # noqa: E402

PROMPT = """下の記録は、あるエージェントの過去の作業ログの一部です。
後日この記録の内容を知りたくなった利用者が、エージェントに尋ねる質問を日本語で1つ作ってください。
- 利用者は記録の文面を覚えていません。自分の言葉で、何の話かが分かる具体性で尋ねます。
- 答えは記録の中にそのまま現れる短い文字列 (3〜40字) で、質問文には含めないこと。
- 適した内容が無い記録なら {{"skip": true}}。
JSON だけを出力: {{"question": "...", "answer": "..."}}

--- 記録 ---
{text}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--source", choices=["web", "claude"], default="web",
                    help="claude: 独立した評価セット。UCE_BENCH_DATA で別の置き場を指定し、全問を test にする")
    args = ap.parse_args()
    os.makedirs(common.DATA, exist_ok=True)
    corpus_path = os.path.join(common.DATA, "corpus.jsonl")
    if os.path.exists(corpus_path):  # 履歴は増え続けるので、一度固定したら作り直さない
        chunks = [json.loads(x) for x in open(corpus_path, encoding="utf-8")]
    else:
        chunks = common.claude_chunks() if args.source == "claude" else common.history_chunks()
        with open(corpus_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)
    print("chunks", len(chunks))

    server = agent.Server(args.port, 131072)
    server.start()
    order = [i for i, c in enumerate(chunks) if len(c["text"]) >= 200]
    random.Random(args.seed).shuffle(order)
    tasks = []
    for i in order:
        if len(tasks) >= args.questions:
            break
        text = chunks[i]["text"]
        prompt = PROMPT.format(text=text)
        if args.source == "claude":  # 同じ種類の値が何度も出る履歴なので、どれのことかを特定させる
            prompt = prompt.replace("JSON だけを出力", "- どの作業のどの時点の話か、一つに決まるように尋ねます。\nJSON だけを出力")
        message, *_ = server.chat([{"role": "user", "content": prompt}], 2048, "low")
        found = re.search(r"\{.*\}", message.get("content") or "", re.S)
        try:
            item = json.loads(found.group(0)) if found else {}
        except ValueError:
            continue
        q, a = str(item.get("question") or ""), str(item.get("answer") or "")
        if not (q and 3 <= len(a) <= 40 and a in text and a not in q):
            continue
        holders = [j for j, c in enumerate(chunks) if a in c["text"]]
        if len(holders) > 3:  # どこにでもある答えは、探索の成否を測れない
            continue
        # MemoryStore のアドレスは書き込み順の 1 始まり
        tasks.append({"question": q, "answer": a, "gold": [j + 1 for j in holders], "from": i + 1})
        print(len(tasks), q[:60], "->", a[:30], flush=True)
    dev = 0 if args.source == "claude" else len(tasks) * 3 // 10
    for n, t in enumerate(tasks):
        t["split"] = "dev" if n < dev else "test"
    with open(os.path.join(common.DATA, "tasks.json"), "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=1)
    print("tasks", len(tasks), "dev", dev)


if __name__ == "__main__":
    main()
