#!/usr/bin/env python3
"""Step 1: UCE-Gemma 単体の評価 (日本語・英語・コード・ログ、言い換えと多義語、速度とメモリ)。

  .venv/bin/python step1.py --device mps --out results/step1-mps.json

--model は klpeng/uce-gemma を取得したディレクトリ。ネットワークは使わない。
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

SAMPLES = {
    "ja_chat": "明日の打ち合わせ、午後3時からに変更できますか？会議室はこちらで予約しておきます。",
    "en_chat": "Can we move tomorrow's meeting to 3pm? I'll book the room.",
    "rust": 'fn lookup(dir: &Path, key: &str) -> Result<Vec<u8>, io::Error> {\n    let mut f = File::open(dir.join(key))?;\n'
            "    let mut buf = Vec::new();\n    f.read_to_end(&mut buf)?;\n    Ok(buf)\n}",
    "python": "def retry(fn, times=3):\n    for i in range(times):\n        try:\n            return fn()\n"
              "        except TimeoutError:\n            time.sleep(2 ** i)\n    raise RuntimeError('gave up')",
    "cpp": "template <class T>\nvoid RingBuffer<T>::push(T value) {\n    std::lock_guard<std::mutex> lk(mu_);\n"
           "    data_[head_++ % cap_] = std::move(value);\n    cv_.notify_one();\n}",
    "ja_tech": "KVキャッシュを共有すると、同じ接頭辞を持つエージェント間でprefillを省けるため、スループットが上がる。",
    "en_tech": "Sharing the KV cache lets agents with a common prefix skip prefill, which raises throughput.",
    "ja_instruction": "画面の右側に、生成中のトークンと並行して動いているタスクの状況を常に表示して。",
    "error_log": "Traceback (most recent call last):\n  File \"webui.py\", line 40, in <module>\n"
                 "OSError: [Errno 48] Address already in use",
    "ja_error": "エラー: この model の最大コンテキスト長は 32768 トークンですが、34276 トークンが要求されました。",
}

# (名前, A, B)。same は概念が重なってほしい組、differ は同じ単語でも重なってほしくない組
PAIRS = {
    "same": [
        ("ja言い換え", "サーバーが起動できない。ポートが既に使われている。", "8000番が他のプロセスに占有されていて立ち上がらない。"),
        ("en paraphrase", "The build fails because a dependency is missing.", "Compilation breaks since a required library isn't installed."),
        ("日英", "テストが時間切れで失敗する。", "The test fails with a timeout."),
        ("日英2", "画面に表示される文章のレイアウトが崩れている。", "The layout of the text shown on screen is broken."),
        ("指示とコード", "失敗したら指数バックオフで3回まで再試行して。", SAMPLES["python"]),
        ("ja言い換え2", "古い会話を要約して文脈を短くする。", "履歴を圧縮してコンテキストの使用量を減らす。"),
    ],
    "differ": [
        ("スレッド", "掲示板のスレッドに返信が100件ついた。", "ワーカースレッドがデッドロックしている。"),
        ("python", "A python escaped from the zoo this morning.", "Upgrade to Python 3.12 before running the script."),
        ("キャッシュ", "支払いはキャッシュのみ受け付けます。", "ブラウザのキャッシュを削除してください。"),
        ("port", "The ship arrived at the port at dawn.", "The server listens on port 8080."),
        ("木", "庭の木の枝を剪定した。", "二分探索木の枝を削除する。"),
        ("token", "Insert a token into the arcade machine.", "The model generated 500 tokens."),
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/uce-gemma"))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    sys.path.insert(0, args.model)
    import _model  # 公式実装

    def mps_gb():
        return torch.mps.driver_allocated_memory() / 1e9 if args.device == "mps" else 0.0

    t = time.monotonic()
    model = _model.UCEGemma.from_pretrained(args.model, device=args.device)
    model.encode(["ウォームアップ"])
    report = {"device": args.device, "torch": torch.__version__, "load_sec": time.monotonic() - t,
              "threshold": model.config["binary_threshold"]}
    labels = model.concept_dict

    def encode(texts, batch=32):
        embeddings = model.embed(texts, batch_size=batch)
        return embeddings, model.encoder.encode(embeddings, batch_size=batch, binary=False)

    def top(row, n=12):
        return [{"id": c["concept_id"], "label": c["label"], "activation": round(c["activation"], 3),
                 "category": labels[c["concept_id"]].get("category")} for c in model.explain(row, top_n=n)]

    def active(row):
        return set(row.indices[row.data > report["threshold"]].tolist())

    _, matrix = encode(list(SAMPLES.values()))
    report["samples"] = {name: {"active": len(active(matrix[i])), "top": top(matrix[i])}
                         for i, name in enumerate(SAMPLES)}

    report["pairs"] = []
    for kind, pairs in PAIRS.items():
        for name, a, b in pairs:
            e, m = encode([a, b])
            x, y = active(m[0]), active(m[1])
            shared = x & y
            report["pairs"].append({
                "kind": kind, "name": name, "a": a, "b": b, "active": [len(x), len(y)],
                "jaccard": len(shared) / max(len(x | y), 1), "cosine": float(e[0] @ e[1]),
                "shared": [labels[c]["label"] for c in sorted(shared, key=lambda c: -min(m[0, c], m[1, c]))[:8]]})

    # 速度: 長さの違う入力を、バッチの大きさを変えて
    base = "エージェントは過去の作業記録を検索して、必要な部分だけを読み直す。"
    report["speed"] = []
    for chars in (40, 400, 2000):
        text = (base * (chars // len(base) + 1))[:chars]
        tokens = len(model.tokenizer(model.text_config["prompt"] + text)["input_ids"])
        for batch in (1, 8, 32):
            encode([text] * batch, batch)  # この形でのウォームアップ
            t, runs = time.monotonic(), 0
            while runs < 3 or time.monotonic() - t < 2:
                encode([text] * batch, batch)
                runs += 1
            sec = (time.monotonic() - t) / runs
            report["speed"].append({"chars": chars, "tokens": tokens, "batch": batch, "ms_per_batch": sec * 1000,
                                    "texts_per_sec": batch / sec, "tokens_per_sec": tokens * batch / sec})
    report["memory"] = {"mps_driver_gb": mps_gb(), "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    for name, s in report["samples"].items():
        print(f"\n## {name} (active {s['active']})")
        for c in s["top"][:8]:
            print(f"  {c['activation']:.3f} #{c['id']:<6} {c['label']}")
    print("\n## pairs")
    for p in report["pairs"]:
        print(f"  {p['kind']:6} {p['name']:14} jaccard={p['jaccard']:.2f} cos={p['cosine']:.2f} {p['shared'][:4]}")
    print("\n## speed")
    for s in report["speed"]:
        print(f"  {s['tokens']:5}tok batch={s['batch']:<3} {s['ms_per_batch']:8.1f} ms  {s['texts_per_sec']:7.1f} 件/s")
    print("\n## memory", report["memory"], "load", round(report["load_sec"], 1))


if __name__ == "__main__":
    main()
