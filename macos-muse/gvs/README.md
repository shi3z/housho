# Ledger-based zero-shot self-orchestration (GVS5H) の実験

[GVS5H](https://github.com/slee-persis/GVS5H) (MIT) の Manager / Worker ループを、Housho の推論 API の上で
最小限の形にして、単発生成と比べる。推論エンジンは変更していない。

## Housho との対応

| GVS5H | ここでの実装 | C++ 版 Housho で対応するもの |
|---|---|---|
| Manager / Worker (同じモデル) | `ledger.py` から muse-inference を呼ぶ | lead / spawn |
| 毎回まっさらなコンテキスト | 呼び出しごとに新しい `session_id`、終わったら削除 | 新しい context |
| Ledger: plan / notes / tasks / solution | 1問ごとの4ファイル | working memory と task board |
| KV の共有 | サーバーの `--prefix-cache-entries` (0 / 8) | fork、snapshot |
| サンプルテストの実行 | `judge.py` (sandbox-exec で隔離) | - |

C++ 版は CUDA 前提でこの Mac では動かないため、`macos-muse/` 側で行う。`src/server/serve.cpp` の
「ledger」は費用の記録で、ここでの Ledger とは別物。Engrammer は変更せず、使ってもいない。

本家との違い: KV を再利用できるように、全役割の system を「共通の前置き + 問題文」にした。
反復は最大5回、生成は1問あたり合計6万トークン (1回1.6万) まで。逐次実行のみ。

## 条件

| 名前 | 内容 |
|---|---|
| single | 問題を1回で解かせる |
| single-retry | 対照。サンプルテストに落ちたら結果を見せて書き直させる (役割分担と Ledger なし) |
| ledger | Manager / Worker + Ledger、KV 共有なし |
| ledger-kv | 同じ入力の作り方で、KV 共有あり |

問題は LiveCodeBench v6 の AtCoder から固定の乱数で選んだ medium 6問と hard 10問。
採点は非公開テスト。モデルは muse-inference の `glimmer_1_5` (metal-int4-text)、reasoning_effort=low。

```sh
# 問題を ~/.museagent/gvs/test6.jsonl に置く (huggingface: livecodebench/code_generation_lite)
python3 -m venv ~/.museagent/gvs/venv && ~/.museagent/gvs/venv/bin/pip install numpy sortedcontainers scipy networkx
../.venv/bin/python bench.py       # 途中で止めても続きから走る
../.venv/bin/python replay.py      # KV 共有の効果だけを、同じ入力を送り直して測る
```

## 結果

16問。「1回目 / 2回目」は乱数 (`--seed`) を変えた繰り返し。

| 条件 | 正解 1回目 | 正解 2回目 | 生成トークン/問 (1回目) |
|---|---|---|---|
| single | 9 | - | 約2,800 |
| single-retry | 13 | - | 約4,100 |
| ledger | 14 | 10 | 約7,700 |
| ledger-kv | 10 | 12 | 約7,700 |

- 同じ設定でも、乱数を変えるだけで 16問中4問の正否が入れ替わる。3〜4問の差は偶然で起こる。
- Ledger (2回の平均 12問) が single-retry (13問、1回) より良いという証拠はない。単発より良いのは、
  主にサンプルテストの結果を返して書き直させる効果と考えられる。
- KV 共有は出力を変えるが、正解数の差は確認できない (2回の合計 24/32 と 22/32)。
  入力の処理時間は約46%短い (`replay.py`: 627・631秒 → 342・334秒)。
- 時間の比較は、途中で Web UI と GPU を共有した区間があるので参考値。
- ピークメモリは ledger-kv が約5.7GB、ほかは約4GB (重み約15GBは別)。

## KV 再利用と並列の調査 (2026-12-24)

- 温度0で同じ入力を送ると、共有なし同士は 16/16 一致、共有ありは 1/16 (DFlash なしでは 0/16)。
  再利用を 512 トークンの倍数にそろえても分岐した。共通部分からの値の読み出しは、共有ありでも 240/240 正解。
  分岐の根本原因 (ネイティブの worker の再利用経路) は未特定。
- 約4.7万トークンの会話: 生成は1件 52 tok/s、2件で 35 と 36 tok/s。相手の prefill 中は 3 tok/s。
  prefill は単独で約350 tok/s (47124 トークンで 135秒)。
- スクリプト: `determinism.py`、`align.py`、`recall.py`、`parallel.py`、`parallel2.py`。
