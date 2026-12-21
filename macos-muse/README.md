# macos-muse: Muse Glimmer を Apple silicon の Mac で動かすエージェントハーネス

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch) を
[muse-inference](https://github.com/meta-models/muse-inference) (公式の推論エンジン) で動かし、
ツールを使って自律的にタスクを進めるコーディングエージェントと、Terminal-Bench 2.1 への接続部分。
このディレクトリは、CUDA 向けの HOUSHO 本体 (リポジトリのルート) とは独立している。Mac 版の共通ベースとして使う。

- 推論は公式の muse-inference をそのまま使う (このブランチは推論エンジンを変更しない)。
- Python は標準ライブラリだけ (`agent.py`)。ベンチマーク用に Harbor を別の venv に入れる。
- 動作を確認した環境: M4 Max (40 GPU コア、128GB)、macOS 26.5、Python 3.12、muse-inference 0.1.0rc7。
  **M3 Ultra では未検証** (このブランチを M3 Ultra で初めて動かすときの手順は下記)。

## 必要なもの

| | |
|---|---|
| Mac | Apple silicon、macOS 26.2 以降 (muse-inference の要件) |
| ツール | [uv](https://docs.astral.sh/uv/)、git |
| ディスク | モデル約16GB (`~/.cache/huggingface`)。Terminal-Bench を回すなら Docker のイメージ用に追加で数十GB |
| ベンチマークを回す場合 | Docker Desktop (Rosetta を有効にする。タスクのイメージは amd64) |

## セットアップと起動 (M3 Ultra でも同じ)

```sh
git clone https://github.com/shi3z/housho.git
cd housho && git checkout feature/macos-muse && cd macos-muse

uv venv --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install --prerelease=allow "muse-inference==0.1.0rc7"
.venv/bin/muse-inference pull glimmer_1_5        # metal-int4-text、約16GB。認証は不要

./agent.py -C ~/work/some-project                # 対話モード。推論サーバーは自動で起動する
./agent.py -C ~/work/some-project -p "テストを直して"   # ワンショット
```

推論サーバーだけを別に起動することもできる (ハーネスは `127.0.0.1:8000` が起動済みならそれを再利用する)。

```sh
.venv/bin/muse-inference serve --port 8000 --context 131072
curl -s http://127.0.0.1:8000/v1/models
```

| オプション・環境変数 | 内容 |
|---|---|
| `--effort low/medium/high/xhigh` | 思考の量。既定 `medium` |
| `--ctx N` | コンテキスト長。既定 131072。サーバーを起動するときだけ効く |
| `--port`, `--model` | ポート、ローカルの `.pte` |
| `--auto` / `--dangerously-skip-permissions` | 権限確認の省略 (権限確認はサンドボックスではない) |
| `MUSEAGENT_PORT`, `MUSEAGENT_EFFORT` | ベンチマーク用アダプタのポートと effort |

ハードウェア固有の値 (コア数、メモリ、パス) はコードに入っていない。保存先は `~/.museagent/` (セッションログとサーバーログ)。

## Terminal-Bench 2.1 を回す

Harbor 0.30.0 を `bench/.venv` に入れ、公式のタスク (89問)・イメージ・verifier・制限時間をそのまま使う。
エージェント本体は Mac 上で動き、ファイル操作と bash だけがタスクのコンテナ内で実行される。
Web 検索ツールは無効にしてある。

```sh
cd bench
./run_tb.sh smoke bn-fit-modify                  # 1〜数問を試す: ./run_tb.sh <ジョブ名> <タスク名>...
./run_full.sh medium full-medium                 # 全89問 (effort ごとに別ジョブ。中断しても同じ引数で再開できる)
python3 summarize.py --out out/full-medium full-medium   # 合否・prefill/decode・トークン・Tasks/hour
python3 analyze_timeouts.py full-medium          # 時間切れタスクの時間分解 (推定を含む。冒頭の説明を読むこと)
```

- `run_full.sh` は終わったタスクの Docker イメージ (`alexgshaw/*` だけ) を消して、ディスクを空ける (`image_gc.py`)。他のイメージには触らない。
- 89問の最大の所要時間は制限時間の合計で約42時間。実際は十数時間の見込み (M4 Max での実行中の値)。
- 8問は `memory_mb` が 8192 を要求する。Docker Desktop の VM メモリが足りないと動かないので、メモリの多い M3 Ultra では VM のメモリを増やしておく。
- amd64 イメージは Rosetta で動くため、コンテナ内のコンパイルや計算は実機より遅い。結果を比べるときはこの影響を書く。
- 推論時間とコンテナ内のコマンド時間は、`summarize.py` が別々に集計する。

## 依存関係と再現性

| | 版・出典 |
|---|---|
| muse-inference | 0.1.0rc7 (PyPI、macOS arm64 の wheel)。ネイティブワーカーは ExecuTorch の特定コミットからビルド済み |
| モデル | `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` の `metal-int4-text` (重みはこのリポジトリに含めない) |
| Harbor | 0.30.0 (`bench/.venv` に自動で入る) |
| Terminal-Bench | 2.1 (`harbor download terminal-bench/terminal-bench-2-1`) |
| Docker | Docker Desktop (確認した版: 29.2.1) |

## このブランチに含まれないもの

- **モデルの重み、認証情報、実行ログ、ベンチマーク結果の生データ。** `.gitignore` で除外してある。
- **性能解析・プロファイリング用のスクリプト** (DFlash の検証長スイープ、ワーカーの計測版ビルド、roofline など) は別のリポジトリで管理する。
  このブランチのハーネスとは、`agent.Server` (推論サーバーの起動と呼び出し) と上記の `bench/` だけでつながる。
  再現に必要なもの: このディレクトリの `.venv` (muse-inference)、Python 3.12、macOS の Xcode (計測版ワーカーをビルドする場合のみ)。
- 動作を確認していない試作 (Deadline-aware / Progress-aware の介入、Adaptive DFlash のパッチ) は、動作確認が済むまで含めない。

## 仕組み

- ツール: bash / read_file / write_file / edit_file / list_dir / grep / web_search / web_fetch / finish
- モデルが `finish` を呼ぶまでタスクを続ける。空応答は再試行し、同じ失敗の繰り返しは拒否する
- 書き込み直後に .py / .js / .json / .html の構文チェック
- 会話は追記のみ。`session_id` でサーバー側の KV キャッシュを引き継ぎ、差分だけプリフィルする
- コンテキストが75%を超えたら古い履歴を要約する (新しいセッションになり、一度だけ全再プリフィル)

## 参考: M4 Max での測定

| | 値 |
|---|---|
| サーバー起動 | 3〜6秒 |
| プリフィル | 約170〜215 tok/s (3,000トークン) |
| デコード (DFlash あり、既定) | 約40〜60 tok/s (内容と同時数により変動) |
| デコード (`--no-dflash`) | 約23 tok/s |

## M3 Ultra 512GB での測定 (2024-12-21 検証済)

| 設定 | スループット |
|---|---|
| 単一エージェント (DFlash ON) | **63 tok/s** |
| 単一エージェント (DFlash OFF) | 31 tok/s |
| **8並列 (推奨)** | **173 tok/s** (22 tok/s/セッション) |
| 64並列 (ピーク) | 276-287 tok/s (4 tok/s/セッション) |

### 最適化設定
```sh
# コーディングエージェント向け (8並列、応答性重視)
muse-inference serve --context 32768 --concurrency 64 --no-dflash --helion-attention --device-optimized-linears

# 単一エージェント (DFlash ON で2x高速)
muse-inference serve --context 32768 --helion-attention --device-optimized-linears
```

### DFlash の使い分け

| 用途 | 設定 | 理由 |
|---|---|---|
| 単一エージェント | DFlash ON (既定) | 2x高速 (63 vs 31 tok/s) |
| 2+並列エージェント | `--no-dflash` | バッチ効率が良い |

詳細: `PERFORMANCE_ANALYSIS.md`

## M3 Ultra 512GB 向け最適化 (`m3ultra.py`)

512GB Unified Memory を活かした拡張機能。`agent.py` との互換性を保ちつつ追加:

```sh
# 単一エージェント (agent.py 互換)
./m3ultra.py -C ~/work/project -p "タスク"

# マルチエージェント (4並列)
./m3ultra.py --multi 4 -C ~/work/project

# 思考フォーク (複雑なタスクで分岐探索)
./m3ultra.py --fork -p "複雑なタスク" -C ~/work/project

# セッションプール統計
./m3ultra.py --stats
```

| 機能 | 説明 |
|---|---|
| `SessionPool` | 最大50セッションを管理。アイドル時間の長いものから解放 |
| `AgentPool` | 複数エージェントを並列実行。タスクキューから取り出して処理 |
| `ThoughtFork` | 推論の途中で分岐。複数の方針を並列探索し、最良を採用 |

ベンチマーク: `./bench_m3ultra.py --sustained 4 --duration 30`
