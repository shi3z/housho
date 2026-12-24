# Agent Runtime 拡張

## 対象にした実装

Housho には2つのエージェントがある。この Mac で動くのは `macos-muse/` (Python + muse-inference) なので、
拡張はそちらに入れた。C++ 版 (`src/agent/agent.cpp`) は CUDA 前提で、この Mac では実行できないので変更していない。

## 棚卸し (拡張前)

| 項目 | macos-muse (Python) | C++ 版 |
|---|---|---|
| ツール | bash, read_file, write_file, edit_file, list_dir, grep, web_search, web_fetch, finish | read/write/edit/delete_file, list_dir, run, run_background, set_notes, mem_*, exp_*, spawn/fork/join ほか |
| Tool calling のパーサー | muse-inference 側 (クライアントは引数の JSON を読むだけ) | 自前 |
| JSON Schema | `_tool()` で手書き | `Tool{name, description, params}` から生成 |
| システムプロンプト | 固定の日本語 + Web UI のユーザー指示 | 共通プレフィックス + 役割 |
| エージェントループ | `Agent.run_task` | `Agent` / `Runtime` |
| サブエージェント | なし | spawn / fork / join、思考フォーク |
| KV の再利用 | session_id と prefix cache | fork、snapshot |
| 記憶 | なし (Claude Code のログ表示は `claude_tasks.py`) | MemoryStore (BM25)、Engramer |
| HTTP サーバー | `webui.py` | `serve.cpp` |
| MCP | なし | なし |
| Artifacts | なし | なし (`artifact_dir` は成果物の保存先で別物) |

## いまの状態

登録 23 ツール。初期リクエストに載るのは 10 個。

| ツール | 状態 | 単体テスト | 実モデルでの確認 |
|---|---|---|---|
| bash, read_file, write_file, edit_file, grep, glob, tool_search, use_tool, finish | 初期 | 済 | 済 |
| list_dir, web_search, web_fetch | 既存を移動。取得はタイトル・日時・部分取得・JS実行に対応。`HOUSHO_SEARCH_URL` で SearXNG | 済 (手元のサーバー) | web は代役の結果のみ |
| view_media | 画像対応モデルが必要 | 済 | 済 |
| process, serve | Tailscale Serve 連携 | 済 (実際の中継) | 済 |
| browser | Playwright + インストール済み Chrome。`HOUSHO_BROWSER_PROFILE` でプロファイル指定 | 済 | 済 |
| memory_search, memory_write | `memory.cpp` の BM25 + trigram。保存した記憶、Web UI の会話、Claude Code のログ | 済 | 済 |
| schedule, notify | Web UI のプロセス内で実行 (起動中のみ)。通知は macOS の通知センター | 済 | 済 |
| agent | 既存の Agent を最大3並列。共通プレフィックスの KV を共有 | 済 (推論サーバーは代役) | 済 |
| mcp | stdio のみ。`~/.housho/mcp.json` | 済 (公式 filesystem サーバー) | 済 |
| skill, task | 最小限 | 済 | 済 |

できないこと: マシン再起動後の自動起動 (LaunchAgent は入れていない)、別端末への通知、MCP の HTTP 接続、
Registry の concurrency 属性を使った並列実行、C++ 版への反映。

追加の依存: `uv pip install --python .venv/bin/python playwright`、記憶検索は `./uce/native/build.sh`。

## 設計

- **呼び方**: リクエストの `tools` は固定。muse-inference は配列に無いツール名の呼び出しを拒否し、配列を途中で
  変えると KV が効かなくなる。そこで `tool_search` がスキーマを結果として返し、`use_tool(name, arguments)` で呼ぶ。
  仕様の「ToolSearch で取得した定義をそのまま呼ぶ」とはこの点が違う。
- **serve**: アプリは 127.0.0.1 で待ち受け、Tailscale Serve がアプリごとの HTTPS ポート (9443 から) で中継する。
  仕様の「HOUSHO の HTTP サーバーにリバースプロキシを足す」はしていない。WebSocket と SSE の中継を自作せずに済み、
  アプリがパスの付け替えなしで動くため。`serve reset` と Funnel は使わず、既存の中継は変えない。
  127.0.0.1 以外で待ち受けるバックエンドは起動後に止める。`delete` は `~/.housho/apps/.trash/` へ移すだけ。
- **process**: 独立したプロセスグループで起動し、`~/.museagent/processes/` に状態とログを残す。
  停止は子プロセスも対象。再起動後も一覧と停止ができる (マシン再起動後の自動再開はしない)。
- **view_media**: 画像は長辺 1568px、動画は指定範囲から最大8フレーム (長辺 768px) を JPEG にして、
  ツール結果の中の画像としてモデルに渡す。推論エンジンは1会話8枚まで (C++ 側の固定値)。見終わった画像は、後ろが約8千トークンになる前にまとめて外す。音声は扱わない。会話には `~/.museagent/media/` の参照を持つ。

## 画像を見られるモデル

`view_media` には画像エンコーダーを持つモデルが必要。公式の `metal-int4-text-vision` で動作を確認した。
文章専用の `.pte` では、画像を外してエージェントに伝える。

uncensored 版を画像対応で書き出すには、`export_dflash` に公式の mmproj GGUF を付ける (約3分)。画像エンコーダーは公式の重みになる。

```sh
python -m executorch.examples.models.muse_glimmer.export.export_dflash --target-mlx <uncensored MLX> \
  --draft-gguf <dflash gguf> --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --vision-pos-emb-ij \
  --backend mlx --use-offgraph-kv-cache --activation-dtype bfloat16 --output-dir <out>
```

```sh
V=$(ls -d ~/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-ExecuTorch/snapshots/*/metal-int4-text-vision)/model.pte
./webui.py --muse-port 8012 --model $V
```

## 計測 (2026-12-24、M3 Ultra、metal-int4-text-vision、effort=low)

| | 全ツール先出し | 遅延読み込み |
|---|---|---|
| 初回の入力トークン | 8635 | 8223 |
| 初回の最初のトークンまで | 25.5s | 24.3s |
| ツール選択の成功 (12課題 × 3) | 36/36 | 33/36 |
| 引数がスキーマに合う呼び出し | 64/64 | 84/84 |
| KV 再利用率 | 0.978 | 0.980 |
| 1課題の時間 (中央値) | 2.15s | 2.57s |

- **ツールが6個程度の今の規模では、遅延読み込みは得をしない。** 減るのは約400トークンで、呼び出しが1回増え、
  成功率がやや下がる。ツールが大きく増えたら測り直す。
- 時間と成功率は実行ごとのばらつきがある (temperature 1.0)。ツールは実行せず代役の結果を返した。
- システムプロンプト (Web UI のユーザー指示) を差し替える前は、初回の入力 89,241 トークン、385s。
  この削減が効果のほぼ全部。
- 画像1枚は約 300〜600 トークン。
- サブエージェントの並列時の総スループットは未計測。
- 上の数値は遅延ツールが6個の時点のもの。15個になった現在は未計測。

### 受け入れテスト (実際のモデルとツール)

| 指示 | 結果 |
|---|---|
| Python のバグを直す | 成功 (テストの実行まで) |
| GPU 使用率のダッシュボードを作り Tailnet で使えるようにする | 1回目は**失敗** (GPU 使用率が取れないと誤って報告)。取り方を教えた2回目で成功。メモリの空き容量の計算誤りは手で直した |
| ブラウザで確認する | この時点では Browser ツールが無く、headless Chrome の撮影と view_media で代用。撮影が早く、数値が出ていない画面を「確認した」と報告することがあった |
| 別の Mac からアクセスする | 未確認 (このマシンから tailnet の URL で確認) |
| 起動中の Web アプリの一覧、指定アプリの停止 | 成功 |
| 過去の履歴の検索、毎朝の通知、サブエージェント3並列 | 実装したが実モデルでは未確認 |

## テストと計測

```sh
.venv/bin/python -m unittest discover -s tests      # 推論サーバー不要。Tailscale があれば中継も確認する
cd bench && ../.venv/bin/python tool_loading.py --port 8012
```

## 実モデルでの確認 (2026-12-24、uncensored vision 版、CLI の Agent、effort=low)

| 依頼 | 結果 |
|---|---|
| ブラウザで開いてボタンを3回押し、合言葉と色を答える | 成功 (26秒) |
| 過去の Claude Code 履歴から文字 N-gram の実装ファイルを探す | 成功 (30秒) |
| サブエージェント3並列で3ファイルの役割を調べる | 成功 (全体61秒、各45〜50秒)。逐次との比較は未計測 |
| 「毎朝9時にGPUの稼働状況を調べて通知して」(仮の HOME) | 登録と、依頼文の1回実行・通知に成功。9時の自動発火そのものは単体テストのみ |

GPU 利用率は、最初の実行では「直接取得できない」と誤った。システムプロンプトに `ioreg` を1行足してから、
予定を登録し直すと取得できた。

遅延読み込み (遅延ツール15個、12課題×3、ツールは代役):

| | eager | lazy |
|---|---|---|
| 成功 | 36/36 | 33/36 |
| 引数がスキーマに合う | 57/57 | 83/83 |
| 初回の入力トークン | 9,659 | 8,301 |
| 初回の TTFT | 24.7秒 | 21.3秒 |
| KV 再利用率 | .979 | .980 |
| 所要時間の中央値 | 1.56秒 | 2.62秒 |

lazy の失敗3件はすべて動画の確認で、`view_media` を読み込まず bash で解析しようとした。

### 追加の確認

- memory_write、mcp (公式 filesystem サーバー)、skill、task は実モデルで成功 (4〜20秒)。
- 3ファイルの役割調べは、サブエージェント3並列が51〜61秒、1エージェントが27秒で、並列のほうが遅かった
  (調べ方は同じではない。相手の prefill 中は生成が止まることが影響していると考えられる)。
- `view_media` を core に移した後の遅延読み込み: lazy 33/36、eager 35/36、初回入力 8,469 / 9,694 トークン。
  動画の課題の失敗は3件→1件、代わりにバックグラウンド実行の課題で2件失敗。

## prefill の速度 (2026-12-24)

- 約390 tok/s。DFlash、Helion、同時数、KV 保存、vision / 文章版を変えても同じ (378〜407)。
- このモデルの52層ぶんの 4bit 行列積だけを MLX で回すと約467 tok/s (22 TFLOPS)、圧縮なしでも約450。
  演算量 (1トークン約47 GFLOP) でほぼ頭打ちで、設定では速くならない。
- 効くのは読み直しを減らすこと。過去のメッセージを変えた場合、1.2万トークン前までは手前を再利用でき、
  2.4万トークン前では全体を読み直した。
