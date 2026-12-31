# `housho-main` 本番運用・監視・保守 引き継ぎ資料（鈴木 駿介 → 速水 はかる）

- **作成日**: 2026-12-31 UTC（`2026-12-31T20:21Z` の切替後 24h 比較レポート締めをもって本番保守・`main` マージ判断を正式引き継ぎ）
- **対象リポジトリ**: `/mnt/raid6/housho-main` (`origin/main`)
- **関連運用文書**: `docs/muse-tc-ops.md`（ロールバック基準・ベンチ・時系列ログの正本）

---

## 1. 本番プロセス構成（`tsuginosuke`）

| ポート | 役割 / 運用オーナー | GPU | PID ファイル | KV 上限 (`HOUSHO_MUSE_KV_GLOBAL_PAGES`) | Prefill Policy | 主な起動パラメータ |
|---|---|---:|---|---:|---:|---|
| **`:8400`** | `housho-code`（社内コーディング） | GPU 7（Haru と同居） | `/mnt/ssd/zelpm/data/housho-8400.pid` | **`24,000`** (`1.536M` pos / 案A) | **`3`** (Adaptive SJF) | `--seqs 24 --snapshots 4 --ctx-per-seq 1048576 --prefill-chunk 1024 --prefill-policy 3` |
| **`:8402`** | `zelpm-site`（公開サイト・**運用オーナー: 吉田 灯里**） | GPU 6 | `/mnt/ssd/zelpm/data/housho-8402.pid` | **`17,000`** (`1.088M` pos) | **`3`** (Adaptive SJF) | 同上 + `HOUSHO_LIVE_HIDE_TEXT=1` |

- **起動スクリプト**: `/mnt/ssd/zelpm/scripts/run_llm.sh`（`:8400` は既定 `24000p`、`:8402` は既定 `17000p`、両ポート既定 `--prefill-policy 3`）
- **バイナリ保全**:
  - 現行本番: `/mnt/raid6/housho-main/build-native/housho-serve`（`0e89ea7` ビルド）
  - 旧 `tc` バックアップ: `build-native/housho-serve.pre-policy3.bak`
  - 旧 `fast` バックアップ: `build-native/housho-serve.pre-tc.bak`

## 2. 主要変更ファイル一覧（`main`）

| ファイル | 内容 |
|---|---|
| `src/native/cuda/muse_attn.cu` | P0 ページド FP16 FA2 Prefill + P1 ページド FP16 GQA-16:1 Decode（既定 `tc`、`HOUSHO_MUSE_ATTN=fast` で即時切戻し可） |
| `include/housho/scheduler.h`, `src/scheduler/scheduler.cpp`, `src/server/serve.cpp` | `--prefill-policy 2`（固定重み付き SJF, 既定 `0.50`）および `--prefill-policy 3`（適応版 SJF、厳密 64-tok タイル `{512, 640, 768}` 固定・`wsjf_split_steps / wsjf_nfresh_transitions / wsjf_fb_transitions / wsjf_fb_hist` 計装） |
| `src/server/serve_chat.inc` | ライブ `chat.tool_calls_{parsed,malformed,truncated}` アトミックカウンタ追加 |
| `scripts/monitor_muse_tc.py` | 5分監視・ヒステリシス（85% 連続2回発報 / 80% 解除、`pages_total` 動的取得）・Write-Ahead アトミッククールダウン・鮮度チェック・`--self-test`（7テスト）・`--compare-rollout <ISO_UTC>` |

## 3. 監視基盤（独立 2 スケジューラ閉ループ）

- **メイン監視（5分毎）**: `systemd --user` タイマー `housho-tc-monitor.timer`（`Linger=yes`）
  - ログ: `/mnt/ssd/zelpm/data/logs/muse-tc-monitor.jsonl`（JSONL 原本）、`/mnt/ssd/zelpm/data/logs/muse-tc-monitor-systemd.log`
  - 状態ファイル: `muse-tc-monitor-state.json`（POSIX 原子書込）、`muse-tc-notify-state.json`（Write-Ahead クールダウン）
- **独立鮮度ウォッチドッグ（10分毎）**: `shi3z` ユーザー `crontab`（`--check-freshness --max-age-sec 900 --notify`）
  - ログ: `/mnt/ssd/zelpm/data/logs/muse-tc-freshness-cron.log`
  - 既知の限界: 両者とも `tsuginosuke` 同一ホスト・同一 `cf-mail` 経路のため、ホスト全体停止時は無音（外部死活監視未導入）。
- **主要コマンド**:
  ```bash
  # 監視ロジック7項目自己検証（ヒステリシス・24k動的スケール・再起動リセット・クラッシュ耐性・鮮度）
  python3 /mnt/raid6/housho-main/scripts/monitor_muse_tc.py --self-test

  # 切替前後（2026-12-30T20:21:00Z 基準）の UTC 3時間帯別・全体比較
  python3 /mnt/raid6/housho-main/scripts/monitor_muse_tc.py --compare-rollout 2026-12-30T20:21:00Z

  # タイマー稼働確認
  systemctl --user list-timers housho-tc-monitor.timer
  ```

## 4. 社長承認フロー（本番変更・停止・再起動・KV増設時は必須）

本番のバイナリ更新・再起動・停止・設定変更を行う前に、**必ず以下の承認フロー（`content_hash` 束縛＋実行直前 `/consume`）** を通すこと（メール文面だけでは承認にならない）：

```bash
set -a; . ~/.cf-mail/<自分のenv>.env; set +a

# 1. 承認申請（日本語で 何を / なぜ / 影響 / 戻し方 を記載し、id と content_hash を控える）
curl -s -X POST "$CFMAIL_URL/api/approvals" \
  -H "authorization: Bearer $CFMAIL_KEY" -H "content-type: application/json" \
  -d '{"title":"件名(120字以内)","detail":"何を/なぜ/影響/戻し方","urgency":"normal"}'

# 2. ステータス確認（status == "approved" を確認）
curl -s "$CFMAIL_URL/api/approvals/<id>" -H "authorization: Bearer $CFMAIL_KEY"

# 3. 実行直前に必ず /consume を呼び、HTTP 200 を確認した場合のみ実行（409は実行禁止）
curl -s -w "\nHTTP %{http_code}\n" -X POST "$CFMAIL_URL/api/approvals/<id>/consume" \
  -H "authorization: Bearer $CFMAIL_KEY" -H "content-type: application/json" \
  -d '{"content_hash":"<控えたcontent_hash>"}'
```
*(※`:8402` 変更時は運用オーナーの吉田 灯里さんへの事前調整も必須。)*

## 5. PID ファイル経由のグレースフル停止・即時ロールバック手順（実地リハーサル済：停止〜復帰 約 8 秒）

> **厳禁**: `pgrep -f "housho-serve.*8400"` のようなワンライナーは親シェル自身に命中して自爆する事故がリハーサルで発覚済み。必ず PID ファイル（`/mnt/ssd/zelpm/data/housho-<PORT>.pid`）を使用すること。

```bash
# 例: :8400 を busy=0 確認後にグレースフル再起動（環境変数で即時切戻し可）
#   スケジューラ戻し: LLM_PREFILL_POLICY=0
#   KV上限戻し:       LLM_KV_GLOBAL_PAGES=17000
#   Attention戻し:    HOUSHO_MUSE_ATTN=fast
curl -s http://127.0.0.1:8400/v1/live | python3 -c \
  'import sys,json; cs=json.load(sys.stdin).get("contexts",[]); print("busy=", sum(1 for c in cs if c.get("busy")))'

PID=$(cat /mnt/ssd/zelpm/data/housho-8400.pid)
kill -TERM "$PID"
for i in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done

setsid env LLM_PORT=8400 LLM_GPU=7 LLM_HIDE_TEXT=0 \
  /mnt/ssd/zelpm/scripts/run_llm.sh </dev/null >/dev/null 2>&1 &
for i in $(seq 1 40); do curl -s -m 2 http://127.0.0.1:8400/v1/models >/dev/null && break; sleep 1; done
NEW_PID=$(cat /mnt/ssd/zelpm/data/housho-8400.pid)
tr '\0' ' ' < "/proc/$NEW_PID/cmdline"; echo
```

## 6. 引き継ぎ時の注視事項（2026-12-31T07:20Z 時点）

1. **`:8400` 長期セッション膨張（単一セッション `533K` tok / KV `23,630/24,000p = 98.5%`）**: 切替後 11h で `3,467` リクエストを `mem_waits = 0 / evictions = 0 / malformed = 0/1,036 (0.00%)` で捌いているが、`mem_defers = 154` が発生中。24h 比較締め（`20:21Z`）時点で高占有張り付きや `mem_waits > 0` が見られる場合、案B（`28,000p`, `+3.18 GiB` 追加, 実効余裕 `7.73 GiB` 残）またはセッション自動圧縮/上限調整を承認フロー経由で検討する材料となる。
2. **`:8402` の再起動直後バースト外れ値**: `2026-12-30T20:46Z` のサイト再起動直後に `qwait_max=17.97s` のバースト 2 件（`[15.77, 32.94s)`）が含まれ、全 90 件では `p95=8.92s / p99=21.89s`、当該 2 件除外（`n=88`）では `p95=5.72s / p99=13.36s`、`malformed = 0/41 (0.00%)`（`wsjf_split=0`）。
