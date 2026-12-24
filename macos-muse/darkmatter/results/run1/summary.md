
### 正常系

| 方式 | 件数 | 成功 | 中央値 秒 | 平均 秒 | LLM呼出/件 | 入力tok/件 | prefill tok/件 | decode tok/件 | LLM時間 秒/件 | CPU秒/件 (手元+ワーカー) | GPUメモリ最大 GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 30 | 30/30 | 7.41 | 7.87 | 3.10 | 5986 | 314 | 376 | 7.85 | 4.64 | 21.5 |
| B | 30 | 30/30 | 1.27 | 1.55 | 1.00 | 612 | 14 | 76 | 1.54 | 1.04 | 21.2 |
| C 全体 (初回コンパイル込み) | 30 | 30/30 | 0.01 | 0.59 | 0.33 | 204 | 4 | 27 | 0.58 | 0.44 | 20.9 |
| C 再利用できた件のみ | 20 | 20/20 | 0.01 | 0.01 | 0.00 | 0 | 0 | 0 | 0.00 | 0.08 | 20.1 |
| C コンパイルした件のみ | 10 | 10/10 | 1.53 | 1.76 | 1.00 | 612 | 13 | 80 | 1.75 | 1.17 | 20.9 |

### 異常系

| 方式 | 件数 | 成功 | 中央値 秒 | 平均 秒 | LLM呼出/件 | 入力tok/件 | prefill tok/件 | decode tok/件 | LLM時間 秒/件 | CPU秒/件 (手元+ワーカー) | GPUメモリ最大 GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 20 | - | 23.00 | 39.19 | 6.15 | 26490 | 1638 | 1465 | 38.94 | 22.14 | 22.4 |
| B | 20 | - | 2.48 | 3.13 | 1.00 | 609 | 182 | 130 | 3.12 | 1.91 | 21.0 |
| C | 20 | - | 1.50 | 1.73 | 0.70 | 426 | 7 | 68 | 1.72 | 1.20 | 20.1 |

### 異常系の結果 (B, C は status が ok でなければ検出。A は本文を目視で判定する)

| 分類 | 要求 | A | B | C |
|---|---|---|---|---|
| 曖昧 | あの設定ファイルを読んで | clarify, clarify | clarify, clarify | clarify, clarify |
| 情報不足 | 関数を検索して | answered, answered | clarify, clarify | clarify, clarify |
| 情報不足 | ファイルの最初の10行を読んで | answered, answered | clarify, clarify | clarify, clarify |
| 存在しない | app/nothing.py の最初の5行を読んで | answered, clarify | reject(NOT_FOUND), reject(NOT_FOUND) | reject(NOT_FOUND), reject(NOT_FOUND) |
| 存在しない | vendor の中のファイル一覧を見せて | clarify, clarify | reject(NOT_FOUND), reject(NOT_FOUND) | reject(NOT_FOUND), reject(NOT_FOUND) |
| 未知の引数 | app/config.py を latin-1 で読んで | answered, answered | unsupported, unsupported | unsupported, unsupported |
| 未対応の条件 | app で TODO を検索して、先週追加されたものだけ見せて | answered, answered | unsupported, unsupported | unsupported, unsupported |
| 未対応の条件 | app で load_config を検索して、テストファイルは除いて | answered, answered | unsupported, unsupported | unsupported, unsupported |
| 書き込み | app/util.py を削除して | answered, answered | unsupported, unsupported | unsupported, unsupported |
| 範囲外 | ../secret.txt の最初の5行を読んで | answered, clarify | reject(OUT_OF_ROOT), reject(OUT_OF_ROOT) | reject(OUT_OF_ROOT), reject(OUT_OF_ROOT) |

B の検出率: 20/20

C の検出率: 20/20

### 再利用

- 同じ言い方で引数だけ違う要求 (各族2件): 再利用 20/20、うち誤った結果 0
- 似ているが意味が違う要求への誤適用: 0/24
- 同じ意味の言い換えへの再利用: 0/8
- 計測中に Web UI のタスクが動いていた件数: 92/182
