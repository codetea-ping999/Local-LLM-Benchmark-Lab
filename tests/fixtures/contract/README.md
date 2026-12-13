# 契約テスト用 fixture

`docs/benchmark-protocol.md` のテストゲート 2（mock HTTP）と 3（storage）で使う、実装 API に依存しない fixture です。
`generate.py` から生成するので、直接編集せずに `python tests/fixtures/contract/generate.py` で再生成してください。

## ollama/*.json

| キー | 意味 |
|---|---|
| `chunks[].t_ms` | リクエスト送信時刻（monotonic）を 0 としたチャンク受信時刻 |
| `chunks[].data_b64` | トランスポートから読んだ生バイト。JSON 行や UTF-8 文字の途中で切れることがあります |
| `expected.status` | `ok` または `error`。done を受信していないものは成功扱いにしません |
| `expected.error_code` | `incomplete_stream` / `engine_error` / `protocol_error` |
| `expected.metrics` | ms と tokens/s の値。`null` は未取得、`0` は観測されたゼロ |

TTFT と first_visible は、非空のチャンクの**行が完結した時刻**で測ります。TTFT は thinking を含み、first_visible は response だけを数えます。
速度は `count / (duration_ns / 1e9)` で求め、duration が 0 や欠損の場合は `null` にします（inf や 0 にはしません）。

## storage/*.jsonl

`expected.json` に、ファイルごとの検証結果（`valid`、`error`、1 始まりの `line`）を書いています。
対象は、重複 run_id、途中で切れた最終行、未知の schema_version、NaN、負の値、BOM 付き UTF-8 です。
