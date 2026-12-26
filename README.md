# Local-LLM-Benchmark-Lab

![Conceptual workflow: inspect local Ollama, measure repeated trials, record JSONL, compare matching groups. No measured values shown.](docs/assets/benchmark-hero.svg)

**Reproducible local LLM performance measurements, with evidence rather than a leaderboard.**

Phase 0 · Ollama-first Python CLI · No runtime dependencies · MIT

[日本語ガイド](#日本語ガイド) · [Example configuration](configs/smoke.json) · [License](LICENSE)

## What it does

- Inspect the local runtime and installed model digests without automatically pulling models.
- Run warm-up and repeated trials, retaining per-trial metrics in JSONL.
- Compare runs only when their engine, model, workload, effective settings, cache policy and machine alias match.
- Report median, P95 and success rate; distinguish missing observations from measured zero.
- Keep prompts and responses out of stored results; local loopback HTTP only.

## Quick start

Requirements: Python 3.11–3.13 and an already running local Ollama service. Use an installed model matching the example configuration, or edit the configuration for your model before starting.

```bash
git clone https://github.com/codetea-ping999/Local-LLM-Benchmark-Lab.git
cd Local-LLM-Benchmark-Lab
python -m venv .venv
# Activate the environment for your shell, then:
python -m pip install .
llmbench doctor
llmbench models
llmbench run --config configs/smoke.json --out results
llmbench validate results/
llmbench summarize results/ --format text
```

For example, the supplied smoke configuration uses `qwen3:8b`. If it is not installed, obtain it separately using Ollama only when you are ready; this CLI will never download it automatically. The benchmark invokes local inference and can consume compute resources.

**Scope:** this is a CLI for repeatable performance and stability measurements, not a model quality evaluator or graphical dashboard. llama.cpp / MLX adapters, GPU/power telemetry and concurrent load testing are future work. The diagram illustrates the workflow; it is not measured benchmark output. Mock API tests cover Windows, macOS and Linux; actual hardware measurements must be recorded separately.

---

## 日本語ガイド

ローカルLLMの速度・資源・安定性を再現可能に計測するためのツールです。Phase 0 は Ollama を対象に、
標準ライブラリだけで動く CLI `llmbench` を提供します（設計案: [Draft PR #1](https://github.com/codetea-ping999/Local-LLM-Benchmark-Lab/pull/1)）。

## できること (Phase 0)

| コマンド | 内容 |
|---|---|
| `llmbench doctor` | OS/CPU/RAM/GPU（nvidia-smi・Apple Silicon）と Ollama の版・接続を表示。取れない値は `null` と理由 |
| `llmbench models` | インストール済みモデルの名前・digest・量子化・サイズ。**自動 pull はしない** |
| `llmbench run --config configs/smoke.json` | ウォームアップ＋反復計測し、`results/<experiment>_<run_id>.jsonl` に1試行1行で保存 |
| `llmbench summarize results/` | 比較キーが一致する試行だけを集計（中央値・P95・min/max・MAD・成功率）。条件が違うグループは警告 |
| `llmbench validate results/` | run-v1 スキーマ、重複、途中書き行、負値などを検査 |

`summarize` は `--format text|csv|json` に対応します。

## インストールと実行

```bash
python -m pip install .          # Python 3.11–3.13, 依存なし
ollama pull qwen3:8b             # モデル取得は自分で行う
llmbench doctor
llmbench run --config configs/smoke.json --out results
llmbench summarize results
```

## 計測指標 (metric_definition_version = `ollama-stream-v1`)

- `ttft_ms`: 送信開始から最初の非空 thinking または response チャンク受信まで（クライアント観測）
- `first_visible_ms`: 最初の非空 response まで（thinking と区別）
- `e2e_ms`: 送信開始から `done` 受信まで
- `prefill_tps` = `prompt_eval_count / prompt_eval_duration`、`decode_tps` = `eval_count / eval_duration`
- `load_ms`, `server_total_ms`, `prompt_tokens`, `output_tokens` と、元の ns カウンタ (`raw`)

`null` は「取得できなかった」、`0` は「観測されたゼロ」です。`null` には `missing_reasons` に理由が入ります。
速度統計は成功試行のみ、成功率の分母は全試行です。n<20 の P95 は参考値（`*`）として表示します。

## 比較キー

次がすべて一致する試行だけを同じグループとして集計します: エンジンと版、指標定義の版、モデル digest、
ワークロードのハッシュ、実効設定（options/think/raw/keep_alive/cache_policy/timeout）のハッシュ、
cache_policy、machine_alias。実行前後でモデル digest が変わった run は警告されます。

## 安全性とプライバシー

- 接続先はループバック（127.0.0.1 / ::1 / localhost）の http のみ。プロキシ環境変数は使わず、リダイレクトは拒否
- 1リクエストごとに全体の締め切り (`timeout_s`) を適用
- プロンプト本文・応答本文・ホスト名・ユーザー名は保存しない（プロンプトはハッシュのみ）。`machine_alias` には任意の別名を使う
- エンジンのエラー本文は結果に残さず、短いエラーコードのみ記録
- `results/` は `.gitignore` 済み

## 実験設定 (experiment-v1)

`configs/smoke.json` を参照。主な項目: `model`, `workload` (`prompt` または `prompt_file`), `options`
(`temperature`, `seed`, `num_ctx`, `num_predict`, `top_p`, `top_k`), `think`, `cache_policy`
(`unknown` / `warm-resident`), `warmup`, `repeats`, `timeout_s`, `machine_alias`。未知のキーはエラーです。

## テスト

```bash
python -m unittest discover -s tests -t .
```

テストは組み込みのモック Ollama サーバーで動き、実機GPUは使いません。CI は Windows / macOS / Linux ×
Python 3.11–3.13 で実行します。実機での計測結果は別途記録してください。

## 未実装 (P1 以降)

llama.cpp / MLX アダプタ、GPU/電力テレメトリ、model-cold キャッシュ条件、品質評価、並列負荷、UI。

## ライセンス

MIT
