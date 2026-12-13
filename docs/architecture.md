# 基本・技術設計 v0.1 (提案)
## 構成
```mermaid
flowchart TD
  CLI[CLI / JSON experiment] --> Runner[Experiment runner]
  Runner --> Adapter[Engine adapter]
  Adapter --> Ollama[Ollama localhost]
  Adapter -. P1 .-> Llama[llama.cpp]
  Adapter -. P1 .-> MLX[MLX]
  Runner --> Collector[Environment collector]
  Runner --> Store[Versioned JSONL]
  Store --> Compare[Validation / comparison]
  Store -. P1 .-> DB[SQLite derived index]
  DB -. P1 .-> UI[Local dashboard]
```
単一PCで独立計測しファイル持ち寄り。中央の実行エージェントやネットワーク公開は初期不要。SQLiteは再構築可能な索引、原本はJSONL。FastAPIはP1候補、read-only localhost UIを先行。
## ディレクトリ計画
```
src/llmbench/{cli,runner,config,metrics,storage,compare}.py
src/llmbench/engines/{base,ollama}.py
src/llmbench/collectors/{system,nvidia,apple}.py
schemas/{experiment-v1,run-v1}.schema.json
workloads/{smoke,throughput,quality}/
configs/
tests/{unit,integration,fixtures}/
docs/
results/ (gitignored)
```
既存ZIPのbenchmark.py/compare.pyは原型。mainへ未投入。移植時に依存方向を runner→adapter/collector/storage、計測定義をmetricsへ分離。
## インターフェース
CLI案: llmbench doctor; models; run --config configs/smoke.json --out results/; compare results/a.jsonl results/b.jsonl; validate PATH; export PATH --format csv.
EngineAdapter: discover(), capabilities(), prepare(spec), stream(spec) -> timestamped chunks, final_stats(), close(); engineが公開しない値はnull。Collector: snapshot(), start(), sample(), stop(); Phase 0は静的snapshot。
Runner state: planned -> preparing -> warmup -> measuring -> persist -> complete; 個々のattemptはok/error/timeout/cancelled/unsupported。warmup失敗は条件を停止し原因記録。
## データ契約
Experiment: schema_version, experiment_id, workload_id/version/hash, engine/name/version, model_ref, model_digest, quantization, context_limit_tokens, max_output_tokens, seed, temperature, top_p/top_k (effective or unknown), thinking_mode, raw/template identity, cache_policy, warmup, repeats, concurrency, timeout_s, machine_alias.
Run: schema_version, run_id, experiment_id, attempt_index, phase, started_at_utc, environment{os,cpu,ram_bytes,accelerator,driver,backend,offload,engine_version}, model{ref,digest,digest_kind,format,quantization}, effective_config, workload_hash, metric_definition_version, status, stop_reason, error_code, metrics{ttft_ms,first_visible_ms,e2e_ms,load_ms,prompt_tokens,cached_prompt_tokens,processed_prompt_tokens,output_tokens,prefill_tps,decode_tps}, telemetry_ref, missing_reasons.
数値は有限・非負、durationはmsへ正規化、byteは整数。nullは未取得、0は観測されたゼロ。原始duration(ns)とカウンタ保持。環境/設定は各runと紐づけ、単なるタグで同一性判断しない。
## Ollama adapter
GET /api/version、/api/tags (digest/details)、/api/show (template/options/capabilities)、/api/ps (residency/size_vram/context_length); POST /api/generate stream=true。最終done必須、NDJSON errorと不完全ストリーム検出。thinkの有無/可視回答開始を別記録。モデル常駐とprompt cacheを別軸管理。digest前後照合、未知は比較対象外。size_vramはモデル常駐サイズでGPUピークとは異なる。
## 比較
同一 engine metric semantics, workload hash, model digest, config, cache policy, phase, stop policy で集計。マシン/ドライバー比較ではその変数のみ変更を意図し、他の相違を表示。異なるエンジン/量子化は実験軸として別表、tokenizer/テンプレート差を表示。GGUF digestとOllama manifest digestは型が異なるため同一視しない。
## セキュリティ
loopback allowlist（IPv4/IPv6）、HTTP redirectなし、環境proxy無効、任意シェル命令禁止、subprocess argv固定・timeout。設定ファイル検証、モデル出力はデータ扱い。秘密/プロンプト本文は既定で非保存。ログは匿名化、resultsはgitignore。外部AI評価は後続の明示許可。
## 技術参照
- https://docs.ollama.com/api/generate
- https://docs.ollama.com/api/tags
- https://docs.ollama.com/api/ps
- https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md
- https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/BENCHMARKS.md
