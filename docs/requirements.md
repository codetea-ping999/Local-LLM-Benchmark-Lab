# 要件定義 v0.1 (提案)
## 目的
ローカルLLMの速度・品質・資源・安定性を再現可能に測定し、モデル/量子化/エンジン/ドライバーの選定を支援する。初期対象は Windows NVIDIA RTX 4070 Ti SUPER 16GB、RTX 3090 24GB、macOS M1 Max 64GB。LinuxはCIと将来実機対象。社内情報は使用しない。
## 優先度と受入条件
| ID | 優先度 | 機能 | 受入条件 |
|---|---|---|---|
| FR-01 | P0 | 環境収集 | OS/CPU/メモリ/アクセラレータ/ドライバー/エンジン版を記録、取得不能はnullと理由 |
| FR-02 | P0 | モデル検出 | Ollama tagsから名称、digest、量子化、サイズ取得; 自動pullなし |
| FR-03 | P0 | ストリーム測定 | TTFT、可視回答TTFT、E2E、prefill/decode、実トークン数; 欠損を0にしない |
| FR-04 | P0 | 実験設定 | JSON設定、seed/温度/ctx/出力上限/キャッシュ条件、プロンプトハッシュと版を固定 |
| FR-05 | P0 | 反復 | ウォームアップを除外、成功/失敗/中断別に保存、中央値・P95・サンプル数 |
| FR-06 | P0 | 保存 | versioned JSONLを原本に、CSV/JSON集計出力; 不完全行を検出 |
| FR-07 | P0 | 比較 | digest/設定/workload/cache/計測定義の不一致を警告し別集計 |
| FR-08 | P1 | テレメトリ | NVIDIA/Apple別collector、ピークVRAM/RAM/温度/電力、電力計測境界と欠損明示 |
| FR-09 | P1 | エンジン追加 | llama.cpp/MLX、能力差を明示、API計測とnative microbenchを区別 |
| FR-10 | P1 | UI | ローカル検索/比較/履歴/フィルタ、CSV export |
| FR-11 | P2 | 品質 | 日本語、コード、数学、RAG、CAD、JSON出力。固定データ版、採点器版、根拠 |
| FR-12 | P2 | 負荷 | concurrency 1/2/4/8、goodput、TTFT分布、失敗率 |
| FR-13 | P2 | クラウド | 明示opt-in、API料金と速度、秘密は環境変数、UI製品との同一視禁止 |
| FR-14 | P2 | 回帰 | 対応条件のbaseline比較、閾値・再試験・履歴 |
| FR-15 | P3 | 連携 | Creative_AI_Studio/NVDriver等へ読み取り用JSON/CLI |
| FR-16 | P3 | 共有 | 匿名化した任意公開、provenance、検証済み/自己申告区別 |
## 非機能
- NFR-01 再現性: immutable run ID、schema version、UTC、monotonic clock、環境・設定・artifact digest。条件不明は比較不可。
- NFR-02 安全性: デフォルトloopbackのみ、無断外部送信/ダウンロード/モデル削除/ドライバー変更なし。遠隔操作/公開サーバーは範囲外。タイムアウトと出力上限、リダイレクト禁止、エラーの機微情報除去。
- NFR-03 信頼性: failure/timeout/cancel/unsupportedを区別、原本保持、排他書込またはrun別ファイル。成功のみ速度集計、全試行を成功率の分母。
- NFR-04 プライバシー: prompt/response本文、ユーザー名、ホスト名、絶対パス、鍵は既定で保存・公開しない。公開は匿名化レビュー後。
- NFR-05 保守性: Python 3.11–3.13を初期候補、Phase 0は標準ライブラリ優先。Windows/macOS/Linux CIでmock API試験、実機は別ゲート。
- NFR-06 実用性: インストール済みOllamaを前提にCLI一つで計測、設定/出力例、失敗時の対処をREADMEへ。オフライン運用可能。
## 非対象 (Phase 0)
Web UI、分散実行、クラウド課金、モデルの自動取得/変更、任意コード実行型採点、電力の精密計測、ドライバー自動更新。ライセンス未決定、依存追加前に確認。
## リリース条件
必須FR-01〜07の検証、mock CI全OS成功、3台で同digestの小型モデル実測（未実施は明示し正式な横断性能結論を保留）、schema/比較ルール/READMEレビュー。