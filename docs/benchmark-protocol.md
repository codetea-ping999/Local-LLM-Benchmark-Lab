# ベンチマーク実験・検証計画 v0.1
## 指標
- TTFT(ms): monotonic送信開始から最初の非空thinkingまたはresponse chunk受信まで。トークン生成時刻の直接観測ではなくクライアント観測値。
- First visible(ms): 最初の非空responseまで。thinkingと区別。
- E2E(ms): 送信開始からdone受信まで。欠損/異常終了は成功扱いしない。
- Ollama prefill(t/s): 実際に評価した入力トークン数 / (prompt_eval_duration_ns / 1e9)。cached countが報告される版ではtotalとの関係をfixtureと実機で検証し、意味不明ならrate=null。全入力速度と非cache速度を混同しない。
- Decode(t/s): eval_count/(eval_duration_ns/1e9)。ゼロ・欠損durationはnull。
- Load(ms): load_duration_ns/1e6。サーバー値とクライアント値は分離。
- P1: peak GPU memory/host RAM/temperature、平均電力・積分J・tokens/J。計測境界(device/system)、間隔、欠損率を併記。Apple unified memoryと専用VRAMは別指標。実測なしで推定値を実測扱いしない。
- P2: request/s、tokens/s aggregate、正答率、成功率、quality/cost。
## 実験プロファイル
Smoke: インストール済み同一7–8B Q4モデル、ctx=4096、出力上限128、temperature=0、seed=42、concurrency=1、warmup=1、repeats=5。warmupとrepeatは別記録。モデル例は固定前にdigest確認。
Standard: 7–8B/14B/32B Q4、短文/中長文/長文、出力128/256、repeats>=10; 正確なP95報告を重視する場合>=30を目標。70Bは実機容量確認後。512/2048/8192/32768入力トークンは専用ワークロードで実トークン数を確認し、設定contextを入力長と取り違えない。
Cache: initial(常駐不明), model-cold(keep_alive=0後にpsで非常駐確認、OS cache coldは保証しない), warm-resident(cache状態明示), prefix reuse。未知状態をcoldと呼ばない。無cache比較は版ごとの実証が必要、検証できない場合はunknown。
環境: AC接続/電源モード、背景負荷、温度、GPU offload、driver/runtime version、context/KV、batch、seed、テンプレート、model digest。温度安定後に開始。モデル・条件順を固定またはseed付きランダム化、方式を記録。
## 統計・回帰
各条件n/成功n/失敗n、median/min/max、P95 nearest-rank、可能ならMAD。欠損除外数を表示。n<20のP95は参考値表示。異常値を黙って除外しない。EOS早期停止は記録し、固定長比較と自由生成を分ける。Phase 2回帰閾値の初期提案: median速度10%以上低下またはTTFT20%以上増加で再試験、成功率低下は別警告。閾値はbaselineのばらつきに応じ調整し、自動合否を断定しない。
## 品質 (P2)
公開・自作の版固定データ（日本語、コード、数学、RAG、CAD、JSON）。exact match/構文・寸法チェック優先。実行型評価は隔離サンドボックス、ネット禁止、制限付き。LLM judgeは補助、評価者バージョンと偏りを記録。速度試験と品質試験は分離。
## テストゲート
1. unit: duration変換、zero/null、cache count、P95、grouping、schema validation。
2. mock HTTP: split NDJSON/Unicode、thinking、empty response、missing done、server error、timeout、redirect、digest変更、missing model、cancel。
3. storage: duplicate ID、部分書込、同時実行、UTF-8、匿名化、schema migration/unknown version拒否。
4. CI Windows/macOS/Linux Python 3.11–3.13; mockのみ、実GPU結果とは別記録。
5. 実機: 各PCでdoctor→model digest照合→smoke→export→compare。失敗も保存。設定不一致で同一グループにならないこと、cold/warm区別、実際のoffloadと計測の妥当性を確認。
6. リリース: P0機能、実機ログ（匿名化）、既知制約、再現手順、ライセンス、レビューの確認。draftのまま未検証を明記。
## 前回ZIPの課題
原型はmockテスト3件だが、digest未取得、cache未分離、thinking/visible TTFT混同、prompt本文保存、比較キーにengine/env版なし、timeoutはsocket読み取り単位で総deadlineではない、P95少数サンプル注意なし、raw数値/欠損理由不足。初回実装PRで優先修正する。
