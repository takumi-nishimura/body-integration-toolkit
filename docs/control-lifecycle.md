# 共通制御ライフサイクルと異常記録

この文書は，mockとMuJoCoに実装した共通制御契約を定める．実機アダプタはこの契約へ合わせるが，現在の実装は実機へ接続しない．ここに書く閾値は代表シミュレータの回帰用であり，実機の安全限界ではない．

## 実行状態と能力照会

バックエンドは `connect`，`prepare`，`enable`，`hold`，`stop`，`fault`，`disconnect` と `capabilities()` を提供する．内部の遷移では，切断前を `DISCONNECTED` とし，設計上の状態として `READY`，`ARMED`，`RUNNING`，`HOLD`，`FAULT`，`STOPPED` を使う．

標準の `run_session` とキーボード実行は次の順序を共有する．

1. `connect` で接続と契約を確認する．
2. `prepare` で観測可能な初期状態を確定する．この時点では指令を出さない．
3. 記録を開始してから `enable` で操作を有効化する．
4. 異常時は腕ごとに `hold` し，回復は実測を確認した明示的な再準備だけにする．
5. 正常終了時は `stop` の後に `disconnect` する．例外では `fault` を経て同じく停止・切断する．

記録を伴う標準入口では `recorded_control_session` がこの終了順序とwriterの所有を一本化する．`session_end` を追記した後でも，最後の `stop` と `disconnect` の結果を得るまでは `status.json` を確定しない．停止または切断だけが失敗した場合もreceiptは `complete` にせず，例外種別に応じた `invalid` または `interrupted` の理由へ一次例外を残す．既に書かれたtickと指令結果は `recover_records` で検査できる．

`capabilities()` は対応指令空間，観測量，時刻方式，停止方法，腕別保持の有無，回復手順を返す．mockはTCP姿勢を保持し，MuJoCoは現在関節位置を保持する．どちらも同期シミュレーションとして `synchronous_logical` の状態時刻を返し，`explicit_prepare_from_fresh_measurement` を回復手順として公開する．

`send` は `RUNNING` かつ対象腕が保持されていないときだけ受理される．それ以外では例外ではなく拒否結果を返す．バックエンド利用側が直接 `send` する場合も，接続・準備・有効化を省略しない．

## 指令結果の区別

各腕のtickには `command_result` を記録する．主なフィールドは次の通りである．

| フィールド | 意味 |
| --- | --- |
| `command_id` | 融合器が発行した指令ID．未発行なら空 |
| `target_id`，`attempt_tick` | 指令対象と試行tick |
| `attempted` | バックエンドAPIを呼んだか |
| `outcome` | `accepted`，`rejected`，`unknown`，`not_sent` の別 |
| `accepted_target`，`sent_values`，`command_space` | 受理された目標と実際の送信値 |
| `sent_time_ns`，`decision_ns` | 同期論理時計上の送信確認と決定時刻 |
| `reason`，`exception` | 拒否理由，または成否不明になった例外 |

`accepted` はローカルAPIが受理を確認した意味であり，物理的到達ではない．`rejected` はAPIが送信しなかったと判明した場合，`unknown` は例外等で送信の有無を確定できない場合，`not_sent` は制御状態によりAPIへ送らなかった場合である．既存の `command` フィールドは通常の受理・拒否結果を従来通り保持するが，正常・異常の判定には `command_result` を使う．

`send`，`advance`，`observe` の例外では，処理中のtickを先に記録する．例外前に受理が分かった腕では受理値，指令ID，対象，試行tickが残り，例外が起きた腕は `unknown`，以後に送らなかった腕は `not_sent` として区別できる．このようなtickには `control_fault` を付け，制御を中止する．レコードは1行ごとにflushされるため，`recover_records` で完結した前方部分を検査できる．記録キューは有界で，溢れた場合はセッションを `invalid` にする．中断は `interrupted`，異常は `invalid` であり，どちらも `read_session` と標準学習変換の対象外である．

## BodyStateの時刻契約

`BodyState` は `observed_time_ns`，`available_time_ns`，`clock_id`，`clock_epoch`，`validity`，`reason`，`origin` を表せる．同期シミュレーションだけが，実行共通の論理時計上で観測時刻と利用可能時刻を明示する．非同期バックエンドが時刻や時計を確定できない場合は空のままにし，現在tickの時刻へ捏造しない．

制御側は次を満たす実測だけを新鮮な状態として使う．

- 同じ `clock_id` と `clock_epoch` である．
- `observed_time_ns <= available_time_ns <= decision_ns` である．
- `decision_ns - observed_time_ns` が `max_measurement_age_ns` 以下である．
- `validity` が `valid` である．

古い状態，未来の状態，利用可能時刻が不明な状態，別時計の状態は実測として使わず，腕別に保持する．新しい観測が届いても自動復帰せず，明示的な再準備を待つ．

## 追従誤差監視と既定値

制御側は直近の受理目標と新鮮な実測TCPを，指令前と物理ステップ後に比較する．位置または姿勢のいずれかが閾値を超えた場合，その腕だけを保持する．他方の腕には指令を送らないという混線を起こさない．

既定値は次の通りである．

| 設定 | 既定値 | 根拠 |
| --- | ---: | --- |
| `max_measurement_age_ns` | `2 * period_ns` | 10ms周期の例では20ms．同期例では年齢0であり，遅延注入だけを検出できる |
| `max_position_error_m` | `0.030` | 既存正常ログの最大11.662mmに対して余裕があり，従来の57mm静止再現では確実に保持する |
| `max_orientation_error_rad` | `0.100` | 双腕合成例の最大約1.384°とキーボード正常例の最大約0.117°を通し，回転ジッタ例の約52mradも誤判定しない |
| `admittance_position_error_m` | `0.015` | 外側reach/IK境界またはTCP workspace境界のevidenceがある間だけ，位置目標を実測TCP中心のこの半径へ制限する |
| `admittance_exit_position_error_m` | `0.005` | 実測追従誤差がこの値以下の受理が100ms連続したとき，境界admittanceを解除する |

これらは実機安全値ではない．実験では次のように変更できる．

```yaml
tracking:
  max_measurement_age_ns: 40000000
  max_position_error_m: 0.030
  max_orientation_error_rad: 0.100
  admittance_position_error_m: 0.015
  admittance_exit_position_error_m: 0.005
```

境界admittanceは `previous_target` 制御の位置だけを調整し，姿勢は変えない．collision由来のscalingだけでは有効化せず，collision-only scalingだけが続く受理はexit hysteresisを妨げない．原因不明のscalingでは新たに有効化しないが，既にactiveな間はexit hysteresisを保守的に妨げる．backend certificationも置き換えない．進行監視は，操作者が境界から離れる方向へ入力しているとき，または入力停止後に残った実指令が後退方向へ実測進行を必要とするときに限定する．複数軸のcorner violationでは，少なくとも1つのviolated axisで内向き成分があり，かつどのviolated axisにも外向き成分がない場合だけを後退と見なす．入力中は操作者入力方向，入力停止後は残っている実指令方向をこのconeへ適用する．非violated axisへのlateral成分はこの判定に使わない．外向き入力を，実測TCP中心へのprojectionだけで後退扱いしない．監視対象の実指令へ$10\,\mu\mathrm{m}$/tick以上の実測進行が200msない場合は `tracking_progress_error` で保持する．既に目標へ到達している場合は進行を要求しない．外向きの境界飽和そのものと，完全な腕凍結はこの監視だけでは区別しない．

閾値超過，欠測，古さ，別時計を検出すると，融合器へも同じ理由でHOLDを掛け，バックエンドには腕別の保持を指示する．操作者または試行イベントによる再準備では，まず実測が新鮮であることを確認する．確認できた場合だけ制御器をリセットし，その時点の実測を基準にしたゼロ増分のbaseline指令を発行する．停止中に入力が動いていても，その差分を追いかけて再生しない．

## 記録，再生，学習変換への反映

新しいセッションのmanifestは `schema_version: 3` であり，`clock_epoch`，`tracking`，`backend_capabilities` を含む．`model_assets_sha256` は身体構成で実際に使う腕・グリッパー・固定首・フレームのMJCFと参照メッシュだけを，モデル束ルートからの相対名で記録する．`camera_assets_sha256` は頭部カメラ筐体のMJCFと参照メッシュを筐体ディレクトリからの相対名で記録する．形式v1・v2の旧ログには `command_result` やBodyState内の時刻がなくても，従来の `observed_time_ns` と `available_time_ns` から読み戻す．

canonical replayでは，記録された正準入力が同じfusion実装へ入るため，`lifecycle.controller_hold_before`，受理済みの再準備，追従監視やstale測定による外部HOLDは同じ論理時刻から再計算される．身体の応答は再実行時のものであり，身体境界での差は融合計算の誤りではなく閉ループ観測として扱う．

LeRobot変換では，形式v2の各学習行に，有効な身体計測と実際に送信して受理された指令の両方を要求する．身体状態内の取得・利用可能時刻，時計IDと世代，計測の由来を検査し，指令側では `command_result` の送信先，指令ID，値，送信時刻を照合する．証拠が欠けたtick，重複フィールドが矛盾するtick，`control_fault` のあるtickは学習行から除く．形式v1は記録当時のフィールドで照合する．`invalid` または `interrupted` のセッションは変換前の完結性検査で拒否される．
