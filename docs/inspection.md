# 記録の検査

`body-integration inspect SESSION` は，記録済みセッションの完結性と構造を検査し，機械可読なJSONオブジェクトを標準出力へ書く．身体装置，MuJoCo backend，ロボットには接続せず，windowを開かず，画像の画素もデコードしない．CI，SSH先，displayのない環境で使える．記録入力を通常のデータフローへ供給するcanonical replayとは別機能である．

```sh
uv run --frozen body-integration inspect runs/first
uv run --frozen body-integration inspect runs/first > inspection.json || echo "未検証"
```

## 終了コード

| コード | 意味 |
| --- | --- |
| 0 | `read_session` が `status.json` の受領情報，manifest，`records.jsonl`，画像・同梱artifactのハッシュを検証し，構造上の誤り（`severity: error`）もない |
| 1 | 検証できないか構造上の誤りがある．`interrupted`，`invalid`，`recording` のまま残ったセッション，`status.json` の欠落・破損，途中で切れた `records.jsonl`，ハッシュ不一致を含む．JSONは出力し，標準エラーに理由を1行で示す |
| 2 | セッションのディレクトリが存在しないなど，検査を始められない |

終了コード0は，記録byteが封印どおりで，検査できる試行構造に矛盾がないことを示す．全試行が `completed` で終わったことは意味しない．`stopped` や `not_started` の試行は各試行の項目で確認する．

## 出力

最上位の主な項目は次のとおりである．

- `inspection_format`：出力形式．現在は `body-integration-inspection/1`
- `complete`：終了コード0と同じ判定
- `verified`，`verification_error`：`read_session` の検証結果と失敗理由
- `recording_status`：検査した記録の状態．検証済みなら `complete`，受領情報が示す未確定状態は `interrupted`，`invalid`，`recording` とする．`complete` の受領情報と実際のbyteが食い違う場合，受領情報の欠落・破損などで確定状態を証明できない場合は `partial` とする
- `status`：`status.json` に記録された生の `status`，`reason`，`submitted`，`written`．したがって `status.status` が `complete` でも `recording_status` が `partial` の場合は，完全な受領情報を主張するファイルと実際の記録が矛盾している
- `status_error`，`manifest_error`：各ファイルを読めなかった理由．`status.json` が単に存在しない場合は `status` が `null` で `status_error` は `null` とし，`recording_status: partial` で区別する
- `session_id`，`schema_version`，`backend`，`clock_id`，`period_ns`：manifestの値．manifestを読めなければ `null` になる
- `replay_of`：終端 `workflow_shutdown.replay_evidence` で実行証拠が確定した再生元セッションID．確定していない場合はmanifestの旧来の値を使い，どちらもなければ `null` になる
- `replay_evidence`：宣言された再生元と，trial制御・消費入力のsource session ID照合結果の要約．manifestの `replay_provenance` は開始時宣言なので，この証拠とは区別する
- `episode_ids`：出力する試行ID．計画順に並び，計画外の記録が後に続く
- `planned_episode_ids`：manifestの `selected_episodes` から得た計画列．旧形式で利用できるのは `experiment.episodes` のID列．どちらもなければ `null`
- `records`：集計に使ったレコード．`source` は検証済みの `verified`，検証に失敗したときの `recovered_prefix`，読めない場合の `unavailable` である．`unrecovered_bytes` は回収できなかった末尾のbyte数
- `session_end`，`workflow_shutdown`：最後の終了レコードの状態と終了理由
- `totals`：計画・記録された試行数，tickレコード数，注釈数，`control_fault` 数，カメラIDごとの画像参照数，レコード種別ごとの件数
- `episodes`：試行ごとの集計
- `issues`：`severity`（`error` または `warning`），`code`，`message` と，該当する `episode_id` や `record_index`

各試行の主な項目は次のとおりである．

- `planned`，`recorded`，`closed`：計画列にあるか，`episode_start` と `episode_end` が記録されたか
- `tick_records`，`first_tick`，`last_tick`，`tick_discontinuities`：記録されたtickレコードの数と範囲，0から連続しないtickの数
- `episode_end`：`trial_status`，`end_reason`，`ticks`，`control_outcome`，`hold_ticks`，`rejected_commands`，`unknown_commands` のうち記録された値
- `session_summary`：`session_end.episodes` の該当要素．開始されなかった試行の `not_started` もここで確認できる
- `recorded_outcome`：tickレコードから数え直した `ticks`，送信を試みた `commands`，`accepted`／`rejected`／`unknown`／`not_sent` の件数
- `commands`，`decisions`：腕ごとの `command_result.outcome`（形式v1では `command.outcome`）とDecisionの `status` の件数
- `control_faults`：`control_fault` を持つtickと，その操作，対象，例外の型とメッセージ
- `inputs`：腕・操作者ごとに，姿勢のある入力サンプル数，重みに含まれる操作者のサンプルが欠けたか姿勢が `null` のtick数，その範囲
- `input_notices`，`input_sequence_gap`：参加者端末の入力に記録された `input_discontinuity`，`input_dropped` などの件数と，sequenceの欠番の合計
- `events`：tickの `events` に記録された `tracking_lost` などの件数
- `ticks_with_images`，`capture_tick_ranges`：画像参照を持つtick数とその範囲
- `cameras`：カメラIDごとの参照数，因果的に有効な参照数，参照を持つtick数と範囲，その試行内で他のカメラに撮影があってこのカメラにないtick数と範囲，最初と最後のtick，時刻の種類，無効な参照の理由，存在しない画像ファイル数
- `head_image_mismatches`：形式v2で `head_image` が `camera_frames.head_center` と一致しないtick数
- `annotations`：注釈の件数と名前ごとの件数

`cameras` の網羅範囲は，同じ試行内で実際に画像参照を持つtickの集合に対する欠落である．手動撮影でできた疎な撮影位置を定期撮影と混同しないため，manifestの撮影間隔だけから欠落と断定はしない．

## 構造の検査

検証済みのセッションでも，次の矛盾は `error` として終了コード1にする．

- `episode_end.ticks` または `session_end.episodes[].ticks` がtickレコード数と異なる
- `episode_end` と `session_end` の `trial_status` または `end_reason` が異なる
- `not_started` の試行にtickレコードがある，または未記録の試行が `not_started` 以外で終了している
- `episode_end` の `hold_ticks`，`rejected_commands`，`unknown_commands`，`control_outcome` がtickレコードから数え直した値と異なる
- `session_end` の `commands`，`rejected_commands` がtickレコードから数え直した値と異なる
- `selected_episodes` にない試行が記録または `session_end` に現れる，または `session_end` が記録済み試行を欠く
- 試行の外にあるtick・注釈・`episode_end`，または `session_end` の後に続く試行のレコード
- 検証済みなのに `episode_end` を欠く，重複・入れ子になった試行，型のないレコード
- 形式v2で `head_image` と `camera_frames.head_center` が矛盾する

tick番号が試行内で0から連続しない場合，形式v2以降で `session_end` がない場合，注釈名が空または文字列でない場合は `warning` として報告し，終了コードは変えない．

検証に失敗したログは，`recover_records` と同じく改行で終わり解析できる先頭部分だけから集計する．この集計は記録の完結性を保証しない．開始したが `episode_end` のない試行は `closed: false` となる．画像ファイルの存在もこの場合に確認する．

## 画像参照の因果性

画像参照は各tickレコードに埋め込まれた `camera_frames` だけを数え，後のtickや別の試行から補完しない．形式v2では，`capture_id`／`frame_id` がその試行・tick・カメラと一致し，セッション時計を使い，source時刻がtick時刻を超えず，available時刻がDecision時刻を超えない参照だけを因果的に有効とする．無効な参照は `rejected` に次の理由で数える．

- `foreign_clock`：カメラ装置の時計など，セッション時計ではない
- `unknown_clock`，`unknown_time`，`missing_frame_identity`：形式v2で時計，時刻，取得IDのいずれかを欠く
- `wrong_camera_id`：参照の `camera_id` が `camera_frames` のキーと異なる
- `wrong_episode_or_tick`：別の試行またはtickの取得である
- `future_image`：tick時刻より後に取得されたか，Decision時刻より後に利用可能になった
- `unsupported_encoding`：`rgb8` ではない
- `malformed_reference`：参照がJSONオブジェクトではない

形式v1の単一 `head_image` には時計と取得時刻がないため，中央画像として数えるが，`timing` を `legacy_unknown` とする．時刻同期を証明するものではない．
