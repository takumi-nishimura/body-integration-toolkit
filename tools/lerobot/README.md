# 研究ログを LeRobotDataset v3.0 に変換する

完結した研究セッションから，指令の判断時に利用できた実測状態・画像と，その判断で実際に送った指令を組にします．出力はローカルの LeRobotDataset v3.0 です．公式の LeRobot 0.7.0 で書込み，終了処理，読戻しまで行います．[公式のデータ形式](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3)．

## 実行

リポジトリのルートで次を実行します．最初の依存導入にはネットワークを使用します．変換用の Python 3.12 環境とロックは `tools/lerobot` にあります．

```sh
uv sync --project tools/lerobot --locked
uv run --project tools/lerobot --frozen --offline python tools/lerobot/convert.py \
  runs/keyboard-session out/keyboard-video --config tools/lerobot/dual_xarm7_video.json
```

`runs/keyboard-session` は完結した双腕セッションのパスに置き換えてください．この設定では，左右各7関節の実測値・送信値と，左眼・右眼・仮想中央カメラの映像を10 Hzで保存します．出力先には元セッションの外の新しいディレクトリを指定します．公式ローダーによる検証が通ると，エピソード数，フレーム数，CPU バッチの件数が表示されます．Hub のオフライン設定は変換コマンドが有効にします．公式ローダーのローカルキャッシュ先は `HF_DATASETS_CACHE` で指定できます．

| 設定 | 実測の `observation.state` | 送信値の `action` | 画像 |
| --- | --- | --- | --- |
| [minimal.json](minimal.json) | 左の手先姿勢（最小例） | `tcp_pose_xyzw` | なし |
| [mock.json](mock.json) | 左右の手先姿勢 | `tcp_pose_xyzw` | なし |
| [dual_xarm7.json](dual_xarm7.json) | 左右各7関節の角度 | `joint_position_rad` | なし |
| [dual_xarm7_video.json](dual_xarm7_video.json) | 左右各7関節の角度 | `joint_position_rad` | 高さ376×幅672の3眼，カメラごとのMP4 |
| [試験用設定](tests/head-image.json) | 右腕，左腕の順に各2関節 | `joint_position_rad` | 高さ8×幅12の RGB PNG |

姿勢は共通の胴体座標系の `[x_m, y_m, z_m, qx, qy, qz, qw]`，関節角は rad です．`arm_ids` に学習対象と連結順を，関節を使う場合は `joint_names` に各腕の全関節の出力順を指定します．変換器はセッションの manifest にある名前から元の添字を求めます．同じ長さでも関節名や送信空間が一致しないと変換は失敗します．`episode_ids` で元の試行を選択でき，省略すると全試行を対象にします．

動画に含めるカメラは `video_cameras` に元ログの `camera_frames` のIDと `[高さ, 幅, 3]` を指定して選びます．例えば仮想中央だけを使うなら `"video_cameras": {"head_center": [376, 672, 3]}` とします．登録したカメラごとに `observation.images.<ID>` ができ，公式ローダーで行を読むと `[3, 高さ, 幅]` のRGBテンソルが返ります．元ログのPNGには元の解像度・画素を保持します．

標準の動画設定は公式の `RGBEncoderConfig` でMP4内のAV1を可逆に設定します（`libaom-av1`，`gbrp`，CRF 0）．色差サブサンプリングと量子化による画素差を避けるためです．保存後にPyAVを使う公式ローダーで全行・全カメラを復号し，同じ元PNGの全RGB値との一致を確認します．可逆設定では，非可逆圧縮に比べて映像によっては出力サイズが大きくなります．

## 融合の反映割合

各操作者の入力を共有身体へ反映した割合は，`fusion_weight_operators` に操作者IDを出力順に並べると書き出せます．例えば `dual_xarm7.json` に `"fusion_weight_operators": ["A", "B"]` を加えると，`fusion.weights` にfloat32の長さ4のベクトルができ，`names` は `left_arm.A`，`left_arm.B`，`right_arm.A`，`right_arm.B` です．腕は `arm_ids` の順，各腕の中は設定した操作者の順で，記録内の辞書の順序には依存しません．操作者の人数は問いません．設定を省略すると，この特徴量と後述の参照は出力されず，従来と同じデータセットになります．

値は，状態・行動と同じ選択したtickの `targets.<腕>.decision.weights` です．これは融合器 `FusionController` が負でない重みを合計1に正規化し，そのtickで各操作者の増分に掛けた割合です．重み0の操作者は追跡されますが，増分には寄与しません．tick直下の `weights.<腕>` は実験設定から融合器へ渡す入力で，正規化の計算が融合器と異なるため使いません．出力の値は元の値をfloat32に変換したものです．LeRobotの方策は `observation.` で始まる特徴量を状態入力として扱います．反映割合は実測ではなく融合の条件なので，既定で方策入力に入らない `fusion.weights` に置きます．方策の条件に使う場合は学習側で指定してください．

対象腕の `decision.weights` がない，または設定した操作者が欠けるtickは `fusion_weights_missing`，数値でない・非有限・0以上1以下でない値を含むtickは `fusion_weights_invalid` として不適格にします．ほかの不適格tickと同じく区間を分け，腕とともに `exclusions` に記録します．欠けた割合を0などで補うことはしません．設定にない操作者の割合が記録にある場合は，一部の操作者だけを出力することになるため変換を失敗させます．試行ごとに操作者が異なるセッションでは `episode_ids` で同じ操作者の試行を選んでください．`source_rows.jsonl` の各腕の `fusion_weights` には，その行の元の値が設定した操作者の順に入ります．`source_record_index` と合わせて元レコードの値をたどれます．

## 時刻とエピソード境界

- **制御の区間**．全ての制御tickで対象腕の保持，未送信・送信拒否，指令ID，判断に使える実測状態を検査します．実測は同一時計上で取得時刻 ≤ 利用可能時刻 ≤ 決定時刻，かつ取得から決定までが `max_age_ns` 以下であることが条件です．不適格なtick，試行境界，欠けたtick・論理時刻の飛びで区間を分け，画像履歴も空にします．tickや時刻の重複・逆行はエラーです．
- **出力の格子**．`fps` は制御周波数以下の正の整数です．各制御区間の最初の論理時刻から最後の論理時刻までに格子を置きます．各格子時刻以下で最新の `decision_ns` を持つ実tickを選び，同じtickの `observed` と確認済みの `command.sent_values` を対にします．最初の決定前，または選んだ決定の対象腕に格子時刻より後の送信時刻がある場合，その格子は出力しません．送信時刻のない旧ログでは受理済み指令とそのID・送信値を使い，未計測の時刻には `null` を残します．
- **画像の対応**．選んだ決定のtickまでに同一区間のログに現れた参照から，`clock_id` が一致し，取得時刻 ≤ 利用可能時刻 ≤ **決定時刻**を満たす最新の取得画像を選びます．遅れて届いた画像は到着後の決定で候補になり，到着前の決定には使いません．時計の違う画像や時刻が不明・逆転した画像は使いません．取得から決定までの年齢が `camera_max_age_ns` 以下なら過去の画像を再利用できます．この設定を省略すると `max_age_ns` を使います．
- **画像がない格子**．初回未到着，期限切れなどで必要な画像がそろわない格子は除外し，次に使える格子から別の出力エピソードを始めます．撮影の間の制御tickは，それだけでは区間を切りません．例えば50 Hz制御・10 Hz出力でtick 1，6，11，…に撮影すると，格子0は未到着で，格子5，10，15，…には80 ms前の画像が対応します．`camera_max_age_ns` が80 ms以上なら，そこから1本のエピソードになります．
- **時刻の照合**．出力の `timestamp` は各出力エピソードの先頭を0とした `frame_index / fps` です．`source_rows.jsonl` には格子を打ち直さずに求めた元時計上の `grid_time_ns`（ns未満を切捨て），選んだtickの `time_ns` と `decision_ns`，カメラごとの `camera_frames` を保存します．その中の `source_record_index` と `source_tick` は画像参照が記録された行・tickです．取得・利用可能時刻とPNGの相対パスも残ります．

## 元ログとの照合

`source_rows.jsonl` は出力の行順に，出力の episode／frame 番号，元の試行 ID，tick，論理時刻と決定時刻，各腕の観測・利用可能時刻と指令 ID，採用した画像の参照を記録します．各指令は元試行・tick・腕・指令 ID の組で特定できます．送信時刻は元の `command.sent_time_ns` に値があれば保存し，未計測は `null` です．`source_record_index` は元の `records.jsonl` の0始まりの行番号で，入力サンプル，重み，校正・融合の判断をたどれます．

`conversion.json` に元セッションの完了情報の SHA-256，変換コード・ロックのハッシュ，変換設定，元試行の範囲，除外理由・位置，読戻し結果が入ります．変換器は一時ディレクトリで生成・検証してから出力先を確定します．全行の特徴名・順序・型・値，エピソード番号，時刻，設定した画像の画素を検査し，最大8件の CPU バッチを構築します．現実装は元の JSON レコードと変換計画を読み込むため，その分の空きメモリが必要です．

`exclusions` の `scope: camera_reference` は不正な時計・時刻やカメラIDのために捨てた画像参照です．その決定で有効な過去画像があれば行は残ります．`scope: output_grid` は除外した出力時刻を示します．`decimated_ticks` は連続した適格な制御区間のうち，どの格子にも選ばれなかった制御tick数です．

キーボード双腕例の `head_image` は仮想中央カメラを参照します．中央RGBを静止画として含める場合は，双腕の変換設定に `"head_image_shape": [376, 672, 3]` を加えます．ほかの解像度では `manifest.json` の `camera_calibration.head_center.resolution` から幅・高さを読み，高さ・幅・3の順で指定します．

セッションや試行に実験固有のメタデータ・注釈・試行outcomeがある場合，`conversion.json` の `research_metadata` が `meta/research.json` を指します．選択した元試行ごとに開始・終了メタデータ，trial status・終了理由・tick数，出力エピソード番号，元の時刻・時計ID・レコード番号付きの注釈を読み出せます．`conversion.json` の `session_end` には計画全試行の完了・停止・未開始状態が残り，未開始試行はデータセットエピソードを作りません．標準の学習特徴量は公式の `meta/info.json` にあります．[研究ログへの登録例](../../README.md#実験固有の項目を記録する)

## 研究ログの完結性と回収

`SessionWriter` は新規ディレクトリに `manifest.json`，改行区切りの UTF-8 `records.jsonl`，`status.json` を作ります．`append` は JSON のスナップショットを有界キューへ入れます．レコードは既定で最大1 MiB，待ち行列は256件です．既存画像はセッション内の一意な相対パスに保存してから参照を渡します．RGB配列を渡す場合は，`append(record, rgb_images=...)` が各配列をコピーし，記録スレッドがPNG符号化，ハッシュ計算，ログ書込みを行います．未保存のRGB配列の合計上限は既定で64 MiBです．

キュー超過や書込みエラーは `SessionError` として通知されます．終了時は既定で最大10秒キューの排出を待ちます．必須記録の欠落，開いたままの試行，排出期限超過では `invalid`，割り込みでは `interrupted` を残します．プロセスが突然終了した場合は `recording` が残り得ます．`submitted` は最初に失敗した投入を含む件数，`written` は状態を保存した時点で完全に書き終えた行数です．`complete` の通常読込みでは件数と manifest・全レコード・参照画像の SHA-256 を照合します．

部分ログを調べるときは，基本環境から `body_integration_toolkit.recording.recover_records(path)` を使用します．先頭から改行まで読める JSON オブジェクトを順に返し，不正な行または途中で切れた行で停止します．回収した行の内容と順序を検査してから研究上の解釈を行ってください．

## 受入試験

```sh
uv run --frozen --offline python -m pytest -q tests/test_recording.py
uv run --project tools/lerobot --frozen --offline python -m pytest -q tools/lerobot/tests
```

画像付き試験は，2試行11 tick の研究ログと RGB PNG を一時ディレクトリに生成します．保持・拒否・状態遅着・画像遅着の4行を除き，欠けた tick の両側も分け，5エピソード7行を照合します．通信を禁止した状態で公式ローダーから画素，入出力の関節順と値，時刻，指令への参照を読み戻します．カメラなしの模擬入力は `mock.json` を使ってコマンドから検証します．反映割合の試験では，記録と異なる操作者順を設定し，公式ローダーの値と `source_rows.jsonl` を各行の元tickの `decision.weights` と照合します．割合の欠落・不正による区間分割と，3人の操作者の並びも確かめます．

動画の試験では，50 Hz制御の2試行について眼ごと・時刻ごとに異なるRGB画像を別々の位相で生成します．3眼設定と右眼のみの設定を10 HzでMP4に変換し，決定が格子時刻より遅れた行も含め，公式ローダーが返した各画像，状態，行動，時刻を元の記録と照合します．

検証済みの組合せはLeRobot 0.7.0／Dataset v3.0です．新しい公式版を採用するときは `tools/lerobot/pyproject.toml` の固定版と `tools/lerobot/uv.lock` を一緒に更新し，その環境で状態のみ・静止画・複数眼MP4の生成と公式ローカルローダーでの読戻しを再実行します．バッチと元記録の照合まで通った組合せを対応版として記録します．[パッケージ版](https://pypi.org/project/lerobot/0.7.0/)・[公式データセット仕様](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)．
