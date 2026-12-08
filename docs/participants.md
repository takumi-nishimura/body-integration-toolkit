# Participant，teleoperator，policy，source

この文書は，v0.7のparticipant中心構成における入力ノードと提示ノードの境界を定める．現在の標準経路は1段構成であり，参加者側ノードが直接 `participant_pose` を出力し，旧 `participant_controller`／`participant_terminal`／bridgeノードは存在しない．

## 所有境界

- `Participant` は実験上の操作主体である．設定上は `A`，`B` などのIDを持ち，入力装置そのものではない．
- `teleoperator` は人間操作デバイスから入力を作る．現在の入口は `nodes/teleop/keyboard.py`，`nodes/teleop/mocap.py`，`nodes/teleop/xr_controller.py` である．
- `policy` は観測から参加者入力を推論する．現在の入口は `nodes/policies/lerobot.py` であり，LeRobot依存は実行時にだけ読み込む．
- `source` は非対話の入力列を供給する．現在の入口は決定的軌道 `nodes/sources/scripted.py` とcanonical replay用 `nodes/sources/replay.py` である．
- `align` は複数参加者の `participant_pose` をtick・参加者で照合し，座標変換と時計変換を行う．融合，HOLD/rearm，backend RPC，記録は `controller`，`backend`，`recorder` が担当する．
- `feedback` はbackend出力を参加者へ提示する下流ノードであり，制御ループはその完了を待たない．

## 実験設定

各参加者には `teleoperator`，`policy`，`source` のいずれか一つだけを割り当てる．旧 `inputs:` キーは拒否される．共有ストリームは `streams` に宣言し，参加者側の `targets` で腕と剛体の対応を示す．

```yaml
streams:
  motive_main:
    type: mocap_motive
participants:
  A:
    teleoperator:
      type: mocap
      stream: motive_main
      targets:
        left_arm: {rigid_body: A_left}
        right_arm: {rigid_body: A_right}
  B:
    source:
      type: scripted
      trajectory_ticks: 201
      translation_m: [0, 0.02, 0]
      rotation_vector_rad: [0, 0, 0]
```

繰り返し使う入力は `configs/experiments/experiment_compositions.yaml` の `input_profiles` に置き，`input_profile` で参照できる．参照は合成時に展開され，追加フィールドの結合はできない．`control_condition` を選ぶと `period_ns` と `controller` も同じcatalogから展開される．標準条件は10ms（100Hz）であり，`trajectory_ticks` はあくまで制御tick数だが，同梱設定の値は従来の実時間長を保つように周期比で換算してある．

## `participant_pose` メッセージ

teleoperator，policy，sourceはいずれも experiment の `trial_control` を受け，対象tickに対応する `participant_pose` を最大1件出力する．messageには `participant_id`，`input_kind`，`input_adapter`，`input_origin`，source epoch/sequence，session clockへ写した `session_time_ns`/`available_time_ns`，両腕pose，任意のhand target，key evidence，stream metadataが入る．姿勢が欠けた場合も，欠けた理由を残して `None` とし，古い姿勢を新しい観測のように再時刻付けしない．

device入力の `source_time_ns` は，その情報を受信hostで知ることができた真の到着時刻である．participant nodeは `trial_control` を受けたhost時刻との対応から区間線形補間でsession clockへ写す．同じ `(epoch, sequence)` を後続tickで零次保持しても，元の到着時刻を保存する．policyでは観測到着時刻と推論結果の系列が evidence に残る．scripted sourceのように意図tick自体が論理時刻である入力は，live到着時刻へ付け替えない．canonical replayは記録された時刻と世代を複製し，再生実行時の時刻で上書きしない．

## 入力ノード

### keyboard

`nodes/teleop/keyboard.py` は一人分のfocus-bound keyboard teleoperatorである．`trial_control` を受けて姿勢を積分し，`participant_pose` を出力する．`N`，Enter，Esc，window closeは `trial_request` として出力され，experimentノードが検証して試行境界やrearmへ変換する．

通常入口 `dataflows/dual_xarm7_mujoco_keyboard_a.yml` では，keyboardノードはbackendの `camera_frame` と `body_state` も購読し，同じプロセス内の操作windowへ最新画像と状態行を表示する．これはparticipantへの提示を別processへ分けたfeedback構成とは別の，keyboardノード内蔵の簡易提示である．windowのfocusがない間は人のkey edgeを取り込まず，focus喪失で保持中のキーを解放する．

有限scriptを渡すと同じノードをheadlessで検証できる．`dataflows/examples/keyboard_a_scripted_mujoco.yml` は `BIT_KEYBOARD_WINDOW=headless` を設定し，`examples/workflow_keyboard_script_a.json` の `{at,key,pressed}` を使う．`at` は入力tickであり，同梱scriptは標準10ms周期で従来と同じ押下時間になるよう換算済みである．scriptのSHA-256/pathと各edgeの意図tickは記録に残り，手動window入力と区別できる．

```bash
uv run --frozen --offline --no-sync dora validate dataflows/dual_xarm7_mujoco_keyboard_a.yml
uv run --frozen --offline --no-sync dora validate dataflows/examples/keyboard_a_scripted_mujoco.yml
```

### mocap

共有のMotive受信は `nodes/mocap_source.py` が担当し，完全な `mocap_frame` を配信する．`nodes/teleop/mocap.py` は参加者ごとに起動し，設定した `stream` と `targets` に合う剛体だけを取り出して `participant_pose` を作る．したがって，複数参加者が同一ストリームを使う場合でもrestart epochとframe sequenceを共有でき，別々の受信ソケットを開かない．

`tracking_valid` が失われた剛体や，frameに存在しない剛体はposeを `None` にし，理由をsample metadataへ残す．古い位置を使い回さない．

### XR controllerとpolicy

`nodes/teleop/xr_controller.py` はruntime-neutralなadapterであり，XR runtimeがない環境ではconnect時に明示的に失敗する．`nodes/policies/lerobot.py` は `camera_frame`/`body_state` を観測として受け，推論が完了したactionをtickに対応付けて出す．action chunkを返すpolicyでは，chunk内の後続要素にも元の観測・推論時刻を保持する．

### scriptedとreplay

`nodes/sources/scripted.py` は決定的軌道を供給する．`--alternate` を付けたB側入力は，標準入力と同じ契約で別軌道を出す置換例である．`nodes/sources/replay.py` は `BIT_REPLAY_SESSION` に指定した確定セッションのcanonical inputを，記録されたepisode/tick対応で再送出する．時刻，世代，sequence，姿勢を再生時の値へ書き換えない．

## feedbackノード

`nodes/feedback/screen.py`，`nodes/feedback/hmd.py`，`nodes/feedback/haptic.py` はbackend出力を消費する独立ノードである．標準の接続は `backend/camera_frame` と `backend/body_state` で，必要なら途中に刺激・遅延ノードを挿入できる．`--ack` を付けた場合の `feedback_ack` は提示証拠だが，controllerやexperimentはそれを待たない．したがって，提示なし条件はscreenノードを省くだけで表せる．

```yaml
- id: feedback_screen_a
  path: ../../nodes/feedback/screen.py
  args: A --camera head_center --headless
  inputs:
    camera_frame: backend/camera_frame
    body_state: backend/body_state
  outputs: []
```

`dataflows/examples/feedback_screen_mock.yml` はこの配線を持つ最小例である．HMDとhapticの実デバイスdriverは未選定であり，`--headless` を外した実行はruntime未接続を明示するエラーになる．画面の表示証拠は「指定payloadがそのwindowへ描画された」ことまでを意味し，参加者が見た・理解したことを意味しない．

## 検証

配線構文は `dora validate` で確認する．ノード契約，keyboard trial request，feedback runner，mocap分離，policy遅延，replay入力はpytestで回帰する．

```bash
uv run --frozen --offline --no-sync dora validate dataflows/examples/feedback_screen_mock.yml
uv run --frozen --offline --no-sync pytest -q \
  tests/test_teleop_policies_sources.py tests/test_workflow_keyboard_input.py \
  tests/test_feedback_nodes.py tests/test_participants.py
```

記録入力を同じ整列・融合・身体経路で再実行する場合はcanonical replay dataflowを使う．元セッションを `BIT_REPLAY_SESSION` に，新しい保存先を `BIT_OUTPUT` に指定し，`BIT_EPISODE` と実験設定を元セッションと一致させる．詳細は[記録，provenance，canonical replay](dora-workflow.md#recording-provenance-and-canonical-replay)を参照する．canonical replayが再実行するのは制御に消費された正準入力であり，提示画像やfeedback acknowledgementの再配信ではない．
