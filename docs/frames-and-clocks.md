# 時刻付き座標フレームと時計対応

この実装は，装置なしで再現できる入力から制御，記録，canonical replayまでの時間・座標契約を定める．目的は，異なる装置時計の値を直接比較せず，校正 revision と有効期間を記録したうえで，因果的に利用可能な変換だけを制御へ使うことである．

## 基本概念

- `session clock` は episode tick と制御判断の基準時計である．
- 入力装置は `source_clock` と `available_clock` を宣言できる．それぞれ mapping を通じて session clock へ変換される．
- mapping は offset，drift，不確かさ，有効期間，revision を持つ．範囲外や未知の時計は制御入力として拒否される．
- frame tree は `parent_frame` から `child_frame` への pose を持つ．body 設定の root frame（例では `avatar/torso`）を制御基準とし，そこへ向かう経路が必要である．root frame を別名へ変更した場合も，通常 retarget と再校正の両方でその設定名が使われる．
- 動的変換は測定時刻，利用可能時刻，有効開始・終了時刻を持つ．将来到着した変換や期限切れの変換は選ばない．
- 変換には authority と revision がある．同じ revision を別の時刻や姿勢で再登録することはできない．

## 実験設定

`configs/experiments/timed_frames.yaml` が完全な装置なし例である．主要部分は次の形である．

```yaml
clocks:
  session: synthetic_session
  mappings:
    tracker_a:
      offset_ns: -1000000
      drift: 0.000001
      uncertainty_ns: 500
      valid_start_ns: -10000000
      valid_end_ns: 1000000000
      revision: tracker-sync-r1

frames:
  dynamic:
    - parent_frame: avatar/torso
      child_frame: input/A/left_arm/base
      pose:
        position: [0, 0, 0]
        quaternion_xyzw: [0, 0, 0.7071067811865476, 0.7071067811865476]
      authority: calibration/operator_a
      revision: a-left-mount-r1
      time_ns: 0
      available_time_ns: 0
      valid_start_ns: 0

participants:
  A:
    source:
      type: scripted
      frame:
        reference: input/A/{target}/base
        target: input/A/{target}/controller
      timing:
        source_clock: tracker_a
        available_clock: tracker_a
```

`{target}` は腕 ID へ展開される．`frame.control` を省略すると body の root frame が制御基準になる．`frame` を持つ入力では，既存の `mount` は初期校正として使われるが，`frames` 設定に同じ辺が既にある場合は静的 mount と明示校正の両方を曖昧に重ねない．

`frame` と `timing` は，`participants.<ID>.source`／`teleoperator`／`policy` のいずれかの入力割当の内側に置く．トップレベルの旧 `inputs:` キーは現行スキーマでは拒否される．`timing` を持つ入力では，raw record の `source_time_ns` と `available_time_ns` は宣言した装置時計の値である．内部 alignment へ渡す前に session clock へ変換され，元の値，時計 ID，mapping revision，不確かさが `time_mapping` として記録される．`timing` を持たない入力は従来通り session clock の値として扱われる．

## participant入力の到着時刻写像

live participant入力では，受信hostのmonotonic時計で観測した到着時刻が，制御で使う鮮度と到着時刻の根拠である．v0.7の1段構成では，各teleoperator/policy/sourceノードがdeviceまたは観測の到着時刻を保持し，`ParticipantPoseAssembler` がcanonical sampleへ写す．device入力では，受信hostのmonotonic時計を `receive clock` とし，`source_time_ns` はその情報をノードが利用可能になった真の受信側時刻である．decodeや後続処理の遅延で到着時刻を取り直さない．同じ入力を後続tickで零次保持しても，元の `(epoch, sequence)` に対応する時刻を再計算せずに保持する．

session clockは制御tick番号から作る論理時計なので，participant側ノードは各 `trial_control` tickを受けたhost時刻との対応を観測し，直近のtick区間ではhost時刻を線形補間してsession clockへ写す．最初のtickより前ではwall-paced論理時計の約束に必要な1 ns対1 nsの傾きで遡り，最新tickより後では直近に観測した傾きを延長する．試行境界では入力基準と融合状態が初期化され，制御が待機する場合があるため，この対応付けも新しい試行の最初のtickから立て直す．

この写像はwall-clock pacingのジッタをサブtick分解能で残すことを意図的に受け入れる．host時計が同一値を返すほど接近したtickでは，その曖昧な瞬間を新しいtickへ対応付け直し，幅ゼロの区間を補間しない．写像ごとのanchors，source/target clock，補間区分はsampleとtick metadataの `arrival_time_mapping` に残り，`clock_mapping_ref` が方式を識別する．数値の同期誤差を外部較正なしに保証しないため，ここで不確かさゼロとは主張しない．

`timing`を持つ装置入力は従来どおり設定済みの`ClockMapping`を使う．finite scripted inputのように意図したtick自体が入力の論理時刻である経路は，live到着時刻へ付け替えない．canonical replayは保存されたsampleの `session_time_ns`，`available_time_ns`，`receive_time_ns` と受信観測のevidenceを複製し，replay実行時の受信時刻で上書きしない．

## 試行中の再校正

合成 episode では次の event で再校正できる．

```yaml
- tick: 10
  kind: rebase
  operator: A
  targets: [left_arm]
  revision: a-left-mount-r2
  pose:
    position: [0.01, 0, 0]
    quaternion_xyzw: [0, 0, 0.7071067811865476, 0.7071067811865476]
```

再校正は `authority` を指定しなければ，既存の control/reference 辺の authority を引き継ぐ．同じ `(target, operator, revision)` を同一の姿勢と authority で再送しても二重適用されない．同じ revision へ矛盾する姿勢または authority を送った場合は，既存校正を暗黙に置き換えず `conflicting_rebase` として拒否する．別 revision は新しい校正である．

rebase された腕と操作者では，その tick の入力 generation が進む．融合重みは再校正によって変えず，再校正された入力だけが新しい baseline として不連続増分を 0 にする．影響を受けない入力は通常どおり設定済みの重みで増分を寄与し，event に含まれない腕も従来の重みと generation を保つ．すべての正重み入力が再校正された場合でも controller を自動 reset せず，`previous_target` mode では直前に受理した target を基準に保つ．実機計測がその target へ追い付いていなくても，baseline を計測位置へ引き戻さない．明示的な rearm は従来どおり計測位置を基準に再初期化するが，再校正自体は rearm ではない．正重み入力が欠損・無効であれば再校正によって免除せず HOLD し，零重み入力だけを optional として扱う．

## 拒否と記録

次の場合，その入力の pose は `None` になり，`validity: invalid` と理由が記録される．

- 未知の時計，mapping 有効範囲外，availability が acquisition より前になる因果違反，未来 availability．
- 現在より古い retired source epoch．古い packet は現在 stream を置き換えず，`stale_epoch` として拒否される．真の source restart は新しい raw epoch として区別され，承認された rebase generation とも区別される．
- 未知の frame，frame path 欠損，変換未到着，変換期限切れ．
- 権限の競合，同時刻または同 revision の矛盾した再校正．

session manifest には `frame_configuration`，`frame_configuration_revision`，時計 mapping の correspondence が残る．各 mapped sample には `configuration_revision`，`time_mapping`，`frame_transform.uses`，必要に応じて `input_epoch` が残る．時計 mapping に失敗した場合も，元の時計値と時計 ID を残したまま拒否理由を記録する．これにより live run とcanonical replayが同じ校正系列を再構成できる．

schema version 2 の session では，LeRobot export は `command_result` と BodyState 内の観測時刻，利用可能時刻，時計 ID，validity を必須とする．これらが無い v2 record は旧形式へフォールバックせず除外される．schema version 1 の旧記録だけ legacy target 時間欄を使える．

## 実行方法

```bash
uv run --frozen body-integration demo \
  --config configs/experiments/timed_frames.yaml \
  --backend mock --output runs/timed-frames
uv run --frozen body-integration inspect runs/timed-frames
```

旧い synthetic/keyboard 設定には `frames` や `timing` を書かなくてよい．その場合は従来の static mount，Unity basis，motion scale の順序と log shape が維持され，frame/clock enrichment は追加されない．
