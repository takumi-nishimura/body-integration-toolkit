# body-integration-toolkit

複数の操作者が一つの身体を動かす研究のためのPythonツールキット．各操作者の手先の並進差分と相対回転を共通座標で融合し，身体に送った指令と観測した状態を同じ試行から取り出せる．

このREADMEでは **v0.1.0** のソース実行と別プロジェクトでの利用方法を扱う．[設計文書](DESIGN.md)の `v0.7` は設計の版番号である．利用者に影響する変更と開発版からの移行は[変更履歴](CHANGELOG.md#v010)，機能と受入条件は[要件定義](REQUIREMENTS.md)を参照．

## 最初の試行（実機・画面なし）

Python 3.12とuvを用意し，取得したリポジトリのルート（`pyproject.toml`，`uv.lock`，`configs/` があるディレクトリ）で実行する．`uv sync` は同梱のロックファイルからソース実行用の `.venv` を作る．初回の依存取得にはネットワーク接続が必要な場合がある．

```sh
uv sync --locked --no-dev --python 3.12
uv run --no-sync body-integration demo --output runs/first
uv run --no-sync body-integration inspect runs/first
```

合成入力で，模擬左腕をAが単独で動かす `solo` と，Aの前方移動とBの上方移動を等重みで融合する `shared` を実行する．指令と，遅れて追従する模擬身体の観測は `runs/first/records.jsonl` に残る．

`inspect` が終了コード `0` を返し，JSONに `"complete": true`，`"backend": "mock"` と2試行が出れば，記録のハッシュと構造の検査まで完了している．[検査結果の読み方](docs/inspection.md)

再実行するときは，`demo` と `inspect` の両方で同じ未使用の出力先に変える．模擬身体の例にはMuJoCo，dora-rs，機器SDKが不要である．

### 次に試すこと

| 目的 | 手順 |
| --- | --- |
| 画面を開かず，MuJoCoで到達・把持を試す | [単腕で2つの制御器を融合する](#単腕で2つの制御器を融合する) |
| 画面を見ながら両腕を操作する | [キーボードで双腕を動かす](#キーボードで双腕を動かす) |
| 入力ノードや融合器を交換し，記録入力で再実行する | [dora-rsでの実行](#dora-rsでの実行) |
| 記録をLeRobotDatasetへ変換する | [LeRobotへの変換](#lerobotへの変換) |

### v0.1.0の対象と実機検証

装置なしで試せる経路は，合成入力と模擬身体，MuJoCoの双腕・単腕例，キーボード操作と模擬カメラ，dora-rsでの記録・再実行，LeRobotへのローカル変換である．

実機xArm用SDKバックエンド，共有Motive受信ソースと入力アダプタ，XR姿勢入力および提示のインターフェースがソースにある．xArmの送信・停止と安全条件，OptiTrackの実機ストリーム，Unity・HMDとの往復，触覚提示，実カメラの取得と校正は，使用する装置での受入検証が別途必要である．[入力・提示の構成](docs/participants.md) · [装置を含む受入条件](REQUIREMENTS.md)

## 別の研究プロジェクトから使う

共通の制御器や標準モデルを使うときは，このリポジトリのルートで `uv build` を実行する．`dist/` にソース配布物とwheelが生成される．[本体と同梱資産の利用条件](LICENSE.md)を確認し，wheelを利用先のuvプロジェクトの `wheels/` に置く．次のコマンドは**利用先のルート**で実行する．

```sh
uv add --python 3.12 --extra sim wheels/body_integration_toolkit-0.1.0-py3-none-any.whl
uv run --no-sync body-integration demo --backend mujoco --config configs/experiments/dual_xarm7_demo.yaml --episode equal --output runs/check
uv run --no-sync body-integration inspect runs/check
```

wheelには標準設定とMuJoCoモデルを含む．CLIは指定された `configs/...` が手元にあればそのファイルを優先し，なければ同梱設定を探す．研究を再現する際は，利用先の `uv.lock` と対応するwheelも保持する．単腕の実行例，doraのノード・データフロー，LeRobot変換器はソース一式から使う．

## キーボードで双腕を動かす

デスクトップでウィンドウを開ける環境を使い，リポジトリルートで次を実行する．左上の俯瞰で，肩の上に取り付けたZED Miniの筐体と双腕が見える．俯瞰の水色の枠は左手先，橙色の枠は右手先の位置制限を示す．枠内でも衝突などにより動作が制限される．右上は左右レンズの中点から見た映像，下段は左眼・右眼のステレオ映像である．ウィンドウにフォーカスを置いて `W` と `O` を同時に押すと，左手先が前へ，右手先が上へ動く．

```sh
uv sync --locked --no-dev --python 3.12 --extra sim
uv run --no-sync body-integration keyboard
```

![キーボードで左手先を前へ，右手先を上へ動かしたときの操作画面．上段は俯瞰と中央視点，下段は左眼と右眼](examples/keyboard_head_views.png)

**視点を拡大するには数字キーを使う．** `1` は俯瞰，`2` は仮想中央，`3` は左眼，`4` は右眼を表示する．俯瞰では左ドラッグで回転し，カメラ筐体にポインターを置いてホイールを回すと取付部を拡大できる．`0` で初期の4面構図に戻る．どの表示でも同じキーで双腕を操作・撮影できる．

| 操作（方向は胴体基準） | 左 | 右 |
| --- | --- | --- |
| 前へ ／ 後ろへ | W ／ S | I ／ K |
| 左へ ／ 右へ | A ／ D | J ／ L |
| 上へ ／ 下へ | E ／ Q | O ／ U |
| グリッパーを開く ／ 閉じる | R ／ F | Y ／ H |

キーを押し続けると，押している時間に応じて各腕の目標が **0.10 m/s** で移動する．斜めに動かすときも合成した速度は同じである．`Shift` を押しながら操作すると，胴体の x・y・z 軸まわりを **0.50 rad/s** で回転する．画面下部に現在押しているキーとモードが出る．キーを離すとその腕の目標が止まり，シミュレータの手先が最後の目標に追従する．

両腕のフランジには標準のUFACTORY xArm Gripperが付く．`F` を押し続けると左手が閉じ，`R` で開く．右手は `H` で閉じ，`Y` で開く．開度の指令は毎秒50ポイント（全閉0%〜全開100%）ずつ変わり，キーを離した位置で止まる．腕と指を同時に操作できる．指の開き具合と実測の指間隔は試行ログの `hands` に残る．[グリッパーの設定，単位とモデル](docs/grippers.md)

フォーカスを外すと両腕のキーが解除される．制御や入力の読取りが長く止まった場合（既定250 ms超）も，移動を再開するには押し直す．到達できない目標などで HOLD が表示されたときは，移動キーを離して `Enter` で保持中の腕を現在の姿勢から再準備する．`Esc` またはウィンドウの閉じるボタンで試行を終了する．

直接操作画面では描画負荷を抑えるため，物体が落とす影を省いている．保存用カメラは影を含む従来の設定で描画する．

**RGB画像を保存するには `P` を押す．** 同じシミュレーション時刻の `head_left.png`，`head_right.png`，`head_center.png` が `images/<試行ID>/<tick>/` にそろう．筐体と手先の座標軸は俯瞰で確認できる．画像には各光学中心から見たロボットと周囲のシーンが写る．中央は左右レンズの中点から直接描いた仮想視点である．再生データフローでも同じ身体状態から必要な撮影を行えるが，手動撮影tickの疎なscheduleは複製しない．

一つのセッションで複数試行を収録するには，実験YAMLの `episodes` に開始順で試行を並べる．キーボードでは `N` で現在の試行を終え，準備画面でもう一度 `N` を押して次を始める．身体は前の姿勢を引き継ぎ，操作者の入力基準と融合状態は試行ごとに初期化する．`Esc` でセッションを終了すると，残りの試行には `not_started` が記録される．[複数試行の操作と撮影設定](docs/camera-sessions.md)

双腕の標準構成はZED Miniの公開外形と63 mmの基線を使う．既定のRGBは1視点672×376 pxで，WVGAの代表的な補正後焦点距離367 pxを使った平行ピンホールモデルである．光学中心はLite 6のフランジから前方10 mm，俯角は58°とし，カメラごとの内部・外部パラメータは試行ごとに保存する．筐体はキーボード操作と合成入力の双腕デモで共通である．[取付部の拡大画像](examples/zed_mini_housing.png) · [双腕のカメラ設定](configs/bodies/physical_configurations.yaml) · [モデルの出典・ライセンス](models/zed_mini/) · [Stereolabsの校正・画角資料](https://support.stereolabs.com/articles/8809264540-what-is-the-camera-focal-length-and-field-of-view)

保存先は起動時に端末に表示する．出力先を指定し，例えば10制御tickごと（既定の論理周期10 msで10 Hz）に3枚一組を保存するには，次を実行する．毎回新しいディレクトリを指定する．

```sh
uv run --no-sync body-integration keyboard --output runs/keyboard-session --capture-every 10
uv run --no-sync body-integration inspect runs/keyboard-session
```

キーボードは実験設定で `teleoperator.type: keyboard` を割り当てた姿勢入力である．各腕に対する仮想コントローラの姿勢サンプルは，合成入力と同じリターゲティング・融合・IKを通る．ログにはキーの押下と解放，目標，送信値，実測相当の姿勢を保存する．PNGは指令決定前の物理状態に対応し，`camera_frames` の共通取得IDから3視点を照合できる．光学座標系・内部パラメータ・胴体から見た各光学フレームは `manifest.json` の `camera_calibration` にある．Pythonからは，ヘッドリグを設定した `MujocoBackend` の `capture_head_rgb()` で，カメラIDをキーにしたRGB配列（高さ×幅×3，uint8）を取得できる．

### キーボードと合成軌道で同じ腕を動かす

[混在試行の設定](configs/experiments/keyboard_synthetic.yaml)では，Aが通常のキーで両腕を操作し，Bが胴体の+y方向に20 mm進んで戻る合成軌道を与える．AとBは各腕の同じ手先を共有する．Aの寄与率は左腕で0.75，右腕で0.25である．`participants` で操作者ごとの入力割当を，`weights` と `target_weights` で試行および腕別の重みを指定する．

```sh
uv run --no-sync body-integration keyboard \
  --config configs/experiments/keyboard_synthetic.yaml --output runs/shared
```

`Enter` で合成軌道だけを開始でき，途中からキーを押して介入できる．`trajectory_ticks: 201` の軌道は10 ms周期で2秒間を一度再生し，その後も手動操作を続けられる．フォーカス喪失や長時間停止で一時停止した軌道は `Enter` で再開する．腕がHOLDした場合は最初の `Enter` で腕を再準備し，次の `Enter` で軌道を再開する．

### 双腕デモの可動範囲と干渉判定

左右の手先の可動範囲は [身体構成](configs/bodies/physical_configurations.yaml) の各腕の `tcp_bounds_m` で設定する．座標は胴体基準のメートルである．標準設定の衝突余裕は20 mmで，指は全開閉範囲を含む．各tickで範囲外の候補を先に拒否し，範囲内の候補については左右の腕と固定フレームの干渉を送信前にまとめて調べる．判定が成立しなければ両腕とも送信を保留し，理由を試行ログに残す．モデルの余裕には実機の取付誤差や制動距離の実測値を含めていない．

## 模擬身体で追跡欠測とハンドを試す

最初の試行と同じ依存関係で，入力を失ったときの保持と再準備を再現できる．Bの追跡を失ったtick 5で出力を保持し，tick 8にサンプルが戻る．明示的な再準備イベントを与えるtick 10で実測から初期化し，増分ゼロで再開する．

```sh
uv run --no-sync body-integration demo --config configs/experiments/tracking_recovery.yaml \
  --output runs/tracking-recovery
uv run --no-sync body-integration inspect runs/tracking-recovery
```

ハンドの操作方法を試すには `uv run --no-sync python examples/mock_hands.py` を実行する．開閉型には開き具合を，関節型には名前付きの関節角を渡す．模擬ハンドが受け取った関節順を出力する．

## 単腕で2つの制御器を融合する

[単腕の実行例](examples/single_arm.py)は，[標準の双腕構成](configs/bodies/dual_xarm7.yaml)に机を追加し，選んだ片腕で課題を行う．下のコマンドは，画面や動画の描画なしで動く．結果のJSONには成否（`success`），シミュレーション時間，最終位置誤差が入る．成功時の終了コードは `0`，課題を達成できなかった場合は `1` である．

```sh
uv sync --locked --no-dev --python 3.12 --extra sim
uv run --no-sync python examples/single_arm.py reach
uv run --no-sync python examples/single_arm.py pick-place --arm right_arm --fast-weight 0.5
```

既定は左腕（`--arm left_arm`）．`--arm right_arm` で右腕を選ぶと，到達目標と把持位置が左右反転する．配置先は両腕とも机の中央付近で共通．待機腕は初期関節指令と開いた指を維持し，両腕の重力・速度依存力を補償する．待機腕の手先が初期位置から1 mm以上動いた場合は失敗とする．

両制御器は同じ実測手先位置から，目標に向かう並進速度を計算する．`fast` は比例制御（上限190 mm/s），`damped` は実測速度で減速するPD制御（上限120 mm/s）．各入力を10 msごとに積算し，標準の `WeightedFusion` で増分を合成する．`--fast-weight` は0でPD単独，0.5で等重み，1で比例単独となる．到達では初期姿勢を維持する．把持では両制御器が同じ回転入力を与え，接近中の1.5秒間で手首を下向きにする．指の開閉は課題の段階に従う．

- `reach` ではフランジのTCPが目標から2 mm以内，速度10 mm/s未満の状態を150 ms維持する．
- `pick-place` では一辺44 mm，質量55 gの自由物体を把持し，水平移送中は両指の接触と初期位置から50 mmを超える持ち上げを毎制御tickで確認する．開放・退避後，机だけに接触し，中心が目標から10 mm以内，並進速度10 mm/s未満の状態を150 ms維持すると成功する．

動画にはOpenGLとPATH上のffmpeg（libx264）が必要．出力先には未使用のファイル名を指定する．

```sh
uv run --no-sync python examples/single_arm.py pick-place --fast-weight 0.75 \
  --trace runs/trial-75.jsonl --video runs/trial-75.mp4
```

動画左上は各提案速度の大きさと融合後の変位を制御周期で割った大きさを示す．JSONLには操作腕，待機腕の手先のずれ，目標姿勢，制御前後の位置と時刻，各提案速度，融合重み，融合増分，指令位置を記録する．最初のtickは入力基準を初期化するため増分がゼロになる．物体の位置と接触先は物理更新後の値である．

この例は接触課題専用のシミュレーションであり，標準の身体モデル生成，融合器，IKを使い，MuJoCoの関節サーボを直接駆動する．実機接続，標準バックエンドの一括経路認証，標準セッションの再生には対応しない．

## 横付け双腕のシミュレーション

```sh
uv sync --locked --no-dev --python 3.12 --extra sim
uv run --no-sync body-integration inspect-body configs/bodies/dual_xarm7.yaml
uv run --no-sync body-integration demo --backend mujoco \
  --config configs/experiments/dual_xarm7_demo.yaml --output runs/dual
uv run --no-sync body-integration inspect runs/dual
```

ライブ表示には同じ引数に `--view` を加える．macOSではCLIがMuJoCoに付属する `mjpython` を起動する．表示には現在の試行，部位ごとの重みと並進増分，実現したTCPと受理目標の位置・向きを示す．

```sh
uv run --no-sync body-integration demo --backend mujoco \
  --config configs/experiments/dual_xarm7_demo.yaml --view --output runs/dual-view
```

胴体の軸はx前方，y左方，z上方．実機フレーム復元に基づく肩間隔は0.296 m，高さは1.243 mで，ベースの+zを左は+y，右は−yへ向ける．初期関節角は左右のTCPが胴体前方に来るように設定してある．復元幾何の仮定と未測定項目はフレーム幾何文書にまとめる．[双腕構成](configs/bodies/dual_xarm7.yaml) · [フレーム幾何](docs/frame-geometry.md) · [固定版モデルとライセンス](models/xarm7/)

双腕例には左だけ・右だけの単独操作，等比率，左右で異なる比率，寄与率の両端，静止中の重み変更の7試行がある．特定の試行だけを見るには，例えば `--episode unequal` を加える．合成入力の向き，試行順序，対象，重みは[実験設定](configs/experiments/dual_xarm7_demo.yaml)で変更できる．

![外向きに取り付けた左右のxArm7と両手先の座標軸](examples/dual_xarm7_mujoco.png)

`unequal` のtick 48を，記録した関節角と受理目標から描画した．上部ボックスの中央に立つLite 6の首の先端にZED Miniが付く．Aの重みは左腕で0.75，右腕で0.25．このときの試行開始時からの前方移動量は，MuJoCoの手先で左43.27 mm，右21.09 mmだった．肩の水色の棒は各基部の+z方向を示す．

## 実験設定スキーマ

実験の参加者は `participants` で宣言し，それぞれに `teleoperator`，`policy`，`source` のいずれか一つだけを割り当てる．doraの参加者側ノードは共通メッセージ `participant_pose` を `align` に直接送る．身体の駆動は `backend`，融合は `controller`，提示は独立した `feedback` が担当する．繰り返し使う入力は `configs/experiments/experiment_compositions.yaml` の `input_profiles` に名前を付け，`input_profile` で参照できる．旧 `inputs:` キーと旧 `control:` キーは読込み時に拒否される．

```yaml
control_condition: previous_target_10ms
streams:
  motive_main:
    type: mocap_motive
participants:
  A:
    teleoperator:
      type: keyboard
      linear_speed_m_s: 0.1
      angular_speed_rad_s: 0.5
  B:
    source:
      type: scripted
      trajectory_ticks: 201
      translation_m: [0, 0.02, 0]
      rotation_vector_rad: [0, 0, 0]
episodes:
  - id: shared
    weights: {A: 3, B: 1}
    target_weights:
      right_arm: {A: 1, B: 3}
```

`controller` は加重融合の型，基準モード，鮮度とステップ制限を保持する．`control_condition` を使う設定では，周期と `controller` の実値がcomposition catalogから展開される．`streams` はモーションキャプチャのように複数参加者が共有する入力ストリームの宣言であり，参加者側の `teleoperator.targets` が腕と剛体の対応を持つ．提示条件は実験YAMLへ埋め込まず，dataflow YAMLで `feedback` ノードを配線する．

## dora-rsでの実行

### 標準の1段ワークフロー

二人の合成入力から同じ双腕を動かす標準デモは，8つのdoraノードを起動する．操作者の入力手段を替えるときは対象者の入力ノードを，二人の入力の混ぜ方を替えるときは `controller` の実装を交換する．どちらもYAMLで配線できる．[MuJoCoの標準フロー](dataflows/dual_xarm7_mujoco.yml) · [ポートとメッセージの仕様](docs/dora-workflow.md)

| ノード | 担当する処理と主な出力 |
| --- | --- |
| `experiment` | 試行の開始・終了，論理時刻，重みを決め，`trial_control` を送る |
| `input_a`，`input_b` | 各参加者の姿勢・ハンド指令を `participant_pose` に出す．標準例では `nodes/sources/scripted.py` |
| `align` | 試行・tick・参加者を照合し，各入力を身体座標へ変換する |
| `controller` | 腕別に増分を融合し，制約後の候補を `fusion_candidate` に出して `backend` へ指令する |
| `backend` | mockまたはMuJoCoを駆動し，受理結果，実測姿勢，撮影画像を返す |
| `recorder` | 指令と観測を同じ試行に記録し，画像と実行したノードのソースを照合可能にする |
| `monitor` | 候補，送信結果，実測，tickの受領を購読する．`BIT_MONITOR_OUTPUT` で保存先を指定できる |

まず `mock.yml` で配線を検査し，等重みの1試行を実行して記録を検査する．`dora run` はローカルのプロセス間通信と共有メモリを使う．

```sh
uv sync --locked --no-dev --python 3.12 --extra dora
uv run --no-sync dora validate dataflows/mock.yml
BIT_EPISODE=equal BIT_OUTPUT=runs/dora-mock uv run --no-sync dora run dataflows/mock.yml
uv run --no-sync body-integration inspect runs/dora-mock
```

MuJoCoで実行・撮影する例には，`dora` に加えて `sim` と画像を描画できるOpenGL環境が必要である．同じ `.venv` で両方の依存関係を使うときは，`uv sync` に両方のextraを指定する．

```sh
uv sync --locked --no-dev --python 3.12 --extra dora --extra sim
BIT_OUTPUT=runs/dora-dual BIT_MONITOR_OUTPUT=runs/dora-monitor.jsonl BIT_CAPTURE_EVERY=100 \
  uv run --no-sync dora run dataflows/dual_xarm7_mujoco.yml
uv run --no-sync body-integration inspect runs/dora-dual
```

`BIT_OUTPUT` は元ログを上書きしない保存先なので，再実行するときは毎回別の名前に変える．既存のディレクトリを指定した場合はrecorderが記録を拒否する．`BIT_EPISODE=equal` で一つの試行だけを選べる．

### 同梱データフロー

| dataflow | 内容 |
| --- | --- |
| `dataflows/mock.yml` | mock backendでの標準双腕ワークフロー |
| `dataflows/mock_b_alternate.yml` | Bだけ別軌道のscripted sourceに交換 |
| `dataflows/mock_replay.yml` | mock backendでのcanonical replay |
| `dataflows/dual_xarm7_mujoco.yml` | MuJoCo backendでの標準双腕ワークフロー |
| `dataflows/dual_xarm7_mujoco_b_alternate.yml` | MuJoCoでBだけ別軌道に交換 |
| `dataflows/dual_xarm7_mujoco_fusion_replace.yml` | controllerだけ `weighted_fusion_measured.py` に交換 |
| `dataflows/dual_xarm7_mujoco_replay.yml` | MuJoCoでのcanonical replay |
| `dataflows/dual_xarm7_mujoco_replay_fusion_replace.yml` | 同じ記録入力でcontrollerだけ交換した再生 |
| `dataflows/dual_xarm7_mujoco_keyboard_a.yml` | Aを手動keyboard teleoperator，Bをscripted sourceにした通常入口 |
| `dataflows/examples/keyboard_a_scripted_mujoco.yml` | Aのkeyboard入力を有限スクリプト化したheadless検証例 |
| `dataflows/examples/feedback_screen_mock.yml` | backend出力を独立したscreen feedbackノードへ接続する例 |

最初の8件は `scripts/generate_standard_dataflows.py` から生成される．生成結果が同梱YAMLと一致することは次で確認できる．

```sh
uv run --frozen --offline --no-sync python scripts/generate_standard_dataflows.py --check
uv run --frozen --offline --no-sync dora validate dataflows/mock.yml
```

### keyboard teleoperatorとscreen feedback

操作者Aをキーボードに替え，Bの合成入力と一緒に同じ双腕を動かすには，次のフローを使う．起動後に操作ウィンドウで `N` を押すと試行が始まる．左腕は `WASDQE`，右腕は `IJKLUO` を押し続けて動かす．左グリッパーは `R` で開き `F` で閉じる．右は `Y` で開き `H` で閉じる．再度 `N` で試行を完了し，`Esc` で途中停止する．[キーボードを配線したフロー](dataflows/dual_xarm7_mujoco_keyboard_a.yml)

```sh
BIT_OUTPUT=runs/dora-keyboard uv run --no-sync dora run dataflows/dual_xarm7_mujoco_keyboard_a.yml
uv run --no-sync body-integration inspect runs/dora-keyboard
```

このdoraフローでは4面表示のシミュレータ画面は開かない．keyboard teleoperatorノードが1つの操作ウィンドウを開き，試行開始前は黒い待機画像と操作案内を表示する．`N` で試行を始めると，既定でZED Miniの仮想中央画像を表示し，次の撮影までその画像と撮影tickを示す．起動時の `BIT_KEYBOARD_CAMERA` で `head_left`，`head_right`，`head_center` を選べる．俯瞰と3視点を同時に見るには，前掲の `body-integration keyboard` を使う．

同じキー操作を繰り返して実装を比較するには，自動入力例を使う．[入力スクリプト](examples/workflow_keyboard_script_a.json)の `at` は試行内の制御tickで，押下・解放はその次の区間の移動に反映される．付属例は腕の移動と両グリッパーの閉操作を25 tickで再現する．liveキーボード入力の正準サンプルには受信hostで観測した到着時刻をsession clockへ写した値が入り，最初に消費したtick時刻へ量子化されない．[participant入力の到着時刻写像](docs/frames-and-clocks.md#participant入力の到着時刻写像)

```sh
BIT_OUTPUT=runs/dora-script uv run --no-sync dora run dataflows/examples/keyboard_a_scripted_mujoco.yml
uv run --no-sync body-integration inspect runs/dora-script
```

backendの `camera_frame` と `body_state` は制御ループを待たせずに独立したfeedbackノードへ配線できる．`dataflows/examples/feedback_screen_mock.yml` はheadlessのscreen feedbackノードを追加した最小例であり，提示条件の追加・削除をcontrollerやbackendへ戻り圧力を作らずに表す．実際のwindowを開く構成にするときは，このYAMLを複製して `--headless` を外し，cameraと宛先を調整する．

```sh
BIT_OUTPUT=runs/dora-feedback uv run --no-sync dora run dataflows/examples/feedback_screen_mock.yml
uv run --no-sync body-integration inspect runs/dora-feedback
```

合成入力の `mock.yml` と `dual_xarm7_mujoco.yml` は，既定で双腕の7試行を実行する．一つの条件で置換前後を比較するには，標準構成と置換例を同じ `BIT_EPISODE` で別々の保存先へ起動する．次の例ではA/Bの重みを等しく保ち，2回目はBの軌道だけを，3回目は融合で使う積分基準だけを変更する．

```sh
BIT_EPISODE=equal BIT_OUTPUT=runs/equal uv run --no-sync dora run dataflows/dual_xarm7_mujoco.yml
BIT_EPISODE=equal BIT_OUTPUT=runs/change-b uv run --no-sync dora run dataflows/dual_xarm7_mujoco_b_alternate.yml
BIT_EPISODE=equal BIT_OUTPUT=runs/change-fusion uv run --no-sync dora run dataflows/dual_xarm7_mujoco_fusion_replace.yml
```

### 記録入力のcanonical replay

確定したセッションを生入力の代わりに供給するには，`BIT_REPLAY_SESSION` に元セッション，`BIT_OUTPUT` に新しい保存先を指定する．`BIT_EPISODE` は元セッションの `selected_episodes` と同じ選択にする．再生ノードは記録されたtickの `time_ns` と `decision_ns`，操作者ごとの正準サンプルの `source_epoch`，`sequence`，`session_time_ns`，`available_time_ns`，姿勢を改変せずに供給し，試行境界と停止は記録済みのエピソード構造から決定的に注入する．壁時計の対話要求は使わず，従来どおりcontrollerの受領を待つ背圧だけで進める．

```sh
BIT_EPISODE=equal BIT_OUTPUT=runs/equal uv run --no-sync dora run dataflows/mock.yml
BIT_EPISODE=equal BIT_OUTPUT=runs/equal-replay BIT_REPLAY_SESSION=runs/equal \
  uv run --no-sync dora run dataflows/mock_replay.yml
uv run --no-sync body-integration inspect runs/equal-replay
```

MuJoCoでは `dataflows/dual_xarm7_mujoco_replay.yml` を使う．controllerを交換した閉ループ再実行は `dataflows/dual_xarm7_mujoco_replay_fusion_replace.yml` のように，同じ記録入力と再生制御を保ったまま `controller` だけを差し替える．結果の比較と解釈は研究用フォークで行う．再生セッションのmanifestの `replay_provenance` は，`BIT_REPLAY_SESSION` で宣言された再生元，送出ペーシング，時刻の意味，静的に識別できた差替えノード，初期状態の参照を残す．これは開始時の宣言であり，実行証拠ではない．実際のtrial制御と消費した各入力のsource session IDは終端 `workflow_shutdown` の `replay_evidence` で照合され，必要な役割が一致した場合だけ `canonical_input_replay` として確定する．`body-integration inspect` の `replay_of` はこの確定済みの再生元を示す．

## フォークで配線と座標変換を再現する

研究用フォークでYAMLを複製したりノードを追加したりすると，記録の `manifest.json` に実際に起動したノードIDと接続が残る．同じ名前のスクリプトに未コミットの変更があっても，保存したソースとSHA-256から実行時の内容を確認できる．保存対象には大きさと形式の制限がある．[フォークの再現手順と保存範囲](docs/fork-provenance.md)

入力設定には演算前に適用する校正姿勢 `mount`，移動量の倍率 `motion_scale`，軸規約 `basis` を指定できる．`basis: unity` は右・上・前から前・左・上への変換を位置と回転の両方に適用する．Unity EditorやHMDとの往復は実機器の段階で検証する．

入力機器の時計や取り付け姿勢が試行中に変わる場合は，取得時刻と到着時刻をセッション時計へ対応付け，制御を決めた時点で利用できた座標変換を選ぶ．元の時刻，時計対応の版と不確かさ，使用した校正版はログから確認できる．次の例では左腕の操作者Aだけを試行中に再校正する．[設定項目と時刻の規約](docs/frames-and-clocks.md)

```sh
uv run --no-sync body-integration demo --config configs/experiments/timed_frames.yaml --output runs/calibration
uv run --no-sync body-integration inspect runs/calibration
```

## 記録とデータ変換

保存した試行の完結性と構造は，`body-integration inspect` で表示を開かずに検査できる．出力は機械可読なJSONで，計画・記録された試行，tick数，指令結果，control fault，入力欠測，カメラ撮影の網羅，注釈数を含む．終了コードは，検証済みで構造上のerrorがない場合だけ0，中断・無効・部分的な記録，ハッシュ不一致，構造上のerrorでは1，検査を始められない場合は2である．[出力項目と終了コードの契約](docs/inspection.md)

```sh
uv run --no-sync body-integration inspect runs/keyboard-session
```

映像と状態・行動の時系列を目視するときは，後述のLeRobotDataset変換と標準のデータセット可視化手段を使う．閲覧専用のGUIは共通基盤に含めない．

研究用フォークで融合則を差し替えるときは，純粋計算ライブラリの `WeightedFusion` を参考に `Controller` 境界の実装を追加するか，再生データフローでcontrollerノードを交換する．開ループの反実仮想分析とセッション間の数値比較は研究用フォークで行う．

各セッションの `manifest.json` にコード・依存・モデルの識別情報，展開した設定，時計，初期状態を保存する．`records.jsonl` に元入力，対応付け後の入力，重み，基準姿勢，候補・制約後の目標，送信内容，制御前と物理ステップ後の観測を保存する．`status.json` で完結性とハッシュを照合する．中断・キュー超過・書込み失敗は，通常の再生と学習変換の対象から除く．

セッション形式v3では，各腕の `command_result.outcome` から受理・拒否・成否不明・未送信を判別できる．目標を受理した腕でも，実測が既定で30 mmまたは0.100 radを超えて目標から離れると，その腕を保持する．実験設定の `tracking` で許容誤差と観測の鮮度を変更できる．再準備には新鮮な実測を使い，最初の操作増分をゼロにする．[設定項目と回収ログの読み方](docs/control-lifecycle.md)

### 実験固有の項目を記録する

実験YAMLの `metadata` はセッション全体の値，`episodes[].metadata` は各試行の開始条件として保存する．どちらも任意のJSONオブジェクトで，実験ごとにキー，入れ子，配列を選べる．例えば二者融合の設定には次の項目を加えられる．

```yaml
metadata:
  protocol: {id: shared_reach, revision: 2}
episodes:
  - id: shared
    weights: {A: 0.5, B: 0.5}
    metadata:
      intended_view: {A: head_center, B: head_left}
```

`intended_view` はこの実験が定めた条件名である．実際に参加者の提示を変更したときは，提示側から宛先，視点，時刻を記録できる．次の例の `command_time_ns` はセッション時計上の提示指令時刻である．装置から表示確認が届けば，その時刻に別の注釈を追加する．

```python
writer.annotate(
    "shared",
    "presentation.requested",
    {"recipient": "A", "camera": "head_right"},
    time_ns=command_time_ns,
)
```

注釈には試行ID，名前，JSONオブジェクト，ナノ秒時刻，時計IDが残る．`clock_id` の既定値はセッション時計で，別時計の計測値には明示して指定する．独自の入力ノードも試行内で `type: annotation` のパケットを送れる．`run_session` は注釈を制御tickの間に記録する．canonical replayは制御入力とエピソード構造を対象とし，非同期注釈は再生しない．開始時に決まる値は `episode_start.metadata` に追加でき，同名のキーには開始パケットの値を採用する．終了時に決まる評定等は `episode_end.metadata` に記録できる．

これらを使った試行をLeRobotへ変換すると，`meta/research.json` にセッションのメタデータ，選択した試行の開始・終了メタデータ，元時計上の注釈，出力エピソード番号が残る．これにより学習用の行に選ばれなかった時点の注釈も参照できる．

### LeRobotへの変換

LeRobotDataset v3の変換器は独立したuv環境に置く．実測状態と送信済み行動を決定時刻で対応付け，変換元の試行・tickを追跡できる．手順と変換設定は[LeRobot変換器](tools/lerobot/)を参照．生成と公式ローダーによる読戻しはローカルで完結する．

最小例で作った `runs/first` は次のコマンドでそのまま変換できる．双腕MuJoCoのログには `tools/lerobot/dual_xarm7.json` を使う．

```sh
uv sync --project tools/lerobot --locked
uv run --project tools/lerobot --frozen --offline python tools/lerobot/convert.py \
  runs/first out/first-dataset --config tools/lerobot/minimal.json
```

双腕の3視点を10 HzのMP4にするには，MuJoCoの `demo` または `keyboard` に `--capture-every 10` を付けて記録する．doraでは `BIT_CAPTURE_EVERY=10` を指定する．各出力時刻で，指令の決定時に利用できた新鮮な画像と，実測状態・送信値を組にする．撮影間の制御tickを同じ試行に保ち，停止や実際の欠測でできた出力区間からも元の試行IDをたどれる．[3視点動画の変換設定](tools/lerobot/dual_xarm7_video.json)

## リポジトリ構成

```text
src/body_integration_toolkit/
  bodies/          # 身体構成，フレーム木，モデル・資産解決
  backends/        # sim/real/mock backend実装と共通サーバ
  teleoperators/   # keyboard，mocap，XR controllerのTeleoperator実装
  policies/        # LeRobotなどの参加者側Policy実装
  sources/         # scripted/replay source，mocap stream，participant_pose契約
  controllers/     # Controller契約，WeightedFusion，ノード実行器
  feedback/        # screen/hmd/hapticのFeedback実装とノード実行器
  workflow/        # doraメッセージ，整列，backend RPC，recorder，canonical replay
nodes/
  experiment.py            # 試行制御ノード
  replay_experiment.py     # 記録済み試行制御ノード
  align.py                 # 参加者入力の整列・リターゲティング
  recorder.py              # セッション記録ノード
  monitor.py               # 受動監視ノード
  mocap_source.py          # 共有mocapストリームノード
  teleop/                  # keyboard，mocap，xr_controller
  policies/                # lerobot
  sources/                 # scripted，replay
  controllers/             # weighted_fusion，weighted_fusion_measured
  backends/                # mock，sim/mujoco，real/xarm
  feedback/                # screen，hmd，haptic
configs/
  bodies/                  # 身体構成
  experiments/             # 実験，composition catalog
  models/                  # モデル束の識別情報
dataflows/                 # 公開dora YAML
examples/                  # 入力スクリプト，小手調べ，画像
scripts/                   # dataflow生成などの開発補助
tests/                     # 自動試験
tools/lerobot/             # LeRobotDataset変換器
docs/                      # 運用・契約・検証の記録
```

## 開発の進め方

一つの変更で，入力から観測または読戻しまで通る受入シナリオを一つ増やす．機器間で共有する契約を先に固定し，機器固有の判断は該当する構成に着手するときに行う．利用者の手順，既定動作，依存互換性，ログ形式が変わるPRでは，ルートの `CHANGELOG.md` の `Unreleased` に影響と移行方法を記載する．

### ローカル検証

型検査には `uv.lock` に固定した **ty 1.0.0** を使う．`uv run --frozen --no-sync ty --version` でCIと同じ版を確認できる．[Astralによるty 1.0のリリース告知](https://astral.sh/blog/ty-1.0)

```sh
uv sync --locked --all-extras
uv sync --locked --project tools/lerobot
bash scripts/check.sh
```

`scripts/check.sh` は両環境のロック，Ruff，型，首モデルと標準データフローの生成一致，本体と変換器のテストを順に検査する．GitHub Actionsでも同じスクリプトを使う．本体だけの実行は `uv run --frozen --no-sync python -m pytest` で行う．

変換器も同じtyで，PyTorch・LeRobotを固定した別環境を指定して検査する．公式ローダーの試験は変換器側の環境で実行する．

```sh
uv sync --project tools/lerobot --locked
uv run --frozen --no-sync ty check --project tools/lerobot --python tools/lerobot/.venv tools/lerobot
uv run --project tools/lerobot --frozen --offline python -m pytest -q tools/lerobot/tests
```

### フォークでノードを追加する例

融合の候補を別の指標で評価したい場合は，`experiments/trial_monitor.py` を作成し，`dataflows/mock.yml` を複製したYAMLの `nodes` に次の購読を追加する．各腕の試行名，tick，状態，制約後の目標を身体への送信前に取り出せる．

```yaml
  - id: trial-monitor
    path: ../experiments/trial_monitor.py
    inputs:
      candidate: controller/fusion_candidate
    outputs: []
```

```python
from dora import Node
from body_integration_toolkit.transport import decode_arrow_packet

for event in Node():
    if event["type"] == "INPUT":
        message = decode_arrow_packet(event["value"])
        decision = message["decision"]
        print(
            message["episode_id"],
            message["tick"],
            message["target_id"],
            decision["status"],
            decision["limited_target"],
            flush=True,
        )
```
