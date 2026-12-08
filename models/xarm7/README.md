# xArm7 のモデル資産

同梱の `xarm7_nohand.xml`，`hand.xml`，`assets/*.stl`，`LICENSE` は，MuJoCo Menagerie の `ufactory_xarm7`，コミット `71f066ad0be9cd271f7ed58c030243ef157af9f4` から取得した未変更のファイルである．モデルの著作権は UFACTORY Inc. に帰属し，BSD-3-Clause が適用される．2 個の XML が読み込む 16 個のメッシュを含むため，通常の実行にはダウンロードが要らない．[公式モデルと来歴](https://github.com/google-deepmind/mujoco_menagerie/tree/71f066ad0be9cd271f7ed58c030243ef157af9f4/ufactory_xarm7)．

`hand.xml` は標準の関節式 UFACTORY xArm Gripper である．駆動関節・結節リンク・連動拘束・接触除外・アクチュエータを上流のまま保持し，実行時には `link7` 上のフランジへ，上流の完全モデル `xarm7.xml` と同じ位置ゼロ，`z` 軸回り 180° の取り付けで結合する．`xarm7.xml` 自体は実行に要らないため同梱しない．

リポジトリのルートで次を実行すると，同梱した 19 ファイルの SHA-256 を照合できる．

```sh
(cd models/xarm7 && shasum -a 256 -c SHA256SUMS)
```

固定版から再取得する場合は，次のコマンドをリポジトリのルートで実行する．新しい一時ディレクトリに必要なファイルだけを取得して検証する．

```sh
(
  set -eu
  manifest="$PWD/models/xarm7/SHA256SUMS"
  base=https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/71f066ad0be9cd271f7ed58c030243ef157af9f4/ufactory_xarm7
  dest=$(mktemp -d)
  cd "$dest"
  mkdir assets
  while read -r digest file; do
    curl --fail --silent --show-error --location --retry 2 --max-time 60 "$base/$file" -o "$file"
  done < "$manifest"
  shasum -a 256 -c "$manifest"
  pwd
)
```

## 肩への取り付けと初期姿勢

`MujocoBackend(arms, asset_dir)` の `asset_dir` に `models/xarm7` を渡す．各 `Arm.mount` は胴体座標での `link_base` の姿勢である．組み立て時に，上流 XML が単体展示用に置いた基部の高さ 0.12 m を取り除き，設定の取り付け変換を適用する．リンク間の変換，質量・慣性，衝突メッシュ，7 個の関節とアクチュエータは上流モデルから継承する．TCP はフランジ上の `attachment_site` である．例えば左腕の第 1 関節，アクチュエータ，対応する衝突形状，TCP は `left_arm/joint1`，`left_arm/act1`，`left_arm/link1_collision`，`left_arm/attachment_site` で参照できる．

胴体座標の $+x$ は前方，$+y$ は左，$+z$ は上である．モデルの基部から第 1 関節へ向かう局所 $+z$ 軸を胴体の外側へ向ける．次の配置は Python 3.12.11，MuJoCo 3.17.0 で確認した．

| 腕 | 肩位置 [m] | 取り付け回転 | 初期関節角，joint1 → joint7 [rad] | 初期 TCP [m] |
| --- | --- | --- | --- | --- |
| 左 | (0，0.148，1.243) | $R_x(-\pi/2)$ | (0.30，0.70，0，1.20，0，1.20，0) | (0.43636，0.21871，1.10802) |
| 右 | (0，−0.148，1.243) | $R_x(+\pi/2)$ | (−0.30，0.70，0，1.20，0，1.20，0) | (0.43636，−0.21871，1.10802) |

世界の重力は $(0,0,-9.81)$ m/s²，物理刻みは 2 ms である．`advance(dt_ns)` は端数を次回へ持ち越す．各腕の初期静止時に必要な最大関節トルクは左 22.65 N·m，右 22.93 N·m で，いずれも第 1 関節で生じた．この配置で初期接触は 0 件だった．

## 指令，観測，到達性

`send(arm_id, target)` は計測した関節角を初期値として，別の `MjData` 上で TCP の位置・姿勢に対する減衰最小二乗 IK を解く．関節範囲内で位置誤差 0.02 mm 以下，姿勢誤差 0.0001 rad 以下に収束した場合に，終端姿勢での接触と静止保持に必要なトルクを調べる．衝突判定の対象は各腕のメッシュと床で，胴体を示す支柱は表示用である．終端判定には他方の腕の現在の姿勢を使う．途中の軌道や，両腕が動くときの将来の接触は物理ステップで決まる．

固定版の `joint2` の範囲は [−2.059，2.0944]，`joint4` は [−0.19198，3.927]，`joint6` は [−1.69297，3.14159]，他の 4 関節は ±6.28319 rad である．位置サーボのトルク上限は関節順に (50，50，30，30，30，20，20) N·m である．目標角に静止重力トルクを実行時の比例ゲインで割った分を加え，このサーボへ渡す．`SendResult.command_space` は `joint_position_rad`，`sent_values` は実際に `ctrl` へ書いた 7 値である．`observe()` は物理ステップ後の `qpos` と TCP サイトの座標・回転から `BodyState` を返す．

MuJoCo バックエンドは組立て後に腕の閉ループ応答を調律する．joint1–2，joint3–5，joint6–7 の順に，比例ゲインは 6000，4000，3200 N·m/rad，サーボの速度ゲインは 166，112，92.6 N·m·s/rad，関節の粘性減衰は 32，20，13 N·m·s/rad である．全グループで（速度ゲイン＋粘性減衰）／比例ゲインを 33 ms とした．残留乾摩擦をゼロとする根拠は，UFACTORY が位置制御下のシムでコントローラによるクーロン摩擦補償をモデル化していることである．これらのゲインは実機の同定値ではなく，グリッパー付きの肩取付姿勢で整定とオーバーシュートを実測して選んだ．[UFACTORY の補償済み動力学モデル](https://github.com/xArm-Developer/ufactory_genesis/blob/main/CHANGELOG.md#0312--2026-12-04)．

`uv run --frozen --no-sync python scripts/measure_arm_step_response.py --sensitivity` で，前方 2 mm と 10 mm の応答を上流設定と比較できる．`--joints 1 2 3 4 5 6 7` ではシムの関節を個別に駆動し，TCP が回転軸上にある joint7 には指パッドの移動量を用いる．空間的逸脱は，各時刻の関節配置を始点と終点の線分へ射影し，同じ進行度で全衝突形状の外接箱の対応する隅の変位を比較する．

上流サーボでの参考計測では，初期姿勢から各腕に個別に前方 25 mm と胴体 $z$ 軸回り 4° を指令したとき，1 秒後の TCP 位置誤差は左 0.20 mm，右 0.16 mm，姿勢誤差は左 0.026°，右 0.009° だった．反対側は初期関節角を保持した．姿勢を固定した初期位置からの前方 150 mm は両腕で IK が収束し，前方 570 mm は両腕で反復上限に達した．リンク間距離の和による外側境界は肩から 1.08689 m である．境界内での到達性は姿勢・関節範囲・局所 IK の初期値に依存する．

拒否時には `accepted_target=None`，`sent_values=()` と理由を返し，直前に受理した指令を保持する．理由は未登録 ID の `unknown_target`，外側境界を超えた `outside_chain_reach`，IK の `ik_no_convergence`，終端姿勢での貫入を示す `ik_target_in_collision`，静止保持時の指令またはトルクが上限を超えた `gravity_compensation_limit` である．

## ビューアと検証

`open_viewer()` でネイティブビューアを開き，描画するタイミングで `sync_viewer(status_text=...)` を呼ぶ．戻り値と `viewer_is_open` はウィンドウが開いている間 `True` となる．表示専用のモデルと状態へ転写するため，表示同期や GUI 操作が実行中の物理状態を変更することはない．`close()` でウィンドウを閉じる．

- 肩に腕 ID を表示する．肩の水色の棒は基部の局所 $+z$ と平行で，球の付いた先端が外向きを示す．
- TCP の青い中心点と短い RGB 軸は物理計算したフランジに固定される．半透明の橙色の中心点と外側の RGB 軸は最後に受理した目標姿勢を示す．
- `status_text` に試行名，フレーム番号，左右の入力方向や重みを渡すと，その状態と同じフレームの左上に表示する．改行を使える．省略時には表示を消去する．

リポジトリのルートから次のコマンドで，描画なしの双腕試験を実行できる．

```sh
uv run --frozen --extra sim pytest -q tests/test_mujoco_backend.py
```

ネイティブ表示の試験では，左・右の順に前方 100 mm を指令し，フレーム番号とともに動きを表示して閉じる．macOS の受動ビューアには `mjpython` を使う．uv 管理の CPython を使う macOS では，次の起動方法で共有ライブラリを解決できる．[MuJoCo の受動ビューアの仕様](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer)．

```sh
py_lib=$(uv run --frozen --extra sim python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
uv run --frozen --extra sim env DYLD_FALLBACK_LIBRARY_PATH="$py_lib" XARM7_VIEWER_TEST=1 \
  .venv/bin/python .venv/bin/mjpython -m pytest -q tests/test_mujoco_backend.py -k native_viewer
```

Linux のデスクトップでは，同じ試験を通常の Python から選択できる．

```sh
XARM7_VIEWER_TEST=1 uv run --frozen --extra sim python -m pytest -q tests/test_mujoco_backend.py -k native_viewer
```
