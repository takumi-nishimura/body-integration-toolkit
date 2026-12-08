# xArm Gripper のシミュレーション操作

双腕の標準 MuJoCo 構成では，左右の `link7` フランジに UFACTORY xArm Gripper を取り付ける．モデルは MuJoCo Menagerie `ufactory_xarm7/hand.xml`，コミット `71f066ad0be9cd271f7ed58c030243ef157af9f4` の未変更ファイルで，メッシュと BSD-3-Clause ライセンスは [models/xarm7](../models/xarm7/README.md) に固定した．組立ては上流 `xarm7.xml` と同じくフランジ位置ゼロ，フランジ `z` 軸回り 180° である．`end_tool` 上の `attachment_site` を腕 TCP として使う既存規約は変えず，グリッパ先端へ TCP を移さない．腕の関節順と指令空間も `joint1` から `joint7` の 7 値のままである．

## キーボード操作

| 対象 | 開く | 閉じる |
| --- | --- | --- |
| 左ハンド | `R` | `F` |
| 右ハンド | `Y` | `H` |

腕の移動 `WASDQE`／`IJKLUO` と同時に使える．`Shift` は腕の回転だけを選び，ハンドキーの意味は変わらない．キーを押している間だけ，要求開度が既定 0.5 fraction/s の上限付き速度で連続に変わる．`R` と `F`，または `Y` と `H` を同時に押すと相殺される．開度は `[0, 1]` に制限され，`1` が開端，`0` が閉端である．解放，フォーカス喪失，入力停滞では現在値を保持し，遅れを追加分として再生しない．OS のキーリピートは速度を重ねない．アイドル状態でハンドキーだけを押しても試行を開始できる．

デスクトップ画面の下段には，日本語の簡単な操作説明を表示する．MuJoCo の内蔵 bitmap font は ASCII 専用なので，日本語部分は Pillow で RGB raster として描画し，window context内で `mjr_drawPixels` により重ねる．rasterは寸法と行高さごとにcacheされ，head cameraのsensor RGBには書き込まない．日本語 font がない環境では従来の ASCII 表示へ退く．

## 開度の単位と物理状態

入力・記録の `opening_fraction` は，`fraction_of_xarm_gripper_driver_travel` であり，`1_open_0_closed` の規約を持つ．上流アクチュエータ `fingers_actuator` の指令は `0` から `255` の count で，`opening_fraction` から `255 * (1 - opening_fraction)` へ写す．上流モデルでは駆動関節角 `0 rad` が開端，`0.85 rad` が閉端であり，パッド中心距離は約 92.924 mm から約 5.640 mm へ減る．

記録の `jaw_opening_m` は，左右の指パッドの向かい合う内側面どうしの幾何学的な隙間である．パッド中心距離 `pad_center_distance_m` から両側の厚さ計 4 mm を引く．開度 fraction はアクチュエータ行程の正規化であり，メートル単位の開口とは非線形に対応する．

各制御 tick の `hands[<腕ID>]` には次を保存する．

- `requested`：要求 `opening_fraction`，単位，規約，`open`／`close`／`hold` の意図，速度，キー，入力元
- `command_result`：受理・拒否，正規化指令値，実際に書いたアクチュエータ count，時刻，理由
- `observed_before`／`observed_after`：物理ステップ前後の開度 fraction，`jaw_opening_m`，パッド中心距離，左右駆動関節角
- `units`：各量の単位

`episode_start.initial_hands` と manifest の `initial_hands` にも初期物理状態が残る．`raw_inputs` にはキーボードからの絶対開度が残り，canonical replayは同じ入力列を MuJoCo または mock backend へ送り直す．旧セッションには `gripper` 構成がないため，従来どおり hand なしモデルとして再実行され，7 関節の state/action export も変わらない．

## 身体構成

腕ごとに次のように選ぶ．

```yaml
gripper: {model: ufactory_xarm_gripper}
```

省略または `enabled: false` の腕は従来の `xarm7_nohand.xml` だけで組み立てる．標準の `configs/bodies/dual_xarm7.yaml` では左右とも有効であり，`configs/bodies/left_xarm7.yaml` と `upright_xarm7.yaml` は hand なしのままである．モデル provenance は `configs/models/xarm7.yaml` の `gripper` 節に明示し，セッション manifest の `models` と `model_assets_sha256` に保存する．形式v3の `model_assets_sha256` は選択された腕・グリッパーのMJCFと参照メッシュだけをモデル束ルートからの相対名で記録するため，handなしの身体では `xarm7/hand.xml` とグリッパーメッシュを要求しない．

## 衝突の扱い

上流 `hand.xml` の接触除外，連結拘束，tendon，駆動関節範囲を変更しない．IK 終端の衝突判定では，同じグリッパ内部の bodies どうしの接触だけを指の閉込めや linkage の正当な接触として無視する．グリッパと腕リンク，他方の腕，床，環境との接触は従来どおり拒否理由になり得る．胴体支柱は表示用で衝突形状を持たない．

## 検証

少なくとも次を実行する．

```sh
uv run --frozen --extra sim pytest -q tests/test_xarm_gripper.py tests/test_keyboard_input.py tests/test_keyboard_session.py
```

`test_xarm_gripper.py` は固定 hash，フランジ取り付け，開閉方向，左右独立性，腕との同時運動，反対側ハンドの静止を実 MuJoCo で検査する．キーボード試験は押下・同時押し・相殺・限界・repeat・記録を検査する．実画像の描画確認は OpenGL が使える環境で `capture_head_rgb()` の画素差分を使う．
