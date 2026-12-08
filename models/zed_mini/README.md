# ZED Mini の外観モデル

Stereolabs の ROS 2 メッシュから，MuJoCo 用に筐体，金属部，レンズのリング，レンズ前面を取り出した．4 ファイル合計は 1,510 三角形，75,836 バイトである．各頂点の単位は m，原点は公称光学中心の中点，$+x$ は撮影方向，$+y$ はカメラ自身の左，$+z$ は上である．

## MuJoCo への取付

[visual.xml](visual.xml) は外観単体でコンパイルできる．既存の `scene` と頭部設定 `rig` には次のように取り付ける．`rig.position` は左右のピンホールの中点で，正の俯角 $\theta$ は $+y$ 軸周りの回転である．取付後の光軸は胴体座標で $(\cos\theta,0,-\sin\theta)$ となる．

```python
from math import cos, radians, sin
from pathlib import Path

import mujoco

pitch = radians(rig.pitch_down_deg)
mount = scene.worldbody.add_frame(
    pos=rig.position, quat=(cos(pitch / 2), 0, sin(pitch / 2), 0)
)
asset = Path("models/zed_mini/visual.xml").resolve()
scene.attach(mujoco.MjSpec.from_file(str(asset)), prefix="zed_mini/", frame=mount)
```

既に同じ位置・俯角を持つフレームがあれば，そのフレームに直接 attach する．本体の body 名は `zed_mini/optical_midpoint`，主要 geom は `zed_mini/housing` である．4 個の geom はすべて `group=5`，`contype=0`，`conaffinity=0`，`mass=0` を持つ．俯瞰で外観を描くときは `MjvOption.geomgroup[5]=1`，頭部カメラから撮影するときは `0` とする．カメラの光学中心は筐体内にあるため，後者でレンズや筐体による自己遮蔽を防ぐ．色は公式サンプルに従い，鏡面反射と光沢は部品を識別するための表示設定とした．

公称基線は 0.063 m で固定した．仮想カメラの基線を 0.064 m にした場合，左右のピンホールは製品の公称位置から各 0.5 mm 外側に来る．外観は実寸のまま使える．

リポジトリのルートから次で同梱物のハッシュと取付を検証できる．取付試験は別の作業ディレクトリからモデルを読み込み，38° の俯角でコンパイルした geom の世界座標から外寸と左右レンズの位置を復元する．MuJoCo 3.17.0 で確認した．

```sh
(cd models/zed_mini && shasum -a 256 -c SHA256SUMS)
uv run --frozen --extra sim pytest -q models/zed_mini/test_visual.py
```

## 配布元と利用条件

形状は Stereolabs の `zed_description` 0.2.0，コミット `22468247c1653d08a1e213809f3e9ce76291487d` に収録された `meshes/zedm.stl` を使用した．パッケージは URDF とメッシュを対象とし，Apache License 2.0 を明記している．第 4 条に従い，配布物に上流のライセンス全文と権利表示を保存し，各 STL のヘッダーと本書に変更を記した．座標定義の上流表記は `Copyright 2026 Stereolabs` である．[公式メッシュ](https://github.com/stereolabs/zed-ros2-description/blob/22468247c1653d08a1e213809f3e9ce76291487d/meshes/zedm.stl)・[パッケージ記述](https://github.com/stereolabs/zed-ros2-description/blob/22468247c1653d08a1e213809f3e9ce76291487d/package.xml)・[上流のライセンス全文](https://github.com/stereolabs/zed-ros2-description/blob/22468247c1653d08a1e213809f3e9ce76291487d/LICENSE)・[同梱原文](LICENSE.ros2-description)．

面の材料と RGB は公式 ZED SDK 表示サンプル 4.2.1，コミット `3472a79fc635a9cee048e9c3e960cc48348415f0` の `ZED_M_model` に従った．このサンプルには MIT License，`Copyright (c) 2021 Stereolabs` が適用される．再配布時は同梱の両ライセンスを添付する．[公式表示モデル](https://github.com/stereolabs/zed-sdk/blob/3472a79fc635a9cee048e9c3e960cc48348415f0/positional%20tracking/positional%20tracking/cpp/include/ZEDModel.hpp#L2769-L2788)・[上流の MIT License](https://github.com/stereolabs/zed-sdk/blob/3472a79fc635a9cee048e9c3e960cc48348415f0/LICENSE)・[同梱原文](LICENSE.zed-sdk)．

| ファイル | 面数 | 公式サンプルの RGB |
| --- | ---: | --- |
| `housing.stl`（筐体・鏡筒） | 1,268 | (0.07，0.07，0.07) |
| `trim.stl`（金属部） | 122 | (0.79，0.82，0.93) |
| `rings.stl`（左右の黄色リング） | 80 | (1，1，0) |
| `lenses.stl`（左右のレンズ前面） | 40 | (0.22，0.22，0.22) |

公式の ROS 表示は黒一色である．色分けの際は SDK 頂点を $(-z,-x,y)$ に回し，外接箱の中点を ROS メッシュに合わせて各面の重心を照合した．ROS の 1,510 面すべてが SDK の異なる面に対応し，対応する各頂点の最大距離は 0.00095 mm だった．出力には元の ROS の全三角形と法線を使い，面の材料別分割と後述の平行移動を施した．

## 寸法と光学中心

STL の形式には単位情報がない．公式 Xacro は `zedm.stl` を倍率指定なしで `camera_center` に置き，この機種の取付オフセットと底面の傾きを 0 としている．`camera_center` は取付基準 `camera_link` から $z=+0.01325$ m にある．その左右の光学中心は $x=z=0$，$y=\pm 0.0315$ m である．光学フレームの $+z$ は筐体の $+x$，画像の右は筐体の $-y$，画像の下は筐体の $-z$ に当たる．[ZED Mini のパラメータ](https://github.com/stereolabs/zed-ros2-description/blob/22468247c1653d08a1e213809f3e9ce76291487d/urdf/zed_macro.urdf.xacro#L39-L48)・[メッシュと取付基準](https://github.com/stereolabs/zed-ros2-description/blob/22468247c1653d08a1e213809f3e9ce76291487d/urdf/zed_macro.urdf.xacro#L190-L217)・[左右の光学フレーム](https://github.com/stereolabs/zed-ros2-description/blob/22468247c1653d08a1e213809f3e9ce76291487d/urdf/zed_macro.urdf.xacro#L239-L283)．

| 寸法 [mm] | 製品公称値 | 同梱メッシュの頂点から計測 | 差 [mm] |
| --- | ---: | ---: | ---: |
| 幅（$y$） | 124.5 | 125.200 | +0.700 |
| 奥行（$x$） | 30.5 | 29.497 | −1.003 |
| 高さ（$z$） | 26.5 | 26.633 | +0.133 |
| 左右レンズの中心間隔 | 63 | 62.997 | −0.003 |

外寸は全頂点の軸方向の最大値と最小値の差，レンズ位置は左右それぞれの円形前面の対向頂点の中点で求めた．上流の外観メッシュは等倍で使用し，製品公称寸法との差を表に残した．[ZED Mini の製品仕様・図面](https://docs.stereolabs.com/docs/products/cameras/zed/specifications)・[製品ページの基線長](https://www.stereolabs.com/store/products/zed-mini)．

上流 STL でのレンズ前面中心 $(x,y,z)$ は，左が $(20.3081,30.5275,-0.00475)$ mm，右が $(20.3081,-32.4695,-0.00475)$ mm である．同梱メッシュでは全頂点に $(0,+0.97096,+0.00475)$ mm を加え，実形状の光軸を左右対称にした．変換後の前面中心は $(20.3081, \pm 31.4985,0)$ mm，シミュレーション用の公称ピンホールは $(0,\pm 31.5,0)$ mm である．奥行の基準は URDF に従い，光学中心から前面までの距離を保った．これは設計上の配置で，個体別の工場校正値は含まない．

## 固定版からの再生成

| 照合対象 | SHA-256 |
| --- | --- |
| ROS の `meshes/zedm.stl` | `bf0193e6b2f36a348e1cbe3c19e18adc3e90e4b054f4fce47286482380cd149c` |
| ROS の `urdf/zed_macro.urdf.xacro` | `9f9eb8a9df16af7ae222bcbd36923ed9e5b5acd7b5b407fd4eca443f917fb941` |
| ROS の `package.xml` | `ab8218d56a353f25975dc8eb97fb0a7e89a15500599a1adbade6acef3e8ed4a3` |
| SDK 表示サンプルの `ZEDModel.hpp` | `977c1714026ede5883c33cdaa51ef26a931a2b943dfba1cc05733b07d897e57d` |

リポジトリのルートから次を実行すると，入力の SHA-256，面の対応，出力 STL のバイト一致を確認できる．

```sh
(
  set -eu
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  ros=https://raw.githubusercontent.com/stereolabs/zed-ros2-description/22468247c1653d08a1e213809f3e9ce76291487d
  sdk=https://raw.githubusercontent.com/stereolabs/zed-sdk/3472a79fc635a9cee048e9c3e960cc48348415f0
  curl -fsSL "$ros/meshes/zedm.stl" -o "$tmp/zedm.stl"
  curl -fsSL "$sdk/positional%20tracking/positional%20tracking/cpp/include/ZEDModel.hpp" -o "$tmp/ZEDModel.hpp"
  uv run --frozen python models/zed_mini/rebuild_meshes.py "$tmp/zedm.stl" "$tmp/ZEDModel.hpp" "$tmp/rebuilt"
  for part in housing trim rings lenses; do
    cmp "$tmp/rebuilt/$part.stl" "models/zed_mini/$part.stl"
  done
)
```
