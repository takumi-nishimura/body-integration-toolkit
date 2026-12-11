# Lite 6 のモデル資産

同梱の `lite6.xml`，`assets/visual/*.stl`，`assets/collision/*.stl`，`LICENSE` は，MuJoCo Menagerie の `ufactory_lite6`，コミット `71f066ad0be9cd271f7ed58c030243ef157af9f4` から取得した未変更のファイルである．モデルの著作権は UFACTORY Inc. に帰属し，BSD-3-Clause が適用される．[公式モデルと来歴](https://github.com/google-deepmind/mujoco_menagerie/tree/71f066ad0be9cd271f7ed58c030243ef157af9f4/ufactory_lite6)．

`CHANGELOG.md` と上流READMEの写し `README.upstream.md` も参照用に保持する．グリッパー付きXMLとグリッパーメッシュは現行の首用途に必要ないため同梱しない．

## 固定首モデル

`neck_home.xml` は，上流 `lite6.xml` のカメラマウント姿勢 `(0, 0.0726334804756792, 0.382975212123224, 0, -0.248167871635842, 0)` radを順運動学で基部座標へ展開し，7個の外観メッシュを1個の剛体へ配置した派生モデルである．関節，アクチュエータ，質量，衝突形状を持たない．現在の実験で首が操作対象ではなく，固定姿勢の支持物としてだけ使われるための表現である．`attachment_site` は同じ名義姿勢の先端位置・姿勢を示すサイトである．ファイル名は当初のhome姿勢に由来するが，現在の姿勢はhome keyframeではない．俯角を変えるときは `uv run --extra sim python scripts/generate_fixed_neck.py --pitch-down-deg <angle>` で再生成する．

ジオメトリはロボット外観と同じ `group=2` で，`contype=0`，`conaffinity=0`，`mass=0` である．利用者が首の写り込みを許可したため，外部描画と頭部カメラ撮影の両方で見える．ZED Mini筐体だけは自己遮蔽を避けるため従来どおり `group=5` である．動かせるLite 6が必要になった場合はこの固定モデルを流用せず，上流 `lite6.xml` を関節付きで構成へ結合する．

リポジトリのルートで次を実行すると，上流から取得したファイルのSHA-256を照合できる．`neck_home.xml` は派生ファイルなのでこの一覧には入れない．

```sh
(cd models/lite6 && shasum -a 256 -c SHA256SUMS)
```
