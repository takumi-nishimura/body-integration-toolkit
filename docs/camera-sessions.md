# カメラ付き複数試行セッション

この文書は，MuJoCoの頭部カメラ付きで複数試行を記録するときの設定，操作，時刻，試行境界を定める．対象は標準の `demo`，`keyboard`，doraの合成入力経路である．

## 撮影間隔

実験YAMLの最上位に `capture_every_ticks` を正の整数で書くと，各試行のローカルtick 0を含むN tickごとにRGBを保存する．省略すると定期撮影しない．これは時間間隔ではなくtick数である．二人参加者の標準設定では100Hz周期の20 tickごと，すなわち従来の40ms周期5tickと同じ200ms間隔を使う．

```yaml
capture_every_ticks: 5
```

CLIでは `--capture-every N` が設定値より優先される．

```sh
uv run --frozen --extra sim body-integration demo \
  --backend mujoco --config configs/experiments/dual_xarm7_demo.yaml \
  --capture-every 5 --output runs/dual-camera
```

doraでは環境変数 `BIT_CAPTURE_EVERY` を使う．ノード引数の3番目に整数を書いたデータフローでも同じ値を指定できる．

```sh
BIT_OUTPUT=runs/dora-camera BIT_CAPTURE_EVERY=5 \
  uv run --frozen --extra sim --extra dora dora run dataflows/dual_xarm7_mujoco.yml
```

カメラのない身体や `mock`  backendでは同じ記録経路を保ち，画像なしで完結する．直接操作の画面では，撮影にも同じGLコンテキストを使う．

## 画像の因果関係と名前

撮影は指令を計算・送信する前の物理状態から行う．MuJoCo backendはその瞬間の `MjData` を複写し，`head_left`，`head_right`，仮想中央 `head_center` の3視点を同じ状態から描画する．したがって3枚の間に物理時間のずれはない．

各tickレコードの `camera_frames` には，カメラID，`capture_id`，`frame_id`，時計ID，取得時刻，利用可能時刻，符号化，セッション内パスを保存する．`source_time_ns` は制御tickの論理時刻，`available_time_ns` はその指令判断時刻である．`head_image` は互換のため `head_center` を参照する．

PNGは `images/<試行のディレクトリ名>/<試行内tick>/<カメラID>.png` に保存する．ディレクトリ名に使う大文字・区切り文字・日本語はUTF-8の各バイトを小文字のpercent-encodingで表すため，大小を区別しない環境でも `A` と `a` を区別できる．符号化後に255バイトを超えた場合は `~` と元の試行IDのSHA-256を使う．記録内の試行IDと画像参照はそのままたどれる．

同期撮影では `host_capture_interval_ns` が描画に要したホスト時間を示す．

キーボード直接操作では，manifestの `camera_capture.rendering` が `asynchronous_snapshot` となる．`host_snapshot_interval_ns` は指令前の状態複製と投入，`host_render_interval_ns` は専用スレッドでの3視点の描画・読出しを示す．どちらもホスト単調時計の開始・終了時刻である．`available_time_ns` はシミュレーション上の状態に対応する論理時刻で，その時点で実時間のRGB処理が完了したことを保証しない．オンライン推論の遅延を再現する場合は描画完了時刻を使う．

画面は約30 Hzを目標に，描画中の更新を見送る．状態複製は画面と撮影で最大5個を共用する．撮影が追いつかず空きがない場合や画像生成に失敗した場合は記録を無効にする．撮影間隔を長くして負荷を下げられる．

## 試行境界の契約

- `tick` は各試行で0始まりである．
- `time_ns` と入力 `sequence` はセッション全体で単調増加し，試行境界で0へ戻らない．
- 身体の物理状態は既定では前の試行から継承する．`episode_start.initial_state` にその試行の制御前状態を保存する．最初の試行は manifest の `initial_state` と一致する．
- 物理初期状態の保存・復元や停止 lifecycle は身体backendの責務であり，この文書の撮影契約は状態を勝手に巻き戻さない．
- manifest の `trial_boundary` にこの契約を保存する．`selected_episodes` は計画列であり，完結した試行列ではない．

## キーボード複数試行

標準キーボードでは各試行の終了後，次試行は自動的には開始しない．画面の指示に従い，`N` で次試行を開始する．現在の試行を終えて次へ進むキーも `N` である．最後の試行では `N` がセッションの正常終了になる．`Esc` またはウィンドウを閉じる操作は，現在の試行と残りのセッションを終了する．

試行ごとに次の状態を新しく作る．

- キーボード姿勢の累積基準と押下状態
- 融合controller，指令ID，HOLDとrearm状態
- synthetic referenceの再生位置
- 試行の重みとmetadata
- 撮影カウンタのローカルtick

試行またぎに物理キーを押したままにしても，解放イベントや押下状態は新しい試行へ持ち越さない．`N` の後に改めて押す．最初の試行の公開操作は従来どおりであり，`P` の手動撮影，`Esc`，有限 `--ticks`，フォーカス喪失，stall時の再押下，混在referenceの `Enter` 操作を変えない．`--ticks` と `capture_every_ticks` は試行ごとの数である．

## 停止と完結性

`episode_end` は従来の `control_outcome` に加え，次を持つ．

- `trial_status`: `completed`，`stopped`，`not_started`
- `end_reason`: `tick_limit`，`input_end`，`operator_next`，`operator_finish`，`operator_stop`，`window_close`，または開始前停止を示す `*_before_start`
- `ticks`: 記録された制御tick数

最後の `session_end` は計画した全試行の状態を列挙する．`Esc` や close で開始されなかった後続試行は `not_started` であり，正常完了ではない．`status.json` の `complete` は記録バイトとハッシュの完結性を示し，全実験試行が完了した意味ではない．

canonical replayは記録された試行入力を同じ因果関係で身体へ供給する．停止した試行は記録済みの有効な範囲として扱い，未開始試行を再構成しない．シミュレーション再実行で物理状態を初期化する根拠は `episode_start.initial_state` と `trial_boundary` である．

## 再生時の画像

canonical replayは通常の身体パスを通るため，再生実験で `BIT_CAPTURE_EVERY` を指定すれば新しいbackendから定期撮影できる．元記録の手動撮影tickにだけ現れる疎なscheduleやPNG byteは複製しない．撮影画像を比較するときは，再生session側の `camera_frames` とPNGを使い，元sessionを上書きしない．

LeRobot変換は，因果的に有効な制御tickだけを出力する．未開始試行はデータセットエピソードを作らない．`conversion.json` の `session_end` に計画全試行の状態が残り，`meta/research.json` には開始・終了metadata，注釈，各試行outcomeが残る．

## 受入確認

通常の回帰試験は次で実行する．

```sh
uv run --frozen --extra sim pytest -q \
  tests/test_camera_capture.py tests/test_keyboard_session.py
```

実際のoffscreen GL，公式LeRobot変換，3本のMP4，公式loader，試行境界，因果的画像対応まで通す再現試験は opt-in である．

```sh
BIT_CAMERA_ACCEPTANCE=1 uv run --frozen --extra sim pytest -q tests/test_camera_acceptance.py
```

この試験は2試行を標準CLIで記録し，pinned converterと `LeRobotDataset` loaderを別プロセスで使う．出力の `source_rows.jsonl` から元試行，tick，画像取得tickを照合する．
