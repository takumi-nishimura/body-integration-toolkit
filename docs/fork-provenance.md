# doraフォークのprovenance

## セッションに残るもの

標準の双腕フローでは `recorder` が，起動時に `Node.dataflow_descriptor()` を読んで実際の配線を記録する．YAMLを別名で起動した場合やローカルノードを追加した場合も，その実行でdoraが解決した接続を確認できる．

`manifest.json` の `dataflow_provenance` は次を持つ．

- `descriptor`：doraが正規化した実行時descriptor．ノード数，`args`，入出力，再起動条件，CLIが適用した実行時の項目を含む．
- `descriptor_sha256`：`descriptor` をUTF-8 JSONとして，`sort_keys=True`，`separators=(",", ":")`，`ensure_ascii=False` で固定化したバイト列のSHA-256．
- `connections`：`target_node`，`target_input`，`source`，`source_node`，`source_output` に展開した接続．
- `node_sources`：ノードが宣言したローカルファイルごとの `declared_path`，解決基準 `resolution_base`，`resolved_path`，SHA-256，サイズ，封印ファイル `artifact`，Git情報．Git情報には `repository`，`repo_relative_path`，`commit`，`tracked`，`file_dirty`，`worktree_dirty` がある．
- `artifacts`：封印した相対ファイルとそのSHA-256・サイズ．
- `limitations`：バイナリ，超大きいファイル，動的依存など，内容を完全には保存できない範囲．

UTF-8テキストとして読める256 KiB以下のローカルノードソースは，`provenance/dora/<sha256>/<名前>` にバイト列のまま写される．合計上限は2 MiBで，同じ内容の重複は一度だけ保存する．`status.json` の `artifacts_sha256` はこれらのファイルを封印し，`body_integration_toolkit.recording.read_session()` は `manifest.json`，`records.jsonl`，画像と一緒に検証する．

相対パスは，doraがノードを起動したdescriptorのあるcwdで解決する．同じ `node.py` という名前でも，別cwdの別内容は別SHA-256と別artifactになる．Git未コミット，未追跡，Git外のファイルでも，テキスト本体はartifactから再取得できる．

## 環境変数と秘密

プロセス環境を一括収集しない．descriptor内の環境変数も既定では値を保存せず，`{"capture": "redacted", "length": <値の長さ>}` へ置き換える．例外的に `BIT_CONFIG`，`BIT_BACKEND_KIND`，`BIT_EPISODE`，`BIT_OUTPUT`，`BIT_REPLAY_SESSION`，`PYTHONPATH`，`VIRTUAL_ENV` だけは実行条件として値を残す．それ以外の値や秘密は，ハッシュへも変換せず残さない．`env_capture.redacted_keys` に置き換えた位置が列挙されるので，再実行に必要な値は利用者が別の安全な経路で供給する．

## dirty forkの再現手順

以下はローカル検証の手順であり，外部送信を行わない．

1．セッションを検証し，commit，ノードソース，接続を読む．

```sh
uv run --no-sync python - <<'PY' /path/to/session
import sys
from body_integration_toolkit.recording import read_session

manifest, _ = read_session(sys.argv[1])
provenance = manifest["dataflow_provenance"]
print("code commit:", manifest["code"]["commit"])
print("dataflow id:", provenance["dataflow_id"])
print("connections:")
for item in provenance["connections"]:
    print(" ", item["target_node"], item["target_input"], "<-", item["source"])
print("node sources:")
for item in provenance["node_sources"]:
    print(" ", item["node_id"], item["sha256"], item["artifact"])
    print("   repo:", item["git"]["repository"], item["git"]["repo_relative_path"])
PY
```

2．独立したcheckoutを `manifest["code"]["commit"]` に合わせ，`uv sync --frozen --all-extras` でロック済み依存を作る．commitが `null` の実行はGit外なので，この手順ではなくmanifestとartifactの内容だけを根拠にする．

3．下の例は一つのGitリポジトリから起動したノードを，新しいcheckoutの同じ相対位置へ復元する．同じファイルを複数ノードが使う場合は一度だけ写す．checkoutのファイルが記録時と異なる場合は，元ファイルを退避してから再実行する．複数のGitリポジトリを使った場合は，`node_sources[].git.repository` ごとに復元先を分ける．

```sh
uv run --no-sync python - <<'PY' /path/to/session /path/to/independent-checkout
from hashlib import sha256
import sys
from pathlib import Path
from body_integration_toolkit.recording import read_session, session_image_path

session = Path(sys.argv[1])
checkout = Path(sys.argv[2]).resolve()
manifest, _ = read_session(session)
for item in manifest["dataflow_provenance"]["node_sources"]:
    relative = item["git"].get("repo_relative_path")
    artifact = item.get("artifact")
    if not relative or not artifact:
        continue
    target = (checkout / relative).resolve()
    target.relative_to(checkout)
    data = session_image_path(session, artifact).read_bytes()
    if sha256(data).hexdigest() != item["sha256"]:
        raise SystemExit(f"source digest mismatch: {artifact}")
    if target.exists():
        if target.read_bytes() == data:
            continue
        raise SystemExit(f"move the differing file aside before restoring: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(data)
    print(target)
PY
```

4．Git外ノードは `repo_relative_path` を持たない．`declared_path` と `capture_cwd` を見て，再現先のdescriptorから同じ相対関係になる空いている場所へartifactを写す．例えば `declared_path` が `../../external/audit_monitor.py` で，`capture_cwd` が `<fork>/dataflows` なら，再現先でも `<fork>/dataflows` から同じ相対位置へ置くと接続とパスを保てる．

5．`descriptor` をYAMLへ写し，redacted環境変数だけを安全な値で補う．redaction objectをYAMLへ残したまま実行しない．値を保存してよい非秘密キーはmanifestへ残っている．

6．再現先で `BIT_OUTPUT` を新しいsessionへ向けて `uv run --no-sync dora run <再現したdescriptor>` を実行する．完了後，両方のsessionを `read_session()` で開き，新しいmanifestのノードID，接続，各 `sha256`，`status.json` の `artifacts_sha256` が元の証拠と一致することを確かめる．dirtyファイルを直した後も，元sessionのartifactは封印済みなので内容を再取得できる．

## 特定限界

- バイナリ，UTF-8以外のテキスト，256 KiBを超えるファイルはSHA-256とサイズだけを残し，内容は再取得できない．manifestの `capture` は `hash-only` になる．
- Pythonの動的import，実行時生成モジュール，ネイティブ依存，外部データファイルは，宣言されたnodeファイルから推論しない．必要なものはdataflow上の宣言済みファイルまたは別の封印対象として明示する．
- ローカルファイルを持たないhub，git，build，container image，共有ライブラリの解決結果は保存しない．descriptorに書かれた識別子は残るが，解決後の内容までは証明しない．
- symlinkは解決先の正規ファイルとして捕える．リンク名やリンク自体の再現は保証しない．
- 保存はノード起動時の読取りである．起動後に研究ノードを編集しても，その後の変更は実行中sessionへ遡って記録されない．
- ソースのファイル確認は記録ノードが動くホスト上で行う．複数PCに配置するときは，各ホストで実際に使ったソースの確認が別途必要になる．
- redacted環境変数は再現に必要でも値が残らない．これは秘密漏出を避ける意図的な限界である．
