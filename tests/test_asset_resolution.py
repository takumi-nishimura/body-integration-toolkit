import hashlib
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from body_integration_toolkit.bodies.configuration import load_body, read_yaml
from body_integration_toolkit.provenance import make_manifest
from body_integration_toolkit.recording import SessionWriter, read_session
from body_integration_toolkit.scenario import Experiment

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DUAL = ROOT / "configs/experiments/dual_xarm7_demo.yaml"
MINIMAL = ROOT / "configs/experiments/minimal.yaml"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_for(ex: Experiment, assets: Path = MODELS) -> dict:
    return make_manifest(
        ex,
        "mujoco",
        "direct",
        dict(ex.control_parameters),
        ex.episodes,
        assets,
        None,
        None,
    )


def test_standard_dual_manifest_records_the_resolved_neck_frame_and_arm_closure():
    manifest = manifest_for(Experiment.load(DUAL))
    assets = manifest["model_assets_sha256"]

    assert assets["aluminum_frame.xml"] == sha256(MODELS / "aluminum_frame.xml")
    assert assets["lite6/neck_home.xml"] == sha256(MODELS / "lite6/neck_home.xml")
    for link in ("link_base", *(f"link{i}" for i in range(1, 7))):
        name = f"lite6/assets/visual/{link}.stl"
        assert assets[name] == sha256(MODELS / name)
    assert assets["xarm7/xarm7_nohand.xml"] == sha256(MODELS / "xarm7/xarm7_nohand.xml")
    assert assets["xarm7/hand.xml"] == sha256(MODELS / "xarm7/hand.xml")
    assert len(assets) == 27
    assert "lite6/lite6.xml" not in assets
    assert not any("assets/collision" in name for name in assets)


def test_frame_hash_tracks_a_temporary_asset_copy(tmp_path):
    copied = tmp_path / "models"
    shutil.copytree(MODELS, copied)
    ex = Experiment.load(DUAL)
    before = manifest_for(ex, copied)
    frame = copied / "aluminum_frame.xml"
    frame.write_text(
        frame.read_text().replace('size="0.3 0.02 0.02"', 'size="0.31 0.02 0.02"', 1)
    )
    after = manifest_for(ex, copied)

    key = "aluminum_frame.xml"
    assert before["model_assets_sha256"][key] != after["model_assets_sha256"][key]
    assert before["model_assets_sha256"][key] == sha256(MODELS / key)
    assert after["model_assets_sha256"][key] == sha256(frame)
    changed = {
        name
        for name in before["model_assets_sha256"]
        if before["model_assets_sha256"][name] != after["model_assets_sha256"][name]
    }
    assert changed == {key}


def test_upright_body_does_not_require_neck_frame_or_gripper_assets():
    base = Experiment.load(MINIMAL)
    body_path = ROOT / "configs/bodies/upright_xarm7.yaml"
    upright = replace(
        base,
        body_config=read_yaml(body_path),
        body=load_body(body_path),
    )
    assets = manifest_for(upright)["model_assets_sha256"]

    assert "xarm7/xarm7_nohand.xml" in assets
    assert "xarm7/hand.xml" not in assets
    assert "aluminum_frame.xml" not in assets
    assert not any(name.startswith("lite6/") for name in assets)


def test_legacy_arm_directory_resolves_to_the_same_model_bundle():
    ex = Experiment.load(DUAL)
    bundled = manifest_for(ex, MODELS)
    legacy = manifest_for(ex, MODELS / "xarm7")

    assert legacy["model_assets_sha256"] == bundled["model_assets_sha256"]
    assert legacy["camera_assets_sha256"] == bundled["camera_assets_sha256"]


def test_mujoco_backend_accepts_the_preresolved_asset_closure():
    pytest.importorskip("mujoco")
    from body_integration_toolkit.bodies.assets import resolve_configured_body_assets
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend

    ex = Experiment.load(DUAL)
    resolved = resolve_configured_body_assets(MODELS, ex.body, ex.head_camera)
    backend = MujocoBackend(
        ex.body.arms,
        resolved,
        head_rig=ex.head_camera,
        camera_mounts=ex.body.camera_mounts,
        frame_model=ex.body.frame_model,
        batch_safety_config=ex.body.safety,
    )
    try:
        assert backend.body_assets is resolved
        assert backend.model.geom("frame/base_long_x_-1").name == "frame/base_long_x_-1"
        assert (
            backend.model.geom("neck/link_base_visual").name == "neck/link_base_visual"
        )
    finally:
        backend.close()


def test_schema2_manifest_with_legacy_asset_keys_remains_readable(tmp_path):
    legacy_manifest = {
        "schema_version": 2,
        "clock_id": "simulation_tick",
        "period_ns": 20_000_000,
        "arm_ids": ["left_arm"],
        "model_assets_sha256": {
            "xarm7_nohand.xml": "0" * 64,
            "assets/link1.stl": "1" * 64,
        },
        "camera_assets_sha256": {
            "visual.xml": "2" * 64,
            "housing.stl": "3" * 64,
        },
    }
    session = tmp_path / "legacy"
    with SessionWriter(session, legacy_manifest) as writer:
        writer.append({"type": "episode_start", "episode_id": "e1"})
        writer.append({"type": "episode_end", "episode_id": "e1"})

    manifest, records = read_session(session)
    assert manifest == legacy_manifest
    assert [record["type"] for record in records] == ["episode_start", "episode_end"]
