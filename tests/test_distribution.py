import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from tarfile import open as open_tar
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
DUAL_BODY = "configs/bodies/dual_xarm7.yaml"
DUAL_EXPERIMENT = "configs/experiments/dual_xarm7_demo.yaml"


def run(cwd, *command, **overrides):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)
    result = subprocess.run(
        command,
        check=False,
        cwd=cwd,
        env={**env, **overrides},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.fixture(scope="module")
def distributions(tmp_path_factory):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("Building the distribution requires uv")
    directory = tmp_path_factory.mktemp("distribution")
    run(directory, uv, "build", "--offline", "--out-dir", directory, ROOT)
    (wheel,) = directory.glob("*.whl")
    (sdist,) = directory.glob("*.tar.gz")
    return uv, wheel, sdist


def test_distributions_include_original_model_notices(distributions):
    _, wheel_path, sdist_path = distributions
    licenses = [
        "LICENSE.md",
        "models/lite6/LICENSE",
        "models/xarm7/LICENSE",
        "models/zed_mini/LICENSE.ros2-description",
        "models/zed_mini/LICENSE.zed-sdk",
    ]
    notices = [
        *licenses,
        *(f"models/{model}/README.md" for model in ("lite6", "xarm7", "zed_mini")),
    ]
    wheel_prefix = f"body_integration_toolkit-{PROJECT['version']}.dist-info/"
    with ZipFile(wheel_path) as wheel, open_tar(sdist_path) as sdist:
        sdist_root = sdist_path.name.removesuffix(".tar.gz")
        for notice in notices:
            original = (ROOT / notice).read_bytes()
            member = sdist.extractfile(f"{sdist_root}/{notice}")
            assert member is not None
            assert member.read() == original
            if notice.startswith("models/"):
                assert wheel.read(f"body_integration_toolkit/{notice}") == original
            if notice in licenses:
                assert wheel.read(f"{wheel_prefix}licenses/{notice}") == original
        assert all(f"{sdist_root}/runs/" not in name for name in sdist.getnames())


def test_installed_wheel_runs_standard_dual_mujoco(distributions, tmp_path):
    pytest.importorskip("mujoco")
    uv, wheel, _ = distributions
    venv = tmp_path / ".venv"
    # Use the checkout's pinned dependencies in a separate environment.
    run(
        tmp_path,
        uv,
        "sync",
        "--project",
        ROOT,
        "--python",
        sys.executable,
        "--locked",
        "--offline",
        "--no-install-project",
        "--no-dev",
        "--extra",
        "sim",
        UV_PROJECT_ENVIRONMENT=str(venv),
    )
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    cli = scripts / ("body-integration.exe" if os.name == "nt" else "body-integration")
    run(
        tmp_path,
        uv,
        "pip",
        "install",
        "--offline",
        "--no-deps",
        "--python",
        python,
        wheel,
    )
    installed = Path(
        run(
            tmp_path,
            python,
            "-c",
            "import body_integration_toolkit; print(body_integration_toolkit.__file__)",
        ).strip()
    ).resolve()
    assert installed.is_relative_to(venv)

    body = json.loads(run(tmp_path, cli, "inspect-body", DUAL_BODY))
    assert {arm["id"] for arm in body["arms"]} == {"left_arm", "right_arm"}
    run(tmp_path, cli, "demo", "--output", "mock")
    assert json.loads(run(tmp_path, cli, "inspect", "mock"))["complete"]
    run(
        tmp_path,
        cli,
        "demo",
        "--backend",
        "mujoco",
        "--config",
        DUAL_EXPERIMENT,
        "--episode",
        "equal",
        "--output",
        "dual",
    )
    assert json.loads(run(tmp_path, cli, "inspect", "dual"))["complete"]
    manifest = json.loads((tmp_path / "dual" / "manifest.json").read_text())
    assert manifest["packages"]["body-integration-toolkit"] == PROJECT["version"]
    assert manifest["code"]["commit"] is None
    assert manifest["lock_sha256"] is None
    assert {
        "aluminum_frame.xml",
        "lite6/neck_home.xml",
        "xarm7/hand.xml",
        "xarm7/xarm7_nohand.xml",
    } <= manifest["model_assets_sha256"].keys()
    assert "housing.stl" in manifest["camera_assets_sha256"]
