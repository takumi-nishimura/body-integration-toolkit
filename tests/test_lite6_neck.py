from math import cos, radians, sin
from pathlib import Path

import numpy as np
import pytest

from body_integration_toolkit.bodies.fixed_neck_pose import (
    LITE6_NECK_JOINTS,
    NECK_FLANGE_BASE_POSITION,
    PITCH_DOWN_DEG,
)

mujoco = pytest.importorskip("mujoco")

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "models" / "lite6"
NECK_JOINTS = np.array(LITE6_NECK_JOINTS)


def test_fixed_neck_visuals_match_the_upstream_camera_mount_pose():
    upstream = mujoco.MjModel.from_xml_path(str(ASSETS / "lite6.xml"))
    moving = mujoco.MjData(upstream)
    moving.qpos[:] = NECK_JOINTS
    mujoco.mj_forward(upstream, moving)

    fixed = mujoco.MjModel.from_xml_path(str(ASSETS / "neck_home.xml"))
    assert (fixed.njnt, fixed.nq, fixed.nv, fixed.nu) == (0, 0, 0, 0)
    assert not np.any(fixed.body_mass)
    data = mujoco.MjData(fixed)
    mujoco.mj_forward(fixed, data)
    for link in ("link_base", *(f"link{i}" for i in range(1, 7))):
        body = upstream.body(link).id
        candidates = [
            geom
            for geom in range(upstream.ngeom)
            if upstream.geom_bodyid[geom] == body and not upstream.geom_contype[geom]
        ]
        assert len(candidates) == 1
        reference = candidates[0]
        geom = fixed.geom(f"{link}_visual").id
        np.testing.assert_allclose(
            data.geom_xpos[geom], moving.geom_xpos[reference], atol=2e-8
        )
        np.testing.assert_allclose(
            data.geom_xmat[geom], moving.geom_xmat[reference], atol=2e-7
        )
    np.testing.assert_allclose(
        data.site("attachment_site").xpos,
        moving.site("attachment_site").xpos,
        atol=2e-8,
    )


def test_camera_mount_pose_lowers_the_flange_and_is_parallel_to_the_view():
    upstream = mujoco.MjModel.from_xml_path(str(ASSETS / "lite6.xml"))
    data = mujoco.MjData(upstream)
    data.qpos[:] = NECK_JOINTS
    mujoco.mj_forward(upstream, data)

    site = upstream.site("attachment_site").id
    position = data.site_xpos[site]
    np.testing.assert_allclose(position, NECK_FLANGE_BASE_POSITION, atol=2e-8)
    pitch = radians(PITCH_DOWN_DEG)
    view_direction = np.array((cos(pitch), 0.0, -sin(pitch)))
    flange_axis = data.site_xmat[site].reshape(3, 3)[:, 2]
    assert float(flange_axis @ view_direction) == pytest.approx(1.0, abs=2e-8)
    assert position[2] + 1.346 == pytest.approx(1.546, abs=2e-8)


def test_generated_neck_pose_comparison_tolerates_solver_roundoff():
    from body_integration_toolkit.backends.fixed_neck_generator import (
        generated_output_matches,
    )

    expected = '<geom pos="0.2 1" quat="1 0 0 0"/>'
    equivalent = '<geom pos="0.20000000000005 1" quat="1 0 0 0"/>'
    different = '<geom pos="0.20000001 1" quat="1 0 0 0"/>'
    retyped_integer = '<geom pos="0.2 1.0" quat="1 0 0 0"/>'
    unicode_digits = '<geom pos="٠.٢ 1" quat="1 0 0 0"/>'
    assert generated_output_matches(equivalent, expected)
    assert not generated_output_matches(different, expected)
    assert not generated_output_matches(retyped_integer, expected)
    assert not generated_output_matches(unicode_digits, expected)
    assert not generated_output_matches('<geom pos="0.2 1"/>', expected)
    assert not generated_output_matches(
        '<numeric size="60e-1"/>', '<numeric size="6"/>'
    )


def test_generated_neck_pose_files_are_current():
    from body_integration_toolkit.backends.fixed_neck_generator import (
        BODY_YAML,
        NECK_XML,
        POSE_PY,
        configured_pitch,
        generated_output_matches,
        render_outputs,
    )

    _, outputs = render_outputs(configured_pitch())
    for path in (NECK_XML, POSE_PY, BODY_YAML):
        assert generated_output_matches(path.read_text(encoding="utf-8"), outputs[path])


def test_upstream_lite6_checksum_manifest_is_complete_and_matches():
    entries = {}
    for line in (ASSETS / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        entries[name] = digest
    expected = {
        "LICENSE",
        "CHANGELOG.md",
        "README.upstream.md",
        "lite6.xml",
        *(
            f"assets/visual/{link}.stl"
            for link in ("link_base", *(f"link{i}" for i in range(1, 7)))
        ),
        *(
            f"assets/collision/{link}.stl"
            for link in ("link_base", *(f"link{i}" for i in range(1, 7)))
        ),
    }
    assert set(entries) == expected
    import hashlib

    for name, digest in entries.items():
        assert hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() == digest
