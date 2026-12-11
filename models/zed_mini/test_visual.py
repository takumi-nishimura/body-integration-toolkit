from math import cos, radians, sin
from pathlib import Path

import numpy as np
import pytest

from body_integration_toolkit.bodies.fixed_neck_pose import (
    HEAD_CAMERA_POSITION,
    PITCH_DOWN_DEG,
)

mj = pytest.importorskip("mujoco")
ASSET = Path(__file__).resolve().with_name("visual.xml")


def test_attached_visual_matches_the_stereo_rig(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent = mj.MjSpec()
    position = np.array(HEAD_CAMERA_POSITION)
    pitch = radians(PITCH_DOWN_DEG)
    frame = parent.worldbody.add_frame(
        pos=position, quat=(cos(pitch / 2), 0, sin(pitch / 2), 0)
    )
    parent.attach(mj.MjSpec.from_file(str(ASSET)), prefix="zed_mini/", frame=frame)
    model = parent.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    assert (model.ngeom, model.nmeshface, model.ncam) == (4, 1510, 0)
    assert np.all(model.geom_group == 5) and not np.any(model.body_mass)
    assert not np.any(model.geom_contype) and not np.any(model.geom_conaffinity)
    rotation = np.array(
        [[cos(pitch), 0, sin(pitch)], [0, 1, 0], [-sin(pitch), 0, cos(pitch)]]
    )

    # MuJoCo centers mesh vertices internally. Recover their positions using
    # the compiled geom poses, then measure them in the specified rig frame.
    parts = {}
    for name in ("housing", "trim", "rings", "lenses"):
        geom = model.geom(f"zed_mini/{name}").id
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        verts = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        world = verts @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        parts[name] = (world - position) @ rotation

    size_mm = np.ptp(np.concatenate(list(parts.values())), axis=0) * 1000
    np.testing.assert_allclose(size_mm, [29.497, 125.200, 26.633], atol=0.001)
    lenses = parts["lenses"] * 1000
    for side in (1, -1):
        eye = lenses[lenses[:, 1] * side > 0]
        face_center = (eye.min(0) + eye.max(0)) / 2
        np.testing.assert_allclose(face_center, [20.3081, side * 31.5, 0], atol=0.002)
