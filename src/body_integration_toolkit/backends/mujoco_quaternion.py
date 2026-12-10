"""Small quaternion conversion helpers shared by MuJoCo backend hot paths."""

from __future__ import annotations

from typing import Any, cast

import mujoco
import numpy as np

mj = cast(Any, mujoco)


def quaternion_xyzw_from_matrix(matrix) -> tuple[float, float, float, float]:
    """Convert one proper rotation matrix to a canonical xyzw quaternion."""
    flat = np.ascontiguousarray(matrix, dtype=float).reshape(9)
    wxyz = np.empty(4, dtype=float)
    mj.mju_mat2Quat(wxyz, flat)
    xyzw = np.array((wxyz[1], wxyz[2], wxyz[3], wxyz[0]), dtype=float)
    pivot = int(np.argmax(np.abs(xyzw)))
    if xyzw[pivot] < 0.0:
        xyzw = -xyzw
    qx, qy, qz, qw = (float(value) for value in xyzw)
    return qx, qy, qz, qw
