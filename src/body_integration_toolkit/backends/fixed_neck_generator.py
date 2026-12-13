"""Derive and regenerate the fixed Lite 6 neck and coupled camera constants.

The configured downward pitch is the input. The script solves the planar Lite 6
pose that preserves the documented flange position while pointing the flange
axis along the camera view direction, then rewrites the flattened visual MJCF,
generated Python constants, and dependent YAML fields.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from math import cos, isclose, radians, sin
from pathlib import Path
from typing import Any, cast

import mujoco
import numpy as np
import yaml
from scipy.optimize import least_squares

# The MuJoCo wheel exports native bindings without Python type stubs.
mj = cast(Any, mujoco)

ROOT = Path(__file__).resolve().parents[3]
LITE6_XML = ROOT / "models" / "lite6" / "lite6.xml"
NECK_XML = ROOT / "models" / "lite6" / "neck_home.xml"
POSE_PY = ROOT / "src" / "body_integration_toolkit" / "bodies" / "fixed_neck_pose.py"
BODY_YAML = ROOT / "configs" / "bodies" / "physical_configurations.yaml"
FLANGE_TARGET_XZ = (0.2, 0.2)
NECK_BASE_HEIGHT_M = 1.346
BRACKET_OFFSET_M = 0.010
NUMBER_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_.])[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"
)
INTEGER_TOKEN = re.compile(r"[-+]?[0-9]+\Z")


def generated_output_matches(
    actual: str, expected: str, *, rtol: float = 1e-9, atol: float = 1e-12
) -> bool:
    """Compare generated text structurally while allowing solver roundoff."""
    actual_numbers = list(NUMBER_TOKEN.finditer(actual))
    expected_numbers = list(NUMBER_TOKEN.finditer(expected))
    if len(actual_numbers) != len(expected_numbers):
        return False
    actual_position = 0
    expected_position = 0
    for actual_number, expected_number in zip(
        actual_numbers, expected_numbers, strict=True
    ):
        if (
            actual[actual_position : actual_number.start()]
            != expected[expected_position : expected_number.start()]
        ):
            return False
        actual_token = actual_number.group()
        expected_token = expected_number.group()
        if INTEGER_TOKEN.fullmatch(actual_token) or INTEGER_TOKEN.fullmatch(
            expected_token
        ):
            if actual_token != expected_token:
                return False
        elif not isclose(
            float(actual_token),
            float(expected_token),
            rel_tol=rtol,
            abs_tol=atol,
        ):
            return False
        actual_position = actual_number.end()
        expected_position = expected_number.end()
    return actual[actual_position:] == expected[expected_position:]


@dataclass(frozen=True)
class NeckPoseSolution:
    pitch_down_deg: float
    joints: tuple[float, ...]
    flange_base: tuple[float, ...]
    flange_axis: tuple[float, ...]
    camera_position: tuple[float, ...]


def _forward(model: Any, joints: tuple[float, ...]):
    data = mj.MjData(model)
    data.qpos[:] = joints
    mj.mj_forward(model, data)
    return data


def solve_neck_pose(
    pitch_down_deg: float, lite6_xml: Path = LITE6_XML
) -> NeckPoseSolution:
    """Solve the documented planar fixed-neck pose for one downward pitch."""
    model = mj.MjModel.from_xml_path(str(lite6_xml))
    data = mj.MjData(model)
    site = model.site("attachment_site").id
    pitch = radians(pitch_down_deg)
    view = np.array((cos(pitch), 0.0, -sin(pitch)))

    def evaluate(planar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        joints = np.zeros(6)
        joints[[1, 2, 4]] = planar
        data.qpos[:] = joints
        mj.mj_forward(model, data)
        position = data.site_xpos[site].copy()
        axis = data.site_xmat[site].reshape(3, 3)[:, 2].copy()
        return position, axis

    def residual(planar: np.ndarray) -> np.ndarray:
        position, axis = evaluate(planar)
        # The upstream joint offsets make an exactly planar flange axis impossible.
        # Match the two position coordinates and the in-plane axis components; the
        # residual out-of-plane component is below 2e-6, or about 2 microradians.
        return np.array(
            (
                position[0] - FLANGE_TARGET_XZ[0],
                position[2] - FLANGE_TARGET_XZ[1],
                axis[0] - view[0],
                axis[2] - view[2],
            )
        )

    result = least_squares(
        residual,
        np.array((0.09, 0.30, -0.70)),
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
        max_nfev=10_000,
    )
    if not result.success or np.max(np.abs(residual(result.x))) > 2e-11:
        raise RuntimeError(f"Lite 6 neck solve did not converge: {result.message}")

    joints = np.zeros(6)
    joints[[1, 2, 4]] = result.x
    position, axis = evaluate(result.x)
    flange = tuple(float(v) for v in position)
    camera = (
        flange[0] + BRACKET_OFFSET_M * float(view[0]),
        flange[1],
        NECK_BASE_HEIGHT_M + flange[2] + BRACKET_OFFSET_M * float(view[2]),
    )
    # flange_base is expressed in the neck base frame, while camera_position is
    # expressed in the torso frame used by HeadCameraRig.
    return NeckPoseSolution(
        float(pitch_down_deg),
        tuple(float(v) for v in joints),
        flange,
        tuple(float(v) for v in axis),
        camera,
    )


def _number(value: float) -> str:
    return format(float(value), ".15g")


def _tuple(values: tuple[float, ...]) -> str:
    return (
        "("
        + ", ".join(_number(value) for value in values)
        + (",)" if len(values) == 1 else ")")
    )


def flattened_neck_xml(solution: NeckPoseSolution, lite6_xml: Path = LITE6_XML) -> str:
    """Flatten the upstream visual link poses at the solved joint positions."""
    upstream = mj.MjModel.from_xml_path(str(lite6_xml))
    data = _forward(upstream, solution.joints)
    lines = [
        '<mujoco model="lite6 fixed neck">',
        '  <compiler meshdir="assets/visual"/>',
        "",
        "  <custom>",
        f'    <numeric name="pitch_down_deg" size="1" data="{_number(solution.pitch_down_deg)}"/>',
        f'    <numeric name="joints" size="6" data="{" ".join(_number(v) for v in solution.joints)}"/>',
        f'    <numeric name="camera_position" size="3" data="{" ".join(_number(v) for v in solution.camera_position)}"/>',
        "  </custom>",
        "",
        "  <!-- Generated by scripts/generate_fixed_neck.py; do not edit poses manually.",
        f"       pitch_down_deg={_number(solution.pitch_down_deg)}",
        f"       joints={_tuple(solution.joints)} -->",
        "",
        "  <asset>",
        '    <material name="white" rgba="1 1 1 1"/>',
        '    <material name="silver" rgba=".753 .753 .753 1"/>',
        '    <mesh name="neck_link_base" file="link_base.stl"/>',
    ]
    lines.extend(
        f'    <mesh name="neck_link{i}" file="link{i}.stl"/>' for i in range(1, 7)
    )
    lines.extend(
        [
            "  </asset>",
            "",
            "  <default>",
            '    <default class="fixed_visual">',
            '      <geom type="mesh" group="2" contype="0" conaffinity="0" mass="0"/>',
            "    </default>",
            "  </default>",
            "",
            "  <worldbody>",
            '    <body name="neck_base" childclass="fixed_visual">',
            "      <!-- Link poses are the upstream lite6.xml camera-mount pose flattened into the base frame. -->",
        ]
    )

    def pose(body: int) -> tuple[np.ndarray, np.ndarray]:
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, data.xmat[body])
        return data.xpos[body], quat

    def numbers(values) -> str:
        return " ".join(_number(float(v)) for v in values)

    lines.append(
        '      <geom name="link_base_visual" mesh="neck_link_base" material="white"/>'
    )
    for index in range(1, 7):
        body = upstream.body(f"link{index}").id
        position, quat = pose(body)
        material = "silver" if index == 6 else "white"
        lines.append(
            f'      <geom name="link{index}_visual" mesh="neck_link{index}" material="{material}"'
            f' pos="{numbers(position)}" quat="{numbers(quat)}"/>'
        )
    site = upstream.site("attachment_site").id
    site_quat = np.empty(4)
    mj.mju_mat2Quat(site_quat, data.site_xmat[site])
    lines.extend(
        [
            f'      <site name="attachment_site" pos="{numbers(data.site_xpos[site])}" quat="{numbers(site_quat)}" group="4" size="0.001" rgba="0.5 0.5 0.5 0.3"/>',
            "    </body>",
            "  </worldbody>",
            "</mujoco>",
            "",
        ]
    )
    return "\n".join(lines)


def generated_constants_py(solution: NeckPoseSolution) -> str:
    flange_torso = (
        solution.flange_base[0],
        solution.flange_base[1],
        NECK_BASE_HEIGHT_M + solution.flange_base[2],
    )
    return f'''"""Generated constants for the fixed Lite 6 neck and ZED Mini bracket.

Regenerate with ``uv run --extra sim python scripts/generate_fixed_neck.py``.
Do not edit the numeric values manually; they are coupled to neck_home.xml and
the physical body configuration.
"""

PITCH_DOWN_DEG = {_number(solution.pitch_down_deg)}
LITE6_NECK_JOINTS = {_tuple(solution.joints)}
NECK_FLANGE_BASE_POSITION = {_tuple(solution.flange_base)}
NECK_FLANGE_TORSO_POSITION = {_tuple(flange_torso)}
NECK_FLANGE_AXIS = {_tuple(solution.flange_axis)}
HEAD_CAMERA_POSITION = {_tuple(solution.camera_position)}
BRACKET_OFFSET_M = {_number(BRACKET_OFFSET_M)}
NECK_BASE_HEIGHT_M = {_number(NECK_BASE_HEIGHT_M)}
'''


def update_body_yaml(text: str, solution: NeckPoseSolution) -> str:
    """Replace the dependent generated fields without reformatting the YAML."""
    joints_flow = (
        "{"
        + ", ".join(
            f"joint{index}: {_number(value)}"
            for index, value in enumerate(solution.joints, start=1)
        )
        + "}"
    )
    text, joint_count = re.subn(
        r"(?m)^(\s*initial_joints: )\{joint1: [^\n}]*joint6: [^,\n}]+\}$",
        lambda match: match.group(1) + joints_flow,
        text,
    )
    if joint_count != 1:
        raise ValueError(f"Expected one fixed-neck joint line, found {joint_count}")

    camera_flow = "[" + ", ".join(_number(v) for v in solution.camera_position) + "]"
    text, camera_count = re.subn(
        r"(?m)^(\s*position: )\[[^\n]+\](\n\s*pitch_down_deg: )[^\n]+",
        lambda match: (
            match.group(1)
            + camera_flow
            + match.group(2)
            + _number(solution.pitch_down_deg)
        ),
        text,
    )
    if camera_count != 1:
        raise ValueError(
            f"Expected one head-camera position/pitch pair, found {camera_count}"
        )
    return text


def configured_pitch(path: Path = BODY_YAML) -> float:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return float(
        data["physical_configurations"]["frame_neck_camera_left_xarm7"]["head_camera"][
            "pitch_down_deg"
        ]
    )


def render_outputs(pitch_down_deg: float) -> tuple[NeckPoseSolution, dict[Path, str]]:
    solution = solve_neck_pose(pitch_down_deg)
    return solution, {
        NECK_XML: flattened_neck_xml(solution),
        POSE_PY: generated_constants_py(solution),
        BODY_YAML: update_body_yaml(BODY_YAML.read_text(encoding="utf-8"), solution),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pitch-down-deg",
        type=float,
        help="Downward optical-axis pitch. Defaults to the current body YAML value.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only verify that the generated files are up to date.",
    )
    args = parser.parse_args()
    pitch = (
        args.pitch_down_deg if args.pitch_down_deg is not None else configured_pitch()
    )
    solution, outputs = render_outputs(pitch)
    changed = []
    for path, expected in outputs.items():
        actual = path.read_text(encoding="utf-8") if path.exists() else None
        if actual == expected:
            continue
        if (
            args.check
            and actual is not None
            and generated_output_matches(actual, expected)
        ):
            continue
        changed.append(path)
        if not args.check:
            path.write_text(expected, encoding="utf-8")
    if args.check and changed:
        names = ", ".join(str(path) for path in changed)
        raise SystemExit(f"Generated fixed-neck files are stale: {names}")
    print(
        "pitch_down_deg="
        + _number(solution.pitch_down_deg)
        + " joints="
        + _tuple(solution.joints)
        + " camera_position="
        + _tuple(solution.camera_position)
    )
    if changed:
        action = "would update" if args.check else "updated"
        print(action + ": " + ", ".join(str(path) for path in changed))


if __name__ == "__main__":
    main()
