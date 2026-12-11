"""Render physically consistent head-camera pitch candidates for visual review."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
from body_integration_toolkit.bodies.configuration import load_body
from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.backends.fixed_neck_generator import (
    flattened_neck_xml,
    solve_neck_pose,
)

# The MuJoCo wheel exports native bindings without Python type stubs.
mj = cast(Any, mujoco)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs" / "head_camera_pitch_review"
ANGLES = (38.0, 50.0, 54.0, 58.0)
CAMERAS = ("head_left", "head_center", "head_right")
WORKSPACE_POINTS = (
    (0.45, 0.0, 0.80),
    (0.38, 0.22, 0.84),
    (0.38, -0.22, 0.84),
    (0.40, 0.25, 0.85),
    (0.40, -0.25, 0.85),
    (0.50, 0.25, 0.80),
    (0.50, -0.25, 0.80),
)
POINT_COLORS = (
    (255, 70, 70),
    *(((70, 220, 255),) * 6),
)


def prepare_variant_assets(angle: float, root: Path) -> Path:
    """Create a lightweight model-bundle overlay for one regenerated neck."""
    variant = root / f"models_pitch_{angle:g}"
    if variant.exists():
        shutil.rmtree(variant)
    variant.mkdir(parents=True)
    for name in ("xarm7", "zed_mini"):
        (variant / name).symlink_to(ROOT / "models" / name, target_is_directory=True)
    shutil.copy2(ROOT / "models" / "aluminum_frame.xml", variant)
    lite6 = variant / "lite6"
    lite6.mkdir()
    (lite6 / "assets").symlink_to(
        ROOT / "models" / "lite6" / "assets", target_is_directory=True
    )
    solution = solve_neck_pose(angle)
    (lite6 / "neck_home.xml").write_text(flattened_neck_xml(solution), encoding="utf-8")
    return variant


def projected_points(calibration: dict, point: tuple[float, float, float]):
    """Project one torso point into every camera."""
    result = {}
    for camera in CAMERAS:
        info = calibration[camera]
        transform = np.array(info["T_torso_from_optical"])
        rotation, origin = transform[:3, :3], transform[:3, 3]
        x, y, z = rotation.T @ (np.array(point) - origin)
        intr = info["intrinsics"]
        result[camera] = (
            intr["cx"] + intr["fx"] * x / z,
            intr["cy"] + intr["fy"] * y / z,
            float(z),
        )
    return result


def annotate(image: np.ndarray, calibrations: dict, camera: str) -> Image.Image:
    """Overlay representative lower-workspace projections on one camera image."""
    output = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(output)
    width, height = output.size
    for point, color in zip(WORKSPACE_POINTS, POINT_COLORS, strict=True):
        u, v, _ = projected_points(calibrations, point)[camera]
        if 0 <= u < width and 0 <= v < height:
            draw.ellipse((u - 4, v - 4, u + 4, v + 4), outline=color, width=2)
    return output


def label(image: Image.Image, text: str) -> Image.Image:
    output = image.copy()
    draw = ImageDraw.Draw(output)
    draw.rectangle((0, 0, 128, 22), fill=(0, 0, 0))
    draw.text((5, 4), text, fill=(255, 255, 255))
    return output


def write_contact_sheets(
    rows: dict[float, dict[str, Image.Image]], output: Path
) -> None:
    """Write labeled stereo and overview contact sheets."""
    header = 28
    row_label = 74
    first = next(iter(next(iter(rows.values())).values()))
    cell_width, cell_height = first.size
    stereo = Image.new(
        "RGB",
        (row_label + 3 * cell_width, header + len(rows) * cell_height),
        (26, 26, 26),
    )
    draw = ImageDraw.Draw(stereo)
    for column, camera in enumerate(CAMERAS):
        draw.text(
            (row_label + column * cell_width + 8, 7), camera, fill=(255, 255, 255)
        )
    for row, angle in enumerate(rows):
        y = header + row * cell_height
        draw.text((8, y + 8), f"{angle:g} deg", fill=(255, 255, 255))
        for column, camera in enumerate(CAMERAS):
            stereo.paste(rows[angle][camera], (row_label + column * cell_width, y))
    stereo.save(output / "pitch_comparison_stereo.png")

    overview = Image.new("RGB", (2 * cell_width, 2 * cell_height), (26, 26, 26))
    for index, angle in enumerate(rows):
        overview.paste(
            rows[angle]["overview"],
            ((index % 2) * cell_width, (index // 2) * cell_height),
        )
    overview.save(output / "pitch_comparison_mount_overview.png")


def render_angle(angle: float, output: Path) -> dict:
    solution = solve_neck_pose(angle)
    assets = prepare_variant_assets(angle, output)
    body = load_body(ROOT / "configs" / "bodies" / "dual_xarm7.yaml")
    experiment = Experiment.load(
        ROOT / "configs" / "experiments" / "keyboard_dual.yaml"
    )
    assert experiment.head_camera is not None
    rig = replace(
        experiment.head_camera,
        position=solution.camera_position,
        pitch_down_deg=angle,
    )
    neck = replace(body.camera_mounts[0], initial_joints=solution.joints)
    backend = MujocoBackend(
        body.arms,
        assets,
        head_rig=rig,
        camera_mounts=(neck,),
        frame_model=body.frame_model,
        batch_safety_config=body.safety,
    )
    backend.connect()
    backend.prepare()
    backend.enable()
    try:
        for arm, lateral in (("left_arm", 0.22), ("right_arm", -0.22)):
            start = backend.observe()[arm].pose
            target = Pose((0.43, lateral, 0.86), start.quaternion_xyzw)
            result = backend.send(arm, target)
            if result.accepted_target != target:
                raise RuntimeError(f"{angle}: {arm} rejected the review pose")
        backend.advance(2_000_000_000)
        calibration = backend.head_camera_calibration()
        captures = backend.capture_head_rgb()
        images = {}
        for camera in CAMERAS:
            image = annotate(captures[camera], calibration, camera)
            image.save(output / f"pitch_{angle:g}_{camera}.png")
            images[camera] = label(image, f"{angle:g} deg {camera}")

        overview_camera = mj.MjvCamera()
        overview_camera.lookat[:] = rig.position
        overview_camera.distance = 0.38
        overview_camera.azimuth = 165
        overview_camera.elevation = -8
        options = mj.MjvOption()
        options.geomgroup[5] = 1
        with mj.Renderer(backend.model, height=rig.height, width=rig.width) as renderer:
            renderer.update_scene(
                backend.data, camera=overview_camera, scene_option=options
            )
            overview = Image.fromarray(renderer.render().copy())
        overview.save(output / f"pitch_{angle:g}_mount_overview.png")
        images["overview"] = label(overview, f"{angle:g} deg mount")
    finally:
        backend.close()

    projections = {
        camera: {
            str(point): projected_points(calibration, point)[camera]
            for point in WORKSPACE_POINTS
        }
        for camera in CAMERAS
    }
    return {
        "images": images,
        "solution": {
            "joints": solution.joints,
            "flange_base": solution.flange_base,
            "flange_axis": solution.flange_axis,
            "camera_position": solution.camera_position,
        },
        "projections": projections,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    summary = {}
    for angle in ANGLES:
        result = render_angle(angle, OUTPUT)
        rows[angle] = result["images"]
        summary[str(angle)] = {
            "solution": result["solution"],
            "projections": result["projections"],
        }
    write_contact_sheets(rows, OUTPUT)
    (OUTPUT / "projection_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
