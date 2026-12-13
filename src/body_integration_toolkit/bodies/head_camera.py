"""Fixed head cameras in the simulator's world-aligned torso frame.

Torso XYZ point forward, left and up. The subject's head_left camera is
half a baseline towards +Y, head_right is half a baseline towards -Y, and
head_center is at the specified midpoint. The three optical axes are parallel.
Each MuJoCo camera looks along its local -Z, with +X right and +Y up. Its CV
optical frame uses +X right, +Y down and +Z forward. Image coordinates (u, v)
increase right and down, with (0, 0) at the center of the top-left pixel.
"""

from dataclasses import dataclass
from math import isclose, isfinite
from numbers import Integral, Real
from pathlib import Path

from .._resources import DEFAULT_MODELS
from .fixed_neck_pose import HEAD_CAMERA_POSITION, PITCH_DOWN_DEG

# MuJoCo hides this group by default. The external view enables it for the
# sensor casing, mounting hardware and control annotations.
OVERVIEW_GROUP = 5


@dataclass(frozen=True)
class HeadCameraRig:
    """Midpoint in torso metres, eye separation and shared perspective settings.

    Pitch is measured down from torso +X (0 degrees) towards -Z (90 degrees).
    The vertical field of view and the output width and height apply to all views.
    """

    position: tuple[float, float, float] = HEAD_CAMERA_POSITION
    baseline_m: float = 0.064
    pitch_down_deg: float = PITCH_DOWN_DEG
    fovy_deg: float = 70.0
    width: int = 320
    height: int = 240
    housing: str | None = None

    def __post_init__(self) -> None:
        if len(self.position) != 3:
            raise ValueError("Expected three torso coordinates in metres")
        geometry = (*self.position, self.baseline_m, self.pitch_down_deg, self.fovy_deg)
        if any(
            isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v)
            for v in geometry
        ):
            raise ValueError(
                "Camera pose, baseline and field of view must be finite numbers"
            )
        object.__setattr__(self, "position", tuple(float(v) for v in self.position))
        if self.baseline_m <= 0:
            raise ValueError("Expected a positive stereo baseline in metres")
        if self.housing not in {None, "zed_mini"}:
            raise ValueError(f"Unknown head camera housing: {self.housing}")
        if self.housing == "zed_mini" and not isclose(
            self.baseline_m, 0.063, rel_tol=0, abs_tol=1e-9
        ):
            raise ValueError("The ZED Mini optical centers are 0.063 m apart")
        if not 0 <= self.pitch_down_deg <= 90:
            raise ValueError("Head pitch must be between 0 and 90 degrees")
        if not 0 < self.fovy_deg < 180:
            raise ValueError(
                "Vertical field of view must be strictly between 0 and 180 degrees"
            )
        # MuJoCo stores camera and framebuffer dimensions as signed C integers.
        if any(
            isinstance(n, bool) or not isinstance(n, Integral) or not 0 < n < 2**31
            for n in (self.width, self.height)
        ):
            raise ValueError("Expected positive 32-bit integer image dimensions")

    def housing_xml(self, asset_root: Path) -> Path | None:
        if self.housing is None:
            return None
        # Prefer the selected model bundle. A direct xarm7 directory is the legacy
        # spelling, so also check its parent; standalone arm checkouts can still
        # use the camera distributed in the toolkit.
        relative = Path(self.housing) / "visual.xml"
        for base in (asset_root, asset_root.parent):
            bundled = base / relative
            if bundled.is_file():
                return bundled
        return DEFAULT_MODELS / relative
