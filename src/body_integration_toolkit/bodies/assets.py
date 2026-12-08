"""Resolve the exact model files selected by a body configuration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree

from .hand import XARM_GRIPPER_MODEL

if TYPE_CHECKING:
    from ..contracts import Arm, CameraMount
    from .configuration import Body
    from .head_camera import HeadCameraRig


@dataclass(frozen=True)
class XmlAsset:
    """One MJCF file and the external mesh files it references."""

    xml: Path
    meshes: tuple[Path, ...]

    @property
    def files(self) -> tuple[Path, ...]:
        return (self.xml, *self.meshes)


@dataclass(frozen=True)
class BodyAssets:
    """Resolved asset closure shared by scene assembly and provenance recording."""

    root: Path
    arm: XmlAsset
    gripper: XmlAsset | None
    camera_mounts: dict[str, XmlAsset]
    frame: XmlAsset | None
    camera_housing: XmlAsset | None

    @property
    def model_files(self) -> tuple[Path, ...]:
        assets = [self.arm]
        if self.gripper is not None:
            assets.append(self.gripper)
        assets.extend(self.camera_mounts[name] for name in sorted(self.camera_mounts))
        if self.frame is not None:
            assets.append(self.frame)
        return _unique_files(file for asset in assets for file in asset.files)

    @property
    def camera_files(self) -> tuple[Path, ...]:
        if self.camera_housing is None:
            return ()
        return self.camera_housing.files


def _unique_files(files) -> tuple[Path, ...]:
    return tuple(sorted(dict.fromkeys(files), key=lambda path: path.as_posix()))


def _mesh_directory(xml: Path, document: ElementTree.Element) -> Path:
    compiler = document.find("compiler")
    value = compiler.get("meshdir", "") if compiler is not None else ""
    meshdir = Path(value)
    if not value:
        return xml.parent
    return meshdir if meshdir.is_absolute() else xml.parent / meshdir


def _xml_asset(path: Path, description: str) -> XmlAsset:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")
    try:
        document = ElementTree.parse(path).getroot()
    except ElementTree.ParseError as exc:
        raise ValueError(f"Invalid MJCF XML in {path}: {exc}") from exc
    meshdir = _mesh_directory(path, document)
    meshes = []
    for element in document.iter("mesh"):
        filename = element.get("file")
        if not filename:
            continue
        mesh = (meshdir / filename).resolve()
        if not mesh.is_file():
            raise FileNotFoundError(f"Missing mesh referenced by {path}: {mesh}")
        meshes.append(mesh)
    return XmlAsset(path, tuple(dict.fromkeys(meshes)))


def _model_root_and_arm_dir(asset_root: Path) -> tuple[Path, Path]:
    supplied = asset_root.expanduser().resolve()
    if supplied.name == "xarm7" or (supplied / "xarm7_nohand.xml").is_file():
        return supplied.parent, supplied
    return supplied, supplied / "xarm7"


def resolve_body_assets(
    asset_root: Path,
    *,
    arms: Sequence[Arm],
    camera_mounts: Sequence[CameraMount] = (),
    frame_model: str | None = None,
    head_rig: HeadCameraRig | None = None,
) -> BodyAssets:
    """Resolve the supported model bundle for these body components.

    ``asset_root`` is the bundle root containing ``xarm7``, ``lite6``, optional
    camera housings, and the frame XML. A direct ``xarm7`` directory remains
    accepted as the legacy spelling; its parent is then used as the bundle root.
    """
    root, arm_dir = _model_root_and_arm_dir(asset_root)
    arm = _xml_asset(arm_dir / "xarm7_nohand.xml", "arm-only Menagerie model")

    selected_grippers = {
        arm_instance.gripper
        for arm_instance in arms
        if arm_instance.gripper is not None
    }
    gripper = None
    if selected_grippers:
        unsupported = selected_grippers - {XARM_GRIPPER_MODEL}
        if unsupported:
            raise ValueError(
                f"Unsupported xArm gripper model: {sorted(unsupported)[0]}"
            )
        gripper = _xml_asset(arm_dir / "hand.xml", "xArm gripper Menagerie model")

    mount_assets = {}
    for mount in camera_mounts:
        if mount.model_ref != "lite6":
            raise ValueError(f"Unsupported fixed camera mount model: {mount.model_ref}")
        if mount.model_ref not in mount_assets:
            mount_assets[mount.model_ref] = _xml_asset(
                root / "lite6" / "neck_home.xml", "fixed Lite 6 neck model"
            )

    frame = None
    if frame_model is not None:
        if frame_model != "aluminum_frame":
            raise ValueError(f"Unsupported frame model: {frame_model}")
        frame = _xml_asset(root / "aluminum_frame.xml", "aluminum frame model")

    housing = None
    if head_rig is not None:
        housing_xml = head_rig.housing_xml(root)
        if housing_xml is not None:
            housing = _xml_asset(housing_xml, "head camera model")

    return BodyAssets(root, arm, gripper, mount_assets, frame, housing)


def resolve_configured_body_assets(
    asset_root: Path, body: Body, head_rig: HeadCameraRig | None
) -> BodyAssets:
    """Resolve assets for a validated body and its effective camera override."""
    return resolve_body_assets(
        asset_root,
        arms=body.arms,
        camera_mounts=body.camera_mounts,
        frame_model=body.frame_model,
        head_rig=head_rig,
    )


def ensure_body_assets(
    assets: Path | BodyAssets, body: Body, head_rig: HeadCameraRig | None
) -> BodyAssets:
    """Keep an already resolved closure or derive it from the same body inputs."""
    if isinstance(assets, BodyAssets):
        return assets
    return resolve_configured_body_assets(assets, body, head_rig)
