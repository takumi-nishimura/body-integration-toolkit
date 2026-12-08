"""Rebuild the four visual meshes from pinned Stereolabs source files."""

import argparse
import hashlib
import re
import struct
from pathlib import Path

import numpy as np

STL_SHA256 = "bf0193e6b2f36a348e1cbe3c19e18adc3e90e4b054f4fce47286482380cd149c"
SDK_SHA256 = "977c1714026ede5883c33cdaa51ef26a931a2b943dfba1cc05733b07d897e57d"
STL_FACET = np.dtype(
    [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
)
STL_HEADER = (
    b"Modified Stereolabs zedm.stl: split by material and centered; see README.md"
)
SDK_MATERIALS = {
    "housing": "darkTriangles",
    "trim": "alluminiumTriangles",
    "rings": "yellowTriangles",
    "lenses": "greyTriangles",
}


def checked_bytes(path: Path, sha256: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(
            f"Unexpected SHA-256 for {path}. See README.md for the pinned sources."
        )
    return data


def cpp_array(source: str, name: str, dtype) -> np.ndarray:
    match = re.search(rf"\b{name}\[\]\s*=\s*\{{([^}}]*)\}}", source)
    if match is None:
        raise ValueError(f"Missing ZED_M_model array: {name}")
    return np.fromstring(match.group(1), dtype=dtype, sep=",").reshape(-1, 3)


def material_labels(vertices: np.ndarray, sdk_header: str) -> np.ndarray:
    source = sdk_header.split("namespace ZED_M_model {")[1].split("struct ModelPart")[0]
    sdk_vertices = cpp_array(source, "vertices", np.float64)
    # SDK (right, up, back) to ROS (forward, left, up).
    sdk_vertices = sdk_vertices[:, [2, 0, 1]] * [-1, -1, 1]
    # The matching shapes have different origins. Register their bounds only
    # to look up materials. Keep all geometry from the ROS STL.
    points = vertices.reshape(-1, 3)
    sdk_vertices += (
        points.min(0) + points.max(0) - sdk_vertices.min(0) - sdk_vertices.max(0)
    ) / 2
    indices = [cpp_array(source, name, np.int32) - 1 for name in SDK_MATERIALS.values()]
    sdk_faces = sdk_vertices[np.concatenate(indices)]
    sdk_centers = sdk_faces.mean(axis=1)
    nearest = np.array(
        [
            np.linalg.norm(sdk_centers - center, axis=1).argmin()
            for center in vertices.mean(axis=1)
        ]
    )
    # Check that each match is unique and all three corners agree within 1 µm.
    corner_distances = np.linalg.norm(
        vertices[:, :, None, :] - sdk_faces[nearest][:, None, :, :], axis=-1
    )
    if (
        len(np.unique(nearest)) != len(vertices)
        or corner_distances.min(axis=2).max() > 1e-6
    ):
        raise ValueError("Could not match every ROS facet to a distinct SDK facet.")
    labels = np.repeat(list(SDK_MATERIALS), [len(group) for group in indices])
    return labels[nearest]


def rebuild(ros_stl: Path, sdk_header: Path, output_dir: Path) -> None:
    stl = checked_bytes(ros_stl, STL_SHA256)
    faces = np.frombuffer(stl, dtype=STL_FACET, offset=84).copy()
    vertices = faces["vertices"].astype(np.float64)
    labels = material_labels(vertices, checked_bytes(sdk_header, SDK_SHA256).decode())

    # The planar lens covers mark the axes in Y/Z. X=0 is the optical depth
    # from the ROS description, not the front surface of either lens.
    lens_points = vertices[labels == "lenses"].reshape(-1, 3)
    eyes = [lens_points[lens_points[:, 1] > 0], lens_points[lens_points[:, 1] < 0]]
    centers = np.array([(eye.min(0) + eye.max(0)) / 2 for eye in eyes])
    if abs(centers[0, 1] - centers[1, 1] - 0.063) > 1e-5:
        raise ValueError("The mesh lens spacing differs from the nominal 63 mm.")
    vertices[:, :, 1:] -= centers.mean(axis=0)[1:]
    faces["vertices"] = vertices

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in SDK_MATERIALS:
        part = faces[labels == name]
        data = (
            STL_HEADER.ljust(80, b"\0") + struct.pack("<I", len(part)) + part.tobytes()
        )
        (output_dir / f"{name}.stl").write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ros_stl", type=Path)
    parser.add_argument("sdk_header", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    rebuild(args.ros_stl, args.sdk_header, args.output_dir)
