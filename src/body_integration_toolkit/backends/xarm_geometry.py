"""Reusable gripper envelopes, collision pairs and conservative AABB bounds."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import atan2, inf, nextafter, sqrt
from threading import local
from typing import Any, cast

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from ..bodies.hand import XARM_GRIPPER_DRIVER_TRAVEL_RAD
from .xarm_model import XArmGripperIndices, XArmIndices, _subtree_bodies

# The MuJoCo wheel exports native bindings without Python type stubs.
mj = cast(Any, mujoco)


XARM_GRIPPER_ENVELOPE_SAMPLES = 33
# Operational per-geom allowance used by bounded_at_snapshot. Two interacting
# gripper geoms can therefore move the certified wall outward by at most 1.5 mm
# (20 mm to 21.5 mm), rather than by the full travel envelope. The live backend
# validates the same allowance on a free-space rollout; if that validation is
# unavailable or fails, certification falls back to full_travel_envelope.
XARM_BOUNDED_GRIPPER_DISPLACEMENT_BUDGET_M = 7.5e-4


def _collision_geom(model: mj.MjModel, geom: int) -> bool:
    return bool(model.geom_contype[geom] or model.geom_conaffinity[geom])


def _geom_name(model: mj.MjModel, geom: int) -> str:
    name = model.geom(geom).name
    if name:
        return name
    body = int(model.geom_bodyid[geom])
    return f"{model.body(body).name if body else 'world'}/geom{geom}"


@dataclass(frozen=True)
class _SafetyPair:
    geom1: int
    geom2: int
    arm1: str
    arm2: str | None
    kind: str


@dataclass(frozen=True)
class _PlanarSupport:
    """Exact O(log N) support function for a centrally symmetric 2D convex hull."""

    basis: tuple[tuple[float, float, float], tuple[float, float, float]]
    normal_angles: tuple[float, ...]
    pts_x: tuple[float, ...]
    pts_y: tuple[float, ...]
    slack_m: float

    def width_local(self, dx: float, dy: float, dz: float) -> float:
        b0, b1 = self.basis
        a = b0[0] * dx + b0[1] * dy + b0[2] * dz
        b = b1[0] * dx + b1[1] * dy + b1[2] * dz
        idx = bisect_left(self.normal_angles, atan2(b, a))
        return abs(self.pts_x[idx] * a + self.pts_y[idx] * b) + self.slack_m

    def world_basis(
        self, xmat_row: Sequence[float]
    ) -> tuple[float, float, float, float, float, float]:
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = xmat_row
        (b00, b01, b02), (b10, b11, b12) = self.basis
        return (
            r00 * b00 + r01 * b01 + r02 * b02,
            r10 * b00 + r11 * b01 + r12 * b02,
            r20 * b00 + r21 * b01 + r22 * b02,
            r00 * b10 + r01 * b11 + r02 * b12,
            r10 * b10 + r11 * b11 + r12 * b12,
            r20 * b10 + r21 * b11 + r22 * b12,
        )

    def width_world_basis(
        self,
        wb: tuple[float, float, float, float, float, float],
        dx: float,
        dy: float,
        dz: float,
    ) -> float:
        a = wb[0] * dx + wb[1] * dy + wb[2] * dz
        b = wb[3] * dx + wb[4] * dy + wb[5] * dz
        idx = bisect_left(self.normal_angles, atan2(b, a))
        return abs(self.pts_x[idx] * a + self.pts_y[idx] * b) + self.slack_m


def _build_planar_support(
    hull_2d: np.ndarray, basis: np.ndarray, slack_m: float
) -> _PlanarSupport | None:
    """Build an exact angular-bisect support table for a symmetric 2D convex hull."""
    if len(hull_2d) < 4:
        return None
    pts = np.asarray(hull_2d, dtype=float)
    nxt = np.roll(pts, -1, axis=0)
    signed_area = 0.5 * float(np.sum(pts[:, 0] * nxt[:, 1] - nxt[:, 0] * pts[:, 1]))
    if signed_area < 0.0:
        pts = pts[::-1]
        nxt = np.roll(pts, -1, axis=0)
    elif signed_area <= 1e-18:
        return None
    # Collapse consecutive near-duplicate vertices emitted by Qhull, folding any
    # collapsed edge length into slack so the support bound stays conservative.
    edge_lens = np.hypot(nxt[:, 0] - pts[:, 0], nxt[:, 1] - pts[:, 1])
    keep = edge_lens > 1e-14
    dedup_slack = 0.0
    if not np.all(keep):
        if int(np.sum(keep)) < 4:
            return None
        dedup_slack = float(np.sum(edge_lens[~keep]))
        pts = pts[keep]
        nxt = np.roll(pts, -1, axis=0)
    count = len(pts)
    if count < 4 or count % 2 != 0:
        return None
    half = count // 2
    if not np.allclose(pts[:half], -pts[half:], rtol=0.0, atol=1e-12):
        return None
    # Absolute support may come from the opposite vertex of a nearly symmetric hull.
    symmetry_slack = float(np.linalg.norm(pts[:half] + pts[half:], axis=1).max())
    edges = nxt - pts
    if np.any(np.hypot(edges[:, 0], edges[:, 1]) <= 1e-15):
        return None
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    angles = np.arctan2(normals[:, 1], normals[:, 0])
    start = int(np.argmin(angles))
    pts_rot = np.roll(pts, -start, axis=0)
    angles_rot = np.roll(angles, -start)
    if np.any(np.diff(angles_rot) < 0.0):
        return None
    b0 = (float(basis[0, 0]), float(basis[0, 1]), float(basis[0, 2]))
    b1 = (float(basis[1, 0]), float(basis[1, 1]), float(basis[1, 2]))
    pts_x = tuple(float(v) for v in pts_rot[:, 0]) + (float(pts_rot[0, 0]),)
    pts_y = tuple(float(v) for v in pts_rot[:, 1]) + (float(pts_rot[0, 1]),)
    return _PlanarSupport(
        basis=(b0, b1),
        normal_angles=tuple(float(v) for v in angles_rot),
        pts_x=pts_x,
        pts_y=pts_y,
        slack_m=float(slack_m + dedup_slack + symmetry_slack),
    )


@dataclass(frozen=True)
class _GripperEnvelope:
    trajectories: np.ndarray
    slack_m: float
    base_body: int
    scalar_bound_m: float
    hull_vectors: np.ndarray | None = None
    hull_slack_m: float | None = None
    planar_support: _PlanarSupport | None = None

    def width(self, direction_local: np.ndarray) -> float:
        if self.planar_support is not None:
            return self.planar_support.width_local(
                float(direction_local[0]),
                float(direction_local[1]),
                float(direction_local[2]),
            )
        if self.hull_vectors is not None:
            slack = self.slack_m if self.hull_slack_m is None else self.hull_slack_m
            if len(self.hull_vectors) == 0:
                return slack
            return float(np.abs(self.hull_vectors @ direction_local).max()) + slack
        projections = self.trajectories @ direction_local
        width = float(np.max(np.max(projections, axis=0) - np.min(projections, axis=0)))
        return width + self.slack_m


def _build_envelope_hull(
    trajectory: np.ndarray, slack: float
) -> tuple[np.ndarray | None, float | None, _PlanarSupport | None]:
    """Compute exact extreme vectors of pairwise per-vertex displacements.

    For any direction ``d``, ``max_v (max_s T[s,v].d - min_s T[s,v].d)`` equals
    ``max_{v, i>j} |(T[i,v] - T[j,v]).d|``, which is attained at the convex-hull
    vertices of the centrally symmetric difference set. When motion is lower-rank
    (e.g., a planar four-bar linkage), the out-of-subspace residual is added to
    ``slack`` so the reduced representation remains formally conservative.
    """
    sample_count = trajectory.shape[0]
    if sample_count < 2 or trajectory.shape[1] == 0:
        return np.empty((0, 3), dtype=float), slack, None
    centered = (trajectory - trajectory[0:1]).reshape(-1, 3)
    evals, evecs = np.linalg.eigh(centered.T @ centered)
    evals = np.maximum(evals[::-1], 0.0)
    vt = evecs[:, ::-1].T
    max_sval = sqrt(float(evals[0]))
    if max_sval <= 1e-12:
        return np.empty((0, 3), dtype=float), slack + 2.0 * max_sval, None
    tol = 1e-12 * max(max_sval, 1.0)
    rank = int(np.sum(np.sqrt(evals) > tol))
    idx_i, idx_j = np.triu_indices(sample_count, k=1)
    try:
        if rank == 1:
            proj1 = trajectory @ vt[0]
            span1 = float(np.max(proj1.max(axis=0) - proj1.min(axis=0)))
            diffs_orth = ((trajectory[idx_i] - trajectory[idx_j]) @ vt[1:].T).reshape(
                -1, 2
            )
            out_of_subspace = (
                float(np.linalg.norm(diffs_orth, axis=1).max())
                if len(diffs_orth)
                else 0.0
            )
            return (
                np.ascontiguousarray((span1 * vt[0])[None, :], dtype=float),
                slack + out_of_subspace,
                None,
            )
        if rank == 2:
            proj_plane = trajectory @ vt[:2].T
            diffs2 = (proj_plane[idx_i] - proj_plane[idx_j]).reshape(-1, 2)
            scale = np.maximum(np.max(np.abs(diffs2), axis=0), 1e-12)
            normed = diffs2 / scale
            x = normed[:, 0]
            y = normed[:, 1]
            d1 = x + y
            d2 = x - y
            seed_indices = [
                int(np.argmax(x)),
                int(np.argmin(x)),
                int(np.argmax(y)),
                int(np.argmin(y)),
                int(np.argmax(d1)),
                int(np.argmin(d1)),
                int(np.argmax(d2)),
                int(np.argmin(d2)),
            ]
            seed = np.vstack((normed[seed_indices], -normed[seed_indices]))
            seed_hull = ConvexHull(seed)
            # ConvexHull equations have unit outward normals: A @ p + b <= 0,
            # so any point strictly inside the inscribed circle is interior.
            inscribed = float(np.min(-seed_hull.equations[:, 2])) - 1e-12
            if inscribed > 0.0:
                keep = (x * x + y * y) >= inscribed * inscribed
                candidates = np.vstack(
                    (seed[seed_hull.vertices], normed[keep], -normed[keep])
                )
            else:
                candidates = np.vstack((normed, -normed))
            full_hull = ConvexHull(candidates)
            hull_2d = np.ascontiguousarray(
                candidates[full_hull.vertices] * scale, dtype=float
            )
            hull_vectors = np.ascontiguousarray(hull_2d @ vt[:2], dtype=float)
            proj_normal = trajectory @ vt[2]
            out_of_plane = float(
                np.max(proj_normal.max(axis=0) - proj_normal.min(axis=0))
            )
            total_slack = slack + out_of_plane
            planar = _build_planar_support(hull_2d, vt[:2], total_slack)
            return hull_vectors, total_slack, planar
        diffs3 = (trajectory[idx_i] - trajectory[idx_j]).reshape(-1, 3)
        sym3 = np.vstack((diffs3, -diffs3))
        full_hull = ConvexHull(sym3)
        return (
            np.ascontiguousarray(sym3[full_hull.vertices], dtype=float),
            slack,
            None,
        )
    except (QhullError, ValueError):
        # Degenerate trajectory falls back to exact projection over all samples.
        return None, None, None


def _descendant(model: mj.MjModel, body: int, root: int) -> bool:
    current = int(body)
    while current:
        if current == root:
            return True
        current = int(model.body_parentid[current])
    return False


def measured_gripper_bound_m(model: mj.MjModel, geom: int) -> float | None:
    """Twice the measured free-space surface displacement, rounded upward."""
    name = model.geom(geom).name
    body = model.body(model.geom_bodyid[geom]).name
    if name.endswith("_finger_pad_1"):
        return 9.74e-6
    if name.endswith("_finger_pad_2"):
        return 11.79e-6
    if body.endswith("_inner_knuckle"):
        return 1.91e-6
    if body.endswith("_outer_knuckle"):
        return 7.20e-6
    return None


def bounded_gripper_displacement_budget_m(model: mj.MjModel, geom: int) -> float | None:
    """Return the per-geom allowance shared by rollout validation and certificates.

    The measured micrometre-scale creep values identify the moving gripper geoms
    covered by the free-space measurements. They are far too small to represent
    ordinary rigid-body-induced finger motion during arm travel, so the bounded
    model uses a larger explicit operational allowance. This is sound because
    the backend must validate that same allowance on every candidate rollout;
    otherwise it does not use bounded_at_snapshot.
    """
    if measured_gripper_bound_m(model, geom) is None:
        return None
    return XARM_BOUNDED_GRIPPER_DISPLACEMENT_BUDGET_M


def _joint_lever_bound(model: mj.MjModel, joint: int, geom: int) -> float:
    joint_body = int(model.jnt_bodyid[joint])
    geom_body = int(model.geom_bodyid[geom])
    if geom_body != joint_body and not _descendant(model, geom_body, joint_body):
        return 0.0
    chain = []
    current = geom_body
    while current and current != joint_body:
        chain.append(current)
        current = int(model.body_parentid[current])
    if current != joint_body:
        return 0.0
    radius = float(np.linalg.norm(model.geom_pos[geom]) + model.geom_rbound[geom])
    radius += sum(float(np.linalg.norm(model.body_pos[body])) for body in chain)
    return radius


def _geom_local_points(model: mj.MjModel, geom: int) -> np.ndarray:
    if int(model.geom_type[geom]) == int(mj.mjtGeom.mjGEOM_MESH):
        mesh = int(model.geom_dataid[geom])
        start = int(model.mesh_vertadr[mesh])
        count = int(model.mesh_vertnum[mesh])
        vertices = np.asarray(model.mesh_vert[start : start + count], dtype=float)
        if len(vertices) > 128:
            try:
                vertices = vertices[ConvexHull(vertices).vertices]
            except Exception:  # noqa: BLE001, S110
                # A degenerate mesh is still bounded conservatively by all vertices.
                pass
        return np.asarray(vertices, dtype=float)
    center = np.asarray(model.geom_aabb[geom, :3], dtype=float)
    half = np.asarray(model.geom_aabb[geom, 3:], dtype=float)
    signs = np.array(np.meshgrid(*((-1.0, 1.0),) * 3)).T.reshape(-1, 3)
    return center + signs * half


class _SafetyModelGeometry:
    """Precomputed kinematic bounds, collision pairs and gripper envelopes."""

    def __init__(
        self,
        model: mj.MjModel,
        source: mj.MjData,
        arms: Mapping[str, XArmIndices],
        grippers: Mapping[str, XArmGripperIndices],
    ) -> None:
        # Only scratch storage is shared across batches. Never cache poses here.
        self._fk_storage = local()
        self.arm_bodies = {
            arm_id: _subtree_bodies(model, binding.base)
            for arm_id, binding in arms.items()
        }
        self.geom_arms: dict[int, str] = {}
        arm_geoms: dict[str, list[int]] = {}
        for arm_id, bodies in self.arm_bodies.items():
            geoms = [
                geom
                for geom in range(model.ngeom)
                if int(model.geom_bodyid[geom]) in bodies
                and _collision_geom(model, geom)
            ]
            arm_geoms[arm_id] = geoms
            for geom in geoms:
                self.geom_arms[geom] = arm_id
        static_geoms = [
            geom
            for geom in range(model.ngeom)
            if geom not in self.geom_arms and _collision_geom(model, geom)
        ]

        self.coefficients: dict[str, np.ndarray] = {}
        for arm_id in arms:
            coefficients = np.zeros((model.ngeom, 7))
            joints = [model.joint(f"{arm_id}/joint{i}").id for i in range(1, 8)]
            for column, joint in enumerate(joints):
                for geom in arm_geoms[arm_id]:
                    coefficients[geom, column] = _joint_lever_bound(model, joint, geom)
            self.coefficients[arm_id] = coefficients

        self.pairs: list[_SafetyPair] = []
        for arm_id, geoms in arm_geoms.items():
            mobile = np.any(self.coefficients[arm_id] > 0.0, axis=1)
            for geom in geoms:
                if not mobile[geom]:
                    continue
                for static in static_geoms:
                    self.pairs.append(
                        _SafetyPair(geom, static, arm_id, None, "arm_environment")
                    )
        for index, first in enumerate(arms):
            for second in list(arms)[index + 1 :]:
                for geom1 in arm_geoms[first]:
                    for geom2 in arm_geoms[second]:
                        moving1 = np.any(self.coefficients[first][geom1] > 0.0)
                        moving2 = np.any(self.coefficients[second][geom2] > 0.0)
                        if moving1 or moving2:
                            self.pairs.append(
                                _SafetyPair(geom1, geom2, first, second, "arm_arm")
                            )

        self.geom_names: tuple[str, ...] = tuple(
            _geom_name(model, geom) for geom in range(model.ngeom)
        )
        self.arms_kinematically_independent: bool = (
            sum(len(bodies) for bodies in self.arm_bodies.values())
            == len(set().union(*self.arm_bodies.values()))
            if self.arm_bodies
            else True
        )
        self.geom_aabb_centers = np.ascontiguousarray(
            model.geom_aabb[:, :3], dtype=float
        )
        self.geom_aabb_halves = np.ascontiguousarray(
            model.geom_aabb[:, 3:], dtype=float
        )
        self.geom_aabb_tuples: tuple[
            tuple[float, float, float, float, float, float], ...
        ] = tuple(
            (
                float(model.geom_aabb[geom, 0]),
                float(model.geom_aabb[geom, 1]),
                float(model.geom_aabb[geom, 2]),
                float(model.geom_aabb[geom, 3]),
                float(model.geom_aabb[geom, 4]),
                float(model.geom_aabb[geom, 5]),
            )
            for geom in range(model.ngeom)
        )
        self.pair_geom1 = np.array([pair.geom1 for pair in self.pairs], dtype=int)
        self.pair_geom2 = np.array([pair.geom2 for pair in self.pairs], dtype=int)
        self.arm_order = tuple(arms)
        arm_positions = {arm_id: index for index, arm_id in enumerate(self.arm_order)}
        self.pair_arm1 = np.array(
            [arm_positions[pair.arm1] for pair in self.pairs], dtype=int
        )
        self.pair_arm2 = np.array(
            [
                -1 if pair.arm2 is None else arm_positions[pair.arm2]
                for pair in self.pairs
            ],
            dtype=int,
        )
        self.envelopes = self._build_gripper_envelopes(model, source, arms, grippers)
        self.pair_env1: tuple[_GripperEnvelope | None, ...] = tuple(
            self.envelopes.get(pair.geom1) for pair in self.pairs
        )
        self.pair_env2: tuple[_GripperEnvelope | None, ...] = tuple(
            self.envelopes.get(pair.geom2) for pair in self.pairs
        )
        self.pair_envelope_scalar = np.array(
            [
                (env1.scalar_bound_m if env1 is not None else 0.0)
                + (env2.scalar_bound_m if env2 is not None else 0.0)
                for env1, env2 in zip(self.pair_env1, self.pair_env2, strict=True)
            ],
            dtype=float,
        )
        self.pair_envelope_scalar_tuple: tuple[float, ...] = tuple(
            float(v) for v in self.pair_envelope_scalar
        )
        settled_budgets = {
            geom: bounded_gripper_displacement_budget_m(model, geom)
            or env.scalar_bound_m
            for geom, env in self.envelopes.items()
        }
        self.pair_settled_bounds = np.array(
            [
                settled_budgets.get(pair.geom1, 0.0)
                + settled_budgets.get(pair.geom2, 0.0)
                for pair in self.pairs
            ]
        )
        self.pair_settled_bounds_tuple: tuple[float, ...] = tuple(
            float(v) for v in self.pair_settled_bounds
        )
        env_items = list(self.envelopes.items())
        self._all_envelopes_planar: bool = bool(env_items) and all(
            env.planar_support is not None for _, env in env_items
        )
        env_to_slot = {geom: slot for slot, (geom, _) in enumerate(env_items)}
        self._pair_env_slot1 = np.array(
            [env_to_slot.get(pair.geom1, -1) for pair in self.pairs], dtype=int
        )
        self._pair_env_slot2 = np.array(
            [env_to_slot.get(pair.geom2, -1) for pair in self.pairs], dtype=int
        )
        self._env_base_bodies = np.array(
            [env.base_body for _, env in env_items], dtype=int
        )
        self._env_scalars = np.array(
            [env.scalar_bound_m for _, env in env_items], dtype=float
        )
        if env_items and all(env.hull_vectors is not None for _, env in env_items):
            max_verts = max(
                len(env.hull_vectors)
                for _, env in env_items
                if env.hull_vectors is not None
            )
            padded = np.zeros((len(env_items), max(max_verts, 1), 3), dtype=float)
            slacks = np.empty(len(env_items), dtype=float)
            for slot, (_, env) in enumerate(env_items):
                assert env.hull_vectors is not None
                if len(env.hull_vectors):
                    padded[slot, : len(env.hull_vectors)] = env.hull_vectors
                slacks[slot] = (
                    env.slack_m if env.hull_slack_m is None else env.hull_slack_m
                )
            self._env_hulls_padded: np.ndarray | None = padded
            self._env_slacks: np.ndarray | None = slacks
        else:
            self._env_hulls_padded = None
            self._env_slacks = None

    def prefix_fk_buffer(self, model: mj.MjModel) -> mj.MjData:
        """Return thread-local FK storage for this compiled geometry."""
        data = getattr(self._fk_storage, "data", None)
        if data is None:
            data = self._fk_storage.data = mj.MjData(model)
        return data

    def _build_gripper_envelopes(
        self,
        model: mj.MjModel,
        source: mj.MjData,
        arms: Mapping[str, XArmIndices],
        grippers: Mapping[str, XArmGripperIndices],
    ) -> dict[int, _GripperEnvelope]:
        envelopes: dict[int, _GripperEnvelope] = {}
        if not grippers:
            return envelopes
        scratch = mj.MjData(model)
        sample_count = XARM_GRIPPER_ENVELOPE_SAMPLES
        samples = np.linspace(0.0, XARM_GRIPPER_DRIVER_TRAVEL_RAD, sample_count)
        step = float(samples[1] - samples[0])
        for arm_id, gripper in grippers.items():
            prefix = f"{arm_id}/gripper/"
            joint_names = (
                "left_driver_joint",
                "left_finger_joint",
                "left_inner_knuckle_joint",
                "right_driver_joint",
                "right_finger_joint",
                "right_inner_knuckle_joint",
            )
            joints = [model.joint(prefix + name).id for name in joint_names]
            qpos = model.jnt_qposadr[joints]
            root = model.body(f"{arm_id}/gripper/xarm_gripper_base_link").id
            moving = []
            for geom in range(model.ngeom):
                body = int(model.geom_bodyid[geom])
                if (
                    body in gripper.bodies
                    and body != root
                    and _collision_geom(model, geom)
                ):
                    moving.append(geom)
            local_points = {geom: _geom_local_points(model, geom) for geom in moving}
            trajectories = {
                geom: np.empty((sample_count, len(local_points[geom]), 3))
                for geom in moving
            }
            for sample_index, opening in enumerate(samples):
                scratch.qpos[:] = source.qpos
                scratch.qpos[qpos] = opening
                mj.mj_kinematics(model, scratch)
                base_position = scratch.xpos[root].copy()
                base_rotation = scratch.xmat[root].reshape(3, 3).copy()
                for geom, points in local_points.items():
                    rotation = scratch.geom_xmat[geom].reshape(3, 3)
                    world = scratch.geom_xpos[geom] + points @ rotation.T
                    trajectories[geom][sample_index] = (
                        world - base_position
                    ) @ base_rotation
            for geom, trajectory in trajectories.items():
                lever_sum = sum(
                    _joint_lever_bound(model, joint, geom) for joint in joints
                )
                slack = float(lever_sum * step + 1e-6)
                hull_vectors, hull_slack, planar_support = _build_envelope_hull(
                    trajectory, slack
                )
                if hull_vectors is not None and hull_slack is not None:
                    # Exact supremum of width(d) over all unit directions d:
                    # max_v |v.d| + hull_slack <= max_v ||v|| + hull_slack.
                    max_radius = (
                        float(np.linalg.norm(hull_vectors, axis=1).max())
                        if len(hull_vectors)
                        else 0.0
                    )
                    scalar_bound = max_radius + hull_slack
                else:
                    spans = []
                    for axis in np.eye(3):
                        projections = trajectory @ axis
                        spans.append(
                            float(
                                np.max(
                                    np.max(projections, axis=0)
                                    - np.min(projections, axis=0)
                                )
                            )
                            + slack
                        )
                    # Any oblique directional width is bounded by the Euclidean norm
                    # of the axis widths. Using only the largest axis would undercut
                    # the broadphase envelope for diagonal approach directions.
                    scalar_bound = float(np.linalg.norm(spans)) if spans else slack
                envelopes[geom] = _GripperEnvelope(
                    trajectory,
                    slack,
                    int(root),
                    scalar_bound,
                    hull_vectors=hull_vectors,
                    hull_slack_m=hull_slack,
                    planar_support=planar_support,
                )
        return envelopes

    @staticmethod
    def _envelope_width_for(
        data: mj.MjData, envelope: _GripperEnvelope | None, direction_world: np.ndarray
    ) -> float:
        if envelope is None:
            return 0.0
        ps = envelope.planar_support
        if ps is not None:
            dx = float(direction_world[0])
            dy = float(direction_world[1])
            dz = float(direction_world[2])
            norm = sqrt(dx * dx + dy * dy + dz * dz)
            if norm <= 1e-12:
                return envelope.scalar_bound_m
            inv = 1.0 / norm
            wb = ps.world_basis(data.xmat[envelope.base_body].tolist())
            return ps.width_world_basis(wb, dx * inv, dy * inv, dz * inv)
        rotation = data.xmat[envelope.base_body].reshape(3, 3)
        direction_local = rotation.T @ direction_world
        norm = sqrt(
            float(direction_local[0] * direction_local[0])
            + float(direction_local[1] * direction_local[1])
            + float(direction_local[2] * direction_local[2])
        )
        if norm <= 1e-12:
            return envelope.scalar_bound_m
        return envelope.width(direction_local / norm)

    def envelope_width(
        self, model: mj.MjModel, data: mj.MjData, geom: int, direction_world: np.ndarray
    ) -> float:
        return self._envelope_width_for(data, self.envelopes.get(geom), direction_world)

    def _side_envelope_widths(
        self,
        data: mj.MjData,
        slots: np.ndarray,
        directions_world: np.ndarray,
    ) -> np.ndarray:
        widths = np.zeros(len(slots), dtype=float)
        mask = slots >= 0
        if not np.any(mask):
            return widths
        assert self._env_hulls_padded is not None and self._env_slacks is not None
        ids = slots[mask]
        rots = data.xmat[self._env_base_bodies[ids]].reshape(-1, 3, 3)
        dirs_local = np.einsum("nji,nj->ni", rots, directions_world[mask])
        norms = np.sqrt(np.sum(dirs_local * dirs_local, axis=1))
        side_widths = self._env_scalars[ids].copy()
        valid = norms > 1e-12
        if np.any(valid):
            v_ids = ids[valid]
            unit_local = dirs_local[valid] / norms[valid, None]
            projections = np.einsum(
                "mhk,mk->mh", self._env_hulls_padded[v_ids], unit_local
            )
            side_widths[valid] = (
                np.abs(projections).max(axis=1) + self._env_slacks[v_ids]
            )
        widths[mask] = side_widths
        return widths

    def pair_envelope_widths(
        self,
        data: mj.MjData,
        pair_indices: np.ndarray,
        directions_world: np.ndarray,
    ) -> np.ndarray:
        """Compute directional envelope widths for a batch of candidate pairs."""
        count = len(pair_indices)
        if count == 0:
            return np.empty(0, dtype=float)
        if self._all_envelopes_planar:
            pair_env1 = self.pair_env1
            pair_env2 = self.pair_env2
            pairs = self.pairs
            xmat = data.xmat
            xmat_cache: dict[int, list[float]] = {}
            wb_cache: dict[int, tuple[float, float, float, float, float, float]] = {}
            widths = np.empty(count, dtype=float)
            dirs_list = directions_world.tolist()
            for idx, pair_index in enumerate(pair_indices.tolist()):
                dx, dy, dz = dirs_list[idx]
                norm = sqrt(dx * dx + dy * dy + dz * dz)
                pair = pairs[pair_index]
                total = 0.0
                for geom_id, env in (
                    (pair.geom1, pair_env1[pair_index]),
                    (pair.geom2, pair_env2[pair_index]),
                ):
                    if env is None:
                        continue
                    if norm <= 1e-12:
                        total += env.scalar_bound_m
                        continue
                    ps = env.planar_support
                    assert ps is not None
                    wb = wb_cache.get(geom_id)
                    if wb is None:
                        body_xmat = xmat_cache.get(env.base_body)
                        if body_xmat is None:
                            body_xmat = xmat[env.base_body].tolist()
                            xmat_cache[env.base_body] = body_xmat
                        wb = ps.world_basis(body_xmat)
                        wb_cache[geom_id] = wb
                    inv = 1.0 / norm
                    total += ps.width_world_basis(wb, dx * inv, dy * inv, dz * inv)
                widths[idx] = total
            return widths
        if self._env_hulls_padded is not None and self._env_slacks is not None:
            return self._side_envelope_widths(
                data, self._pair_env_slot1[pair_indices], directions_world
            ) + self._side_envelope_widths(
                data, self._pair_env_slot2[pair_indices], directions_world
            )
        widths = np.empty(count, dtype=float)
        for idx, pair_index in enumerate(pair_indices):
            direction = directions_world[idx]
            widths[idx] = self._envelope_width_for(
                data, self.pair_env1[int(pair_index)], direction
            ) + self._envelope_width_for(
                data, self.pair_env2[int(pair_index)], direction
            )
        return widths


_WORLD_AABB_EPSILON = float(np.finfo(float).eps)
_WORLD_AABB_SUBNORMAL = float(np.nextafter(0.0, 1.0))


def _addition_error_value(a: Any, b: Any, result: Any) -> Any:
    """Exact rounding error of one non-overflowing binary64 addition."""
    b_virtual = result - a
    a_virtual = result - b_virtual
    return (a - a_virtual) + (b - b_virtual)


def _world_aabb_axis_bounds_scalar(
    position: float,
    r0: float,
    r1: float,
    r2: float,
    center0: float,
    center1: float,
    center2: float,
    half0: float,
    half1: float,
    half2: float,
) -> tuple[float, float]:
    """Evaluate one outward-rounded world AABB axis without NumPy scalar overhead."""
    center_product0 = r0 * center0
    center_product1 = r1 * center1
    center_product2 = r2 * center2
    half_product0 = abs(r0) * half0
    half_product1 = abs(r1) * half1
    half_product2 = abs(r2) * half2

    center_first = position + center_product0
    center_second = center_product1 + center_product2
    world_center = center_first + center_second
    half_first = half_product0 + half_product1
    world_half = half_first + half_product2

    # A uniform magnitude bound is much cheaper than exact product classification
    # and TwoSum accumulation, while remaining a rigorous binary64 error bound for
    # finite non-overflowing inputs. Six multiplications, five inner additions, and
    # one final center +/- half operation each contribute at most unit roundoff
    # times a magnitude bounded by this scale; 32 eps is more than twice that
    # worst-case total. The subnormal term covers underflow in tiny products or
    # sums, including the few additional roundings involved in evaluating the pad.
    exact_operations = (
        (r0 == 0.0 or center0 == 0.0 or abs(r0) == 1.0 or abs(center0) == 1.0)
        and (r1 == 0.0 or center1 == 0.0 or abs(r1) == 1.0 or abs(center1) == 1.0)
        and (r2 == 0.0 or center2 == 0.0 or abs(r2) == 1.0 or abs(center2) == 1.0)
        and (r0 == 0.0 or half0 == 0.0 or abs(r0) == 1.0 or abs(half0) == 1.0)
        and (r1 == 0.0 or half1 == 0.0 or abs(r1) == 1.0 or abs(half1) == 1.0)
        and (r2 == 0.0 or half2 == 0.0 or abs(r2) == 1.0 or abs(half2) == 1.0)
        and _addition_error_value(position, center_product0, center_first) == 0.0
        and _addition_error_value(center_product1, center_product2, center_second)
        == 0.0
        and _addition_error_value(center_first, center_second, world_center) == 0.0
        and _addition_error_value(half_product0, half_product1, half_first) == 0.0
        and _addition_error_value(half_first, half_product2, world_half) == 0.0
    )
    lower_base = world_center - world_half
    upper_base = world_center + world_half
    exact_operations = exact_operations and (
        _addition_error_value(world_center, -world_half, lower_base) == 0.0
        and _addition_error_value(world_center, world_half, upper_base) == 0.0
    )
    if exact_operations:
        return lower_base, upper_base

    scale = (
        abs(position)
        + abs(center_product0)
        + abs(center_product1)
        + abs(center_product2)
        + abs(half_product0)
        + abs(half_product1)
        + abs(half_product2)
        + abs(world_center)
        + abs(world_half)
    )
    pad = 32.0 * (_WORLD_AABB_EPSILON * scale + _WORLD_AABB_SUBNORMAL)
    return nextafter(nextafter(lower_base, -inf) - pad, -inf), nextafter(
        nextafter(upper_base, inf) + pad, inf
    )


def _world_aabb_axis_bounds(
    position: Any,
    r0: Any,
    r1: Any,
    r2: Any,
    center0: Any,
    center1: Any,
    center2: Any,
    half0: Any,
    half1: Any,
    half2: Any,
) -> tuple[Any, Any]:
    """Return outwardly rounded world min/max for one AABB axis.

    The containment proof uses a uniform binary64 magnitude bound rather than a
    fixed spatial tolerance. The six products, five inner additions, and final
    center ± half operation each contribute at most unit roundoff times a
    magnitude bounded by the sum of the absolute operands and intermediate
    center/half magnitudes. Thirty-two machine epsilons is several times that
    worst-case total for finite non-overflowing inputs, and the minimum-
    subnormal term covers underflow as well as the roundings made while
    evaluating the pad itself. The final explicit nextafter steps make the
    rounding direction outward. This is looser than exact TwoSum accounting but
    remains rigorous, and at ordinary metre-scale robot coordinates the pad is
    only a few times 1e-15 m, over twelve orders of magnitude below the 20 mm
    safety margin.
    """
    if np.isscalar(position):
        return _world_aabb_axis_bounds_scalar(
            float(position),
            float(r0),
            float(r1),
            float(r2),
            float(center0),
            float(center1),
            float(center2),
            float(half0),
            float(half1),
            float(half2),
        )

    center_product0 = r0 * center0
    center_product1 = r1 * center1
    center_product2 = r2 * center2
    half_product0 = abs(r0) * half0
    half_product1 = abs(r1) * half1
    half_product2 = abs(r2) * half2

    center_first = position + center_product0
    center_second = center_product1 + center_product2
    world_center = center_first + center_second
    half_first = half_product0 + half_product1
    world_half = half_first + half_product2

    # Vector lanes use the same uniform magnitude bound as the scalar path. This
    # is deliberately looser than TwoSum accounting but still only adds a few
    # femtometres at metre-scale robot coordinates, far below any safety margin.
    lower_base = world_center - world_half
    upper_base = world_center + world_half

    scale = (
        abs(position)
        + abs(center_product0)
        + abs(center_product1)
        + abs(center_product2)
        + abs(half_product0)
        + abs(half_product1)
        + abs(half_product2)
        + abs(world_center)
        + abs(world_half)
    )
    pad = 32.0 * (_WORLD_AABB_EPSILON * scale + _WORLD_AABB_SUBNORMAL)
    lower = np.nextafter(np.nextafter(lower_base, -np.inf) - pad, -np.inf)
    upper = np.nextafter(np.nextafter(upper_base, np.inf) + pad, np.inf)

    # Axis-aligned structural lanes (notably static plane and frame proxies) are
    # common and can often be evaluated exactly. Recompute only those few lanes
    # through the scalar exactness test instead of paying vectorized TwoSum cost
    # for every rotated link lane.
    structural = (
        ((r0 == 0.0) | (abs(r0) == 1.0))
        & ((r1 == 0.0) | (abs(r1) == 1.0))
        & ((r2 == 0.0) | (abs(r2) == 1.0))
    )
    for lane in np.flatnonzero(structural).tolist():
        exact_lower, exact_upper = _world_aabb_axis_bounds_scalar(
            float(position[lane]),
            float(r0[lane]),
            float(r1[lane]),
            float(r2[lane]),
            float(center0[lane]),
            float(center1[lane]),
            float(center2[lane]),
            float(half0[lane]),
            float(half1[lane]),
            float(half2[lane]),
        )
        lower[lane] = exact_lower
        upper[lane] = exact_upper
    return lower, upper


def _world_aabbs(
    model: mj.MjModel,
    data: mj.MjData,
    centers: np.ndarray | None = None,
    halves: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    local_centers = model.geom_aabb[:, :3] if centers is None else centers
    local_halves = model.geom_aabb[:, 3:] if halves is None else halves
    rotations = data.geom_xmat.reshape(model.ngeom, 3, 3)
    positions = data.geom_xpos
    minimum = np.empty((model.ngeom, 3), dtype=float)
    maximum = np.empty((model.ngeom, 3), dtype=float)
    for axis in range(3):
        lower, upper = _world_aabb_axis_bounds(
            positions[:, axis],
            rotations[:, axis, 0],
            rotations[:, axis, 1],
            rotations[:, axis, 2],
            local_centers[:, 0],
            local_centers[:, 1],
            local_centers[:, 2],
            local_halves[:, 0],
            local_halves[:, 1],
            local_halves[:, 2],
        )
        minimum[:, axis] = lower
        maximum[:, axis] = upper
    return minimum, maximum


def _signed_aabb_distance_lower_bound(
    minimum1: Sequence[float],
    maximum1: Sequence[float],
    minimum2: Sequence[float],
    maximum2: Sequence[float],
) -> float:
    """Return a conservative signed-distance lower bound for geoms inside two AABBs.

    For disjoint boxes the usual box separation is a lower bound because the
    boxes are supersets of the geoms. A nonnegative box separation is not a
    valid lower bound once the boxes overlap and the exact geom distance may be
    a negative penetration depth. In that case, separating either containing
    box interval along any axis also separates the geoms. The shortest such
    axis escape therefore upper-bounds the possible penetration depth, and its
    negation is a valid (usually conservative) signed-distance lower bound.
    """
    separation_sq = 0.0
    overlapping = True
    shortest_escape = float("inf")
    for axis in range(3):
        lo1 = float(minimum1[axis])
        hi1 = float(maximum1[axis])
        lo2 = float(minimum2[axis])
        hi2 = float(maximum2[axis])
        gap1 = lo1 - hi2
        gap2 = lo2 - hi1
        positive_gap = max(gap1, gap2)
        if positive_gap > 0.0:
            overlapping = False
            separation_sq += positive_gap * positive_gap
        else:
            # Move box 1 positively by hi2-lo1 or negatively by hi1-lo2.
            # The smaller amount separates the containing intervals on this axis.
            shortest_escape = min(shortest_escape, hi2 - lo1, hi1 - lo2)
    if overlapping:
        return -shortest_escape
    return sqrt(separation_sq)


def _signed_aabb_distance_lower_bound_values(
    min1x: float,
    min1y: float,
    min1z: float,
    max1x: float,
    max1y: float,
    max1z: float,
    min2x: float,
    min2y: float,
    min2z: float,
    max2x: float,
    max2y: float,
    max2z: float,
) -> float:
    """Unrolled scalar form of ``_signed_aabb_distance_lower_bound``."""
    separation_sq = 0.0
    overlapping = True
    shortest_escape = float("inf")

    gap1 = min1x - max2x
    gap2 = min2x - max1x
    positive_gap = max(gap1, gap2)
    if positive_gap > 0.0:
        overlapping = False
        separation_sq += positive_gap * positive_gap
    else:
        shortest_escape = min(shortest_escape, max2x - min1x, max1x - min2x)

    gap1 = min1y - max2y
    gap2 = min2y - max1y
    positive_gap = max(gap1, gap2)
    if positive_gap > 0.0:
        overlapping = False
        separation_sq += positive_gap * positive_gap
    else:
        shortest_escape = min(shortest_escape, max2y - min1y, max1y - min2y)

    gap1 = min1z - max2z
    gap2 = min2z - max1z
    positive_gap = max(gap1, gap2)
    if positive_gap > 0.0:
        overlapping = False
        separation_sq += positive_gap * positive_gap
    else:
        shortest_escape = min(shortest_escape, max2z - min1z, max1z - min2z)

    if overlapping:
        return -shortest_escape
    return sqrt(separation_sq)


def _signed_aabb_distance_lower_bounds(
    minimum: np.ndarray,
    maximum: np.ndarray,
    geom1: np.ndarray,
    geom2: np.ndarray,
) -> np.ndarray:
    """Vectorized form of ``_signed_aabb_distance_lower_bound``."""
    mn1 = minimum[geom1]
    mx1 = maximum[geom1]
    mn2 = minimum[geom2]
    mx2 = maximum[geom2]
    axis_gaps = np.maximum(np.maximum(mn1 - mx2, mn2 - mx1), 0.0)
    separation = np.sqrt(np.sum(axis_gaps * axis_gaps, axis=1))
    overlap = np.all((mn1 <= mx2) & (mn2 <= mx1), axis=1)
    escape = np.min(np.minimum(mx2 - mn1, mx1 - mn2), axis=1)
    return np.where(overlap, -escape, separation)


def prepare_safety_geometry(mirror) -> _SafetyModelGeometry:
    """Build reusable geometry once per compiled mirror, without inspecting a command."""
    if mirror._safety_geometry is None:
        mirror._safety_geometry = _SafetyModelGeometry(
            mirror.model, mirror.data, mirror.arms, mirror.grippers
        )
    return mirror._safety_geometry
