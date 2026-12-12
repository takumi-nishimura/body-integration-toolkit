"""Independent soundness audits for xArm broadphase culling.

These tests intentionally exercise private geometry helpers: broadphase culling is
an implementation detail whose correctness cannot be established from public
verdicts alone. The counterexample tests are regression oracles for soundness
violations that the production culling implementation must not reintroduce.
"""

from __future__ import annotations

import math
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from body_integration_toolkit.bodies.configuration import load_body
from body_integration_toolkit.body_safety import AxisAlignedBounds
from body_integration_toolkit.contracts import Pose
from tests.xarm_fixtures import XARM7_GRIPPER, dual_xarm7_safety, xarm7_arm

mujoco = pytest.importorskip("mujoco")
xarm_certification = import_module(
    "body_integration_toolkit.backends.xarm_certification"
)
xarm_geometry = import_module("body_integration_toolkit.backends.xarm_geometry")
xarm_ik = import_module("body_integration_toolkit.backends.xarm_ik")
xarm_model = import_module("body_integration_toolkit.backends.xarm_model")
XArmMirrorModel = xarm_model.XArmMirrorModel

ROOT = Path(__file__).resolve().parents[1]

# Deterministic adversarial configurations found by fixed-seed randomized audit
# exploration. They are stored explicitly so the audit does not depend on the
# stability of a random search.
_ENVIRONMENT_WORST_QPOS = np.array(
    [
        0.074596092143162679,
        -1.3901113398469054,
        -3.2266805036082182,
        0.77256621075045673,
        -1.9989187681696097,
        0.5632255756302158,
        -0.71246721601027274,
        5.233572646849046,
        -1.3776473762073964,
        -0.8447314368056309,
        0.83933870691310353,
        5.8978598959276907,
        0.7526833372560795,
        1.2261392452678417,
    ],
    dtype=float,
)
_DIRECTIONAL_CULLED_LEFT_QPOS = np.array(
    [
        -3.9908585868959117,
        0.54520215668812,
        3.7751263641918769,
        -0.15405015377239831,
        -3.492277749104892,
        0.5256245452586058,
        -3.0742070011113651,
    ],
    dtype=float,
)


@pytest.fixture(scope="module")
def single_mirror():
    return XArmMirrorModel(
        [xarm7_arm("left_arm", 1, gripper=XARM7_GRIPPER)],
        ROOT / "models",
        frame_model="aluminum_frame",
    )


@pytest.fixture(scope="module")
def single_geometry(single_mirror):
    return xarm_geometry.prepare_safety_geometry(single_mirror)


@pytest.fixture(scope="module")
def dual_mirror():
    body = load_body(ROOT / "configs" / "bodies" / "dual_xarm7.yaml")
    return XArmMirrorModel(
        body.arms,
        ROOT / "models",
        head_rig=body.head_camera,
        camera_mounts=body.camera_mounts,
        frame_model=body.frame_model,
    )


@pytest.fixture(scope="module")
def dual_geometry(dual_mirror):
    return xarm_geometry.prepare_safety_geometry(dual_mirror)


@contextmanager
def _preserved_configuration(mirror) -> Generator[None, None, None]:
    original = mirror.data.qpos.copy()
    try:
        yield
    finally:
        mirror.data.qpos[:] = original
        mujoco.mj_forward(mirror.model, mirror.data)


def _wide_safety(mirror, *, gripper_motion_model: str, margin: float | None = None):
    reference = dual_xarm7_safety()
    return replace(
        reference,
        tcp_bounds_m={
            arm_id: AxisAlignedBounds((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0))
            for arm_id in mirror.arms
        },
        collision_margin_m=(reference.collision_margin_m if margin is None else margin),
        gripper_motion_model=gripper_motion_model,
        max_configuration_checks=1024,
    )


def _current_targets(mirror) -> dict[str, Pose]:
    return {arm_id: mirror.tcp_pose(arm_id) for arm_id in mirror.arms}


def _set_arm_qpos(mirror, positions: dict[str, np.ndarray]) -> None:
    for arm_id, values in positions.items():
        mirror.data.qpos[mirror.arms[arm_id].qpos] = values
    mujoco.mj_forward(mirror.model, mirror.data)


def _exact_fraction(value: float) -> Fraction:
    return Fraction.from_float(float(value))


@pytest.mark.parametrize(
    ("minimum1", "maximum1", "minimum2", "maximum2", "expected"),
    [
        # Separated along one axis while the other intervals overlap.
        ((0, 0, 0), (1, 1, 1), (3, 0, 0), (4, 1, 1), 2.0),
        # A 3-4-5 separation in two axes.
        ((0, 0, 0), (1, 1, 1), (4, 5, 0), (5, 6, 1), 5.0),
        # Touching boxes overlap under the certificate's inclusive convention.
        ((0, 0, 0), (1, 1, 1), (1, 0, 0), (2, 1, 1), 0.0),
        # Partial overlap: the x interval can be separated by a 1 m translation.
        ((0, 0, 0), (2, 10, 10), (1, 0, 0), (3, 10, 10), -1.0),
        # Nested intervals use the shorter escape through the nearest side.
        ((0, 0, 0), (10, 10, 10), (4, 0, 0), (5, 10, 10), -5.0),
        # Identical unit boxes need a full-width translation to separate.
        ((0, 0, 0), (1, 1, 1), (0, 0, 0), (1, 1, 1), -1.0),
        # A degenerate point centered in a unit box has a half-width escape.
        ((0, 0, 0), (1, 1, 1), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), -0.5),
    ],
)
def test_signed_aabb_lower_bound_vector_matches_scalar_small_cases(
    minimum1, maximum1, minimum2, maximum2, expected
):
    minimum = np.array((minimum1, minimum2), dtype=float)
    maximum = np.array((maximum1, maximum2), dtype=float)

    scalar = xarm_geometry._signed_aabb_distance_lower_bound(
        minimum[0], maximum[0], minimum[1], maximum[1]
    )
    vector = xarm_geometry._signed_aabb_distance_lower_bounds(
        minimum, maximum, np.array([0]), np.array([1])
    )

    assert scalar == pytest.approx(expected, rel=0.0, abs=1e-15)
    assert vector[0] == scalar


def test_signed_aabb_lower_bound_vector_matches_scalar_randomized():
    rng = np.random.default_rng(20261209)
    center_blocks = []
    half_blocks = []
    count_per_scale = 1024
    for scale in (1e-9, 1.0, 1e6):
        center_blocks.append(rng.normal(scale=scale, size=(2 * count_per_scale, 3)))
        halves = rng.random((2 * count_per_scale, 3)) * scale
        # Keep some exactly degenerate lanes in the randomized population.
        halves[::17, 0] = 0.0
        half_blocks.append(halves)
    centers = np.concatenate(center_blocks)
    halves = np.concatenate(half_blocks)
    minimum = centers - halves
    maximum = centers + halves
    first = np.arange(0, len(centers), 2)
    second = first + 1

    vector = xarm_geometry._signed_aabb_distance_lower_bounds(
        minimum, maximum, first, second
    )
    scalar = np.array(
        [
            xarm_geometry._signed_aabb_distance_lower_bound(
                minimum[left], maximum[left], minimum[right], maximum[right]
            )
            for left, right in zip(first, second, strict=True)
        ]
    )
    reverse = xarm_geometry._signed_aabb_distance_lower_bounds(
        minimum, maximum, second, first
    )

    assert np.array_equal(vector, scalar)
    assert np.array_equal(vector, reverse)

    overlap = np.all(
        (minimum[first] <= maximum[second]) & (minimum[second] <= maximum[first]),
        axis=1,
    )
    assert np.all(scalar[overlap] <= 0.0)
    assert np.all(scalar[~overlap] >= 0.0)


def _isolated_synthetic_boxes(
    mirror,
    geometry,
    pair,
    box1_minimum: tuple[float, float, float],
    box1_maximum: tuple[float, float, float],
    box2_minimum: tuple[float, float, float],
    box2_maximum: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Place one pair at controlled coordinates and all other pairs far apart."""
    minimum = np.zeros((mirror.model.ngeom, 3), dtype=float)
    maximum = np.zeros((mirror.model.ngeom, 3), dtype=float)
    for geom in range(mirror.model.ngeom):
        if geom == pair.geom1:
            position = np.array((0.0, 0.0, 0.0))
        elif geom in geometry.geom_arms:
            position = np.array((-10.0, 0.0, 0.0))
        else:
            position = np.array((10.0, 0.0, 0.0))
        minimum[geom] = position
        maximum[geom] = position
    minimum[pair.geom1] = box1_minimum
    maximum[pair.geom1] = box1_maximum
    minimum[pair.geom2] = box2_minimum
    maximum[pair.geom2] = box2_maximum
    return minimum, maximum


def _patch_world_aabbs(monkeypatch, minimum: np.ndarray, maximum: np.ndarray) -> None:
    def synthetic_world_aabbs(model, data, centers=None, halves=None):
        return minimum.copy(), maximum.copy()

    monkeypatch.setattr(xarm_certification, "_world_aabbs", synthetic_world_aabbs)


def _patch_distance_oracle(
    monkeypatch, pair, target_distance: float
) -> list[tuple[int, int]]:
    calls: list[tuple[int, int]] = []

    def distance_oracle(model, data, geom1, geom2, distmax, fromto):
        del model, data, distmax
        key = (int(geom1), int(geom2))
        calls.append(key)
        fromto[:] = 0.0
        if key == (pair.geom1, pair.geom2):
            return target_distance
        return 1.0

    monkeypatch.setattr(xarm_model.mj, "mj_geomDistance", distance_oracle)
    return calls


def test_nonnegative_squared_comparison_cannot_cull_margin_boundary(
    single_mirror, single_geometry, monkeypatch
):
    """Reproduce a one-ulp ordering inversion in the ordinary squared comparison.

    The exact real squared distance of gaps (1, 28, 3) mm is below the squared
    threshold, and even the correctly rounded square root equals the threshold.
    The production squared comparison nevertheless evaluates one ulp above it.
    A pair exactly at the margin must be queried because the certificate uses a
    strict ``distance > margin`` safe side.
    """
    pair = single_geometry.pairs[0]
    margin = 0.028178005607210743
    safety = _wide_safety(
        single_mirror, gripper_motion_model="fixed_at_snapshot", margin=margin
    )
    minimum, maximum = _isolated_synthetic_boxes(
        single_mirror,
        single_geometry,
        pair,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.001, 0.028, 0.003),
        (0.001, 0.028, 0.003),
    )
    _patch_world_aabbs(monkeypatch, minimum, maximum)
    calls = _patch_distance_oracle(monkeypatch, pair, margin)

    result = xarm_certification.inspect_xarm_batch(
        single_mirror, {"left_arm": single_mirror.tcp_pose("left_arm")}, safety
    )

    exact_lhs = (
        _exact_fraction(0.001) ** 2
        + _exact_fraction(0.028) ** 2
        + _exact_fraction(0.003) ** 2
    )
    exact_rhs = _exact_fraction(margin) ** 2
    assert exact_lhs <= exact_rhs
    assert result.status == "reject", (
        "broadphase approved a synthetic pair whose exact distance is exactly "
        "the margin; the squared comparison inverted the strict ordering"
    )
    assert (pair.geom1, pair.geom2) in calls


def test_negative_escape_margin_uses_signed_ordering_without_squaring(
    single_mirror, single_geometry, monkeypatch
):
    pair = single_geometry.pairs[0]
    safety = _wide_safety(single_mirror, gripper_motion_model="fixed_at_snapshot")
    minimum, maximum = _isolated_synthetic_boxes(
        single_mirror,
        single_geometry,
        pair,
        (0.0, 0.0, 0.0),
        (0.02, 0.02, 0.02),
        (0.0, 0.0, 0.0),
        (0.02, 0.02, 0.02),
    )
    _patch_world_aabbs(monkeypatch, minimum, maximum)
    calls = _patch_distance_oracle(monkeypatch, pair, -0.02)

    result = xarm_certification.inspect_xarm_batch(
        single_mirror,
        {"left_arm": single_mirror.tcp_pose("left_arm")},
        safety,
        clearance_margin_override_m=-0.01,
    )

    assert xarm_geometry._signed_aabb_distance_lower_bound(
        minimum[pair.geom1],
        maximum[pair.geom1],
        minimum[pair.geom2],
        maximum[pair.geom2],
    ) == pytest.approx(-0.02)
    assert result.status == "reject"
    assert result.reason == "path_clearance_violation"
    assert (pair.geom1, pair.geom2) in calls


def test_world_aabbs_do_not_underapproximate_exact_rotated_box():
    theta = 0.1
    cosine = math.cos(theta)
    sine = math.sin(theta)
    center = (0.3, 0.7, 1.2)
    half = (0.02, 0.04, 0.03)
    position = np.array(((0.11, -0.23, 0.37),), dtype=float)
    xmat = np.array((cosine, -sine, 0.0, sine, cosine, 0.0, 0.0, 0.0, 1.0), dtype=float)
    model = cast(
        Any,
        SimpleNamespace(geom_aabb=np.array(((*center, *half),), dtype=float), ngeom=1),
    )
    data = cast(Any, SimpleNamespace(geom_xmat=xmat, geom_xpos=position))

    minimum, maximum = xarm_geometry._world_aabbs(model, data)

    rotation = xmat.reshape(3, 3)
    underapproximations = []
    for axis in range(3):
        row = rotation[axis]
        exact_center = _exact_fraction(position[0, axis]) + sum(
            _exact_fraction(row[column]) * _exact_fraction(center[column])
            for column in range(3)
        )
        exact_half = sum(
            abs(_exact_fraction(row[column])) * _exact_fraction(half[column])
            for column in range(3)
        )
        exact_minimum = exact_center - exact_half
        exact_maximum = exact_center + exact_half
        lower_error = _exact_fraction(minimum[0, axis]) - exact_minimum
        upper_error = exact_maximum - _exact_fraction(maximum[0, axis])
        if lower_error > 0 or upper_error > 0:
            underapproximations.append(
                (
                    axis,
                    float(max(lower_error, upper_error)),
                    float(minimum[0, axis]),
                    float(maximum[0, axis]),
                )
            )
    assert not underapproximations, (
        "floating-point world AABBs must be outwardly rounded or padded; "
        f"underapproximated lanes: {underapproximations}"
    )


def test_world_aabbs_outwardly_contain_fixed_seed_rotated_boxes():
    rng = np.random.default_rng(20261209)
    for case in range(8):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0.0:
            rotation[:, 0] *= -1.0
        center = tuple(rng.normal(scale=2.0, size=3))
        half = tuple(rng.random(3) * 0.5)
        position = rng.normal(scale=2.0, size=(1, 3))
        xmat = np.asarray(rotation.reshape(-1), dtype=float)
        model = cast(
            Any,
            SimpleNamespace(
                geom_aabb=np.array(((*center, *half),), dtype=float), ngeom=1
            ),
        )
        data = cast(Any, SimpleNamespace(geom_xmat=xmat, geom_xpos=position))

        minimum, maximum = xarm_geometry._world_aabbs(model, data)

        violations = []
        for axis in range(3):
            exact_center = _exact_fraction(position[0, axis]) + sum(
                _exact_fraction(rotation[axis, column])
                * _exact_fraction(center[column])
                for column in range(3)
            )
            exact_half = sum(
                abs(_exact_fraction(rotation[axis, column]))
                * _exact_fraction(half[column])
                for column in range(3)
            )
            exact_minimum = exact_center - exact_half
            exact_maximum = exact_center + exact_half
            computed_minimum = _exact_fraction(minimum[0, axis])
            computed_maximum = _exact_fraction(maximum[0, axis])
            if computed_minimum > exact_minimum or computed_maximum < exact_maximum:
                violations.append(
                    (
                        case,
                        axis,
                        float(computed_minimum - exact_minimum),
                        float(exact_maximum - computed_maximum),
                    )
                )
        assert not violations, f"underapproximated fixed-seed lanes: {violations}"


def test_directional_envelope_width_matches_bruteforce_across_rotations(
    single_mirror, single_geometry
):
    rng = np.random.default_rng(977)
    random_directions = rng.normal(size=(24, 3))
    random_directions /= np.linalg.norm(random_directions, axis=1, keepdims=True)
    directions = np.vstack((np.eye(3), -np.eye(3), random_directions))
    qpos = single_mirror.arms["left_arm"].qpos
    lower = single_mirror.model.jnt_range[qpos, 0]
    upper = single_mirror.model.jnt_range[qpos, 1]

    with _preserved_configuration(single_mirror):
        for _ in range(3):
            _set_arm_qpos(single_mirror, {"left_arm": rng.uniform(lower, upper)})
            rotation_cache = {
                envelope.base_body: single_mirror.data.xmat[envelope.base_body].reshape(
                    3, 3
                )
                for envelope in single_geometry.envelopes.values()
            }
            for envelope in single_geometry.envelopes.values():
                rotation = rotation_cache[envelope.base_body]
                for direction_world in directions:
                    direction_local = rotation.T @ direction_world
                    projections = envelope.trajectories @ direction_local
                    brute_force = (
                        float(
                            np.max(
                                np.max(projections, axis=0)
                                - np.min(projections, axis=0)
                            )
                        )
                        + envelope.slack_m
                    )
                    width = single_geometry._envelope_width_for(
                        single_mirror.data, envelope, direction_world
                    )
                    assert width >= brute_force - 1e-12
                    assert width == pytest.approx(brute_force, abs=1e-12)
                    assert envelope.scalar_bound_m >= width - 1e-12

            zero_width = single_geometry._envelope_width_for(
                single_mirror.data,
                next(iter(single_geometry.envelopes.values())),
                np.zeros(3, dtype=float),
            )
            assert zero_width == pytest.approx(
                next(iter(single_geometry.envelopes.values())).scalar_bound_m,
                abs=1e-12,
            )


def test_pair_envelope_widths_batch_matches_scalar_reference_in_fast_paths(
    single_mirror, single_geometry, monkeypatch
):
    rng = np.random.default_rng(978)
    directions = rng.normal(size=(len(single_geometry.pairs), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    pair_indices = np.arange(len(single_geometry.pairs), dtype=int)

    batched = single_geometry.pair_envelope_widths(
        single_mirror.data, pair_indices, directions
    )
    reference = np.array(
        [
            single_geometry._envelope_width_for(
                single_mirror.data, single_geometry.pair_env1[index], directions[index]
            )
            + single_geometry._envelope_width_for(
                single_mirror.data, single_geometry.pair_env2[index], directions[index]
            )
            for index in pair_indices
        ]
    )
    assert np.allclose(batched, reference, rtol=0.0, atol=1e-12)

    nonplanar_env1 = tuple(
        None if envelope is None else replace(envelope, planar_support=None)
        for envelope in single_geometry.pair_env1
    )
    nonplanar_env2 = tuple(
        None if envelope is None else replace(envelope, planar_support=None)
        for envelope in single_geometry.pair_env2
    )
    with monkeypatch.context() as mp:
        mp.setattr(single_geometry, "_all_envelopes_planar", False)
        mp.setattr(single_geometry, "pair_env1", nonplanar_env1)
        mp.setattr(single_geometry, "pair_env2", nonplanar_env2)
        nonplanar = single_geometry.pair_envelope_widths(
            single_mirror.data, pair_indices, directions
        )
        nonplanar_reference = np.array(
            [
                single_geometry._envelope_width_for(
                    single_mirror.data, nonplanar_env1[index], directions[index]
                )
                + single_geometry._envelope_width_for(
                    single_mirror.data, nonplanar_env2[index], directions[index]
                )
                for index in pair_indices
            ]
        )
    assert np.allclose(nonplanar, nonplanar_reference, rtol=0.0, atol=1e-12)


def test_directional_refinement_never_culls_an_exact_certificate_violation(
    single_mirror, single_geometry, monkeypatch
):
    """End-to-end counterexample for cross-direction envelope refinement.

    In this configuration the AABB separating direction has a small gripper
    envelope width, so directional broadphase culls the pair. The exact closest-
    point direction has a materially larger travel-envelope width and the exact
    narrowphase certificate is both worse than the reported minimum and below
    the ordinary margin.
    """
    safety = _wide_safety(single_mirror, gripper_motion_model="full_travel_envelope")
    target_pair_index = None
    for index, pair in enumerate(single_geometry.pairs):
        if (
            single_mirror.model.geom(pair.geom1).name
            == "left_arm/gripper/left_finger_pad_2"
            and single_mirror.model.geom(pair.geom2).name
            == "frame/upper_corner_x+1_y+1"
        ):
            target_pair_index = index
            break
    assert target_pair_index is not None
    pair = single_geometry.pairs[target_pair_index]

    with _preserved_configuration(single_mirror):
        _set_arm_qpos(single_mirror, {"left_arm": _DIRECTIONAL_CULLED_LEFT_QPOS})
        real_geom_distance = xarm_model.mj.mj_geomDistance
        calls: list[tuple[int, int]] = []

        def recording_geom_distance(model, data, geom1, geom2, distmax, fromto):
            calls.append((int(geom1), int(geom2)))
            return real_geom_distance(model, data, geom1, geom2, distmax, fromto)

        monkeypatch.setattr(xarm_model.mj, "mj_geomDistance", recording_geom_distance)
        result = xarm_certification.inspect_xarm_batch(
            single_mirror, {"left_arm": single_mirror.tcp_pose("left_arm")}, safety
        )

        fromto = np.empty(6, dtype=float)
        exact_distance = float(
            real_geom_distance(
                single_mirror.model,
                single_mirror.data,
                pair.geom1,
                pair.geom2,
                0.5,
                fromto,
            )
        )
        if exact_distance >= 1e-12:
            f0, f1, f2, f3, f4, f5 = fromto.tolist()
            exact_direction = np.array((f3 - f0, f4 - f1, f5 - f2), dtype=float)
            exact_direction /= np.linalg.norm(exact_direction)
            exact_envelope = single_geometry._envelope_width_for(
                single_mirror.data,
                single_geometry.pair_env1[target_pair_index],
                exact_direction,
            ) + single_geometry._envelope_width_for(
                single_mirror.data,
                single_geometry.pair_env2[target_pair_index],
                exact_direction,
            )
        else:
            exact_envelope = single_geometry.pair_envelope_scalar[target_pair_index]
        exact_clearance = exact_distance - exact_envelope
        reported_minimum = cast(float, result.evidence["minimum_certified_clearance_m"])

        assert result.status == "reject"
        assert exact_distance <= safety.collision_margin_m + exact_envelope
        problems = []
        if (pair.geom1, pair.geom2) not in calls:
            problems.append(
                "the exact-violating pair was never evaluated by narrowphase"
            )
        if reported_minimum > exact_clearance + 1e-12:
            problems.append(
                "reported minimum "
                f"{reported_minimum:.15g} m is above the culled exact certificate "
                f"{exact_clearance:.15g} m"
            )
        assert not problems, "; ".join(problems)


def _manual_world_aabbs(model, data, geometry) -> tuple[np.ndarray, np.ndarray]:
    """Scalar padded world-AABB formula used by the small-active-set fallback."""
    minimum = np.empty((model.ngeom, 3), dtype=float)
    maximum = np.empty((model.ngeom, 3), dtype=float)
    for geom in range(model.ngeom):
        px, py, pz = data.geom_xpos[geom].tolist()
        (
            r00,
            r01,
            r02,
            r10,
            r11,
            r12,
            r20,
            r21,
            r22,
        ) = data.geom_xmat[geom].tolist()
        cx, cy, cz, hx, hy, hz = geometry.geom_aabb_tuples[geom]
        minimum[geom, 0], maximum[geom, 0] = xarm_geometry._world_aabb_axis_bounds(
            px, r00, r01, r02, cx, cy, cz, hx, hy, hz
        )
        minimum[geom, 1], maximum[geom, 1] = xarm_geometry._world_aabb_axis_bounds(
            py, r10, r11, r12, cx, cy, cz, hx, hy, hz
        )
        minimum[geom, 2], maximum[geom, 2] = xarm_geometry._world_aabb_axis_bounds(
            pz, r20, r21, r22, cx, cy, cz, hx, hy, hz
        )
    return minimum, maximum


def _ordinary_broadphase_decisions(
    geometry,
    minimum: np.ndarray,
    maximum: np.ndarray,
    displacements: np.ndarray,
    margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    geom1 = geometry.pair_geom1
    geom2 = geometry.pair_geom2
    mn1 = minimum[geom1]
    mx1 = maximum[geom1]
    mn2 = minimum[geom2]
    mx2 = maximum[geom2]

    gaps = []
    for axis in range(3):
        gap1 = mn1[:, axis] - mx2[:, axis]
        gap2 = mn2[:, axis] - mx1[:, axis]
        gaps.append(np.maximum(np.maximum(gap1, gap2), 0.0))
    sx, sy, sz = gaps
    distance = np.sqrt(sx * sx + sy * sy + sz * sz)
    envelopes = geometry.pair_envelope_scalar
    thresholds = margin + displacements + envelopes
    scalar_safe = distance > thresholds
    return scalar_safe, distance


def _escape_broadphase_decisions(
    geometry,
    minimum: np.ndarray,
    maximum: np.ndarray,
    displacements: np.ndarray,
    margin_override: float,
    *,
    vectorized: bool,
) -> np.ndarray:
    geom1 = geometry.pair_geom1
    geom2 = geometry.pair_geom2
    if vectorized:
        signed_lower = xarm_geometry._signed_aabb_distance_lower_bounds(
            minimum, maximum, geom1, geom2
        )
    else:
        signed_lower = np.array(
            [
                xarm_geometry._signed_aabb_distance_lower_bound(
                    minimum[pair.geom1],
                    maximum[pair.geom1],
                    minimum[pair.geom2],
                    maximum[pair.geom2],
                )
                for pair in geometry.pairs
            ]
        )
    return (
        signed_lower > margin_override + displacements + geometry.pair_envelope_scalar
    )


def test_fast_and_fallback_broadphase_decisions_agree_in_subdivided_cells(
    dual_mirror, dual_geometry
):
    body = load_body(ROOT / "configs" / "bodies" / "dual_xarm7.yaml")
    assert body.safety is not None
    right_pose = dual_mirror.tcp_pose("right_arm")
    close_right = Pose(
        (
            right_pose.position[0] + 0.08,
            right_pose.position[1] + 0.10,
            right_pose.position[2],
        ),
        right_pose.quaternion_xyzw,
    )

    with _preserved_configuration(dual_mirror):
        assert xarm_ik.solve_xarm_tcp_ik(
            dual_mirror.model,
            dual_mirror.data,
            dual_mirror._ik,
            dual_mirror.arms["right_arm"],
            close_right,
        )
        right_qpos = dual_mirror.arms["right_arm"].qpos
        dual_mirror.data.qpos[right_qpos] = dual_mirror._ik.qpos[right_qpos]
        mujoco.mj_forward(dual_mirror.model, dual_mirror.data)
        close_qpos = dual_mirror.data.qpos[right_qpos].copy()

        stepped_right = Pose(
            (
                close_right.position[0],
                close_right.position[1] + 0.002,
                close_right.position[2],
            ),
            close_right.quaternion_xyzw,
        )
        assert xarm_ik.solve_xarm_tcp_ik(
            dual_mirror.model,
            dual_mirror.data,
            dual_mirror._ik,
            dual_mirror.arms["right_arm"],
            stepped_right,
        )
        final_qpos = dual_mirror._ik.qpos[right_qpos].copy()
        delta = final_qpos - close_qpos

        right_position = list(dual_geometry.arm_order).index("right_arm")
        geom_displacement = dual_geometry.coefficients["right_arm"] @ np.abs(delta)
        pair_displacement = np.where(
            dual_geometry.pair_arm1 == right_position,
            geom_displacement[dual_geometry.pair_geom1],
            0.0,
        ) + np.where(
            dual_geometry.pair_arm2 == right_position,
            geom_displacement[dual_geometry.pair_geom2],
            0.0,
        )

        scratch = mujoco.MjData(dual_mirror.model)
        for parameter, radius in (
            (0.75, 0.25),
            (0.25, 0.25),
            (0.4375, 0.0625),
            (0.9375, 0.0625),
        ):
            scratch.qpos[:] = dual_mirror.data.qpos
            scratch.qpos[right_qpos] = close_qpos + parameter * delta
            mujoco.mj_kinematics(dual_mirror.model, scratch)
            fast_minimum, fast_maximum = xarm_geometry._world_aabbs(
                dual_mirror.model,
                scratch,
                dual_geometry.geom_aabb_centers,
                dual_geometry.geom_aabb_halves,
            )
            fallback_minimum, fallback_maximum = _manual_world_aabbs(
                dual_mirror.model, scratch, dual_geometry
            )
            displacement = radius * pair_displacement

            fast_scalar, _ = _ordinary_broadphase_decisions(
                dual_geometry,
                fast_minimum,
                fast_maximum,
                displacement,
                body.safety.collision_margin_m,
            )
            fallback_scalar, _ = _ordinary_broadphase_decisions(
                dual_geometry,
                fallback_minimum,
                fallback_maximum,
                displacement,
                body.safety.collision_margin_m,
            )
            escape_fast = _escape_broadphase_decisions(
                dual_geometry,
                fast_minimum,
                fast_maximum,
                displacement,
                -0.005,
                vectorized=True,
            )
            escape_fallback = _escape_broadphase_decisions(
                dual_geometry,
                fallback_minimum,
                fallback_maximum,
                displacement,
                -0.005,
                vectorized=False,
            )

            assert np.max(np.abs(fast_minimum - fallback_minimum)) <= 1e-15
            assert np.max(np.abs(fast_maximum - fallback_maximum)) <= 1e-15
            assert np.array_equal(fast_scalar, fallback_scalar)
            assert np.array_equal(escape_fast, escape_fallback)


def _exact_static_distances(geometry, model, data) -> list[tuple[float, int]]:
    fromto = np.empty(6, dtype=float)
    distances = []
    for index, pair in enumerate(geometry.pairs):
        distance = float(
            xarm_model.mj.mj_geomDistance(
                model, data, pair.geom1, pair.geom2, 0.5, fromto
            )
        )
        distances.append((distance, index))
    return distances


def test_fixed_snapshot_static_arm_arm_worst_pair_matches_exact_oracle(
    dual_mirror, dual_geometry
):
    def shifted(pose: Pose, dy: float) -> Pose:
        x, y, z = pose.position
        return Pose((x, y + dy, z), pose.quaternion_xyzw)

    with _preserved_configuration(dual_mirror):
        solutions = {}
        for arm_id, shift in (("left_arm", -0.10), ("right_arm", 0.10)):
            target = shifted(dual_mirror.tcp_pose(arm_id), shift)
            assert xarm_ik.solve_xarm_tcp_ik(
                dual_mirror.model,
                dual_mirror.data,
                dual_mirror._ik,
                dual_mirror.arms[arm_id],
                target,
            )
            solutions[arm_id] = dual_mirror._ik.qpos[
                dual_mirror.arms[arm_id].qpos
            ].copy()
        _set_arm_qpos(dual_mirror, solutions)

        safety = _wide_safety(dual_mirror, gripper_motion_model="fixed_at_snapshot")
        result = xarm_certification.inspect_xarm_batch(
            dual_mirror, _current_targets(dual_mirror), safety
        )
        exact_distances = _exact_static_distances(
            dual_geometry, dual_mirror.model, dual_mirror.data
        )
        exact_minimum, exact_index = min(exact_distances)
        exact_pair = dual_geometry.pairs[exact_index]

        assert exact_pair.kind == "arm_arm"
        assert result.status == "reject"
        assert result.reason == "path_clearance_violation"
        assert result.evidence["minimum_certified_clearance_m"] == pytest.approx(
            exact_minimum, abs=1e-12
        )
        worst = cast(dict[str, Any], result.evidence["worst_pair"])
        assert worst["kind"] == "arm_arm"
        assert worst["geom1"] == dual_mirror.model.geom(exact_pair.geom1).name
        assert worst["geom2"] == dual_mirror.model.geom(exact_pair.geom2).name


def test_fixed_snapshot_nominal_clearance_remains_conservative_for_all_pair_kinds(
    dual_mirror, dual_geometry
):
    safety = _wide_safety(dual_mirror, gripper_motion_model="fixed_at_snapshot")
    result = xarm_certification.inspect_xarm_batch(
        dual_mirror, _current_targets(dual_mirror), safety
    )
    exact_distances = _exact_static_distances(
        dual_geometry, dual_mirror.model, dual_mirror.data
    )
    exact_minimum = min(distance for distance, _ in exact_distances)

    assert result.status == "clear"
    assert exact_minimum > safety.collision_margin_m
    for kind in ("arm_environment", "arm_arm"):
        kind_minimum = min(
            distance
            for distance, index in exact_distances
            if dual_geometry.pairs[index].kind == kind
        )
        assert kind_minimum > safety.collision_margin_m
    reported_minimum = cast(float, result.evidence["minimum_certified_clearance_m"])
    assert reported_minimum > safety.collision_margin_m
    assert reported_minimum <= exact_minimum + 1e-12


def test_stationary_environment_violation_is_not_dropped_when_other_arm_moves(
    dual_mirror,
):
    with _preserved_configuration(dual_mirror):
        _set_arm_qpos(dual_mirror, {"left_arm": _ENVIRONMENT_WORST_QPOS[:7]})
        safety = _wide_safety(dual_mirror, gripper_motion_model="fixed_at_snapshot")
        right = dual_mirror.tcp_pose("right_arm")
        target = Pose(
            (right.position[0] + 0.01, right.position[1], right.position[2]),
            right.quaternion_xyzw,
        )

        result = xarm_certification.inspect_xarm_batch(
            dual_mirror, {"right_arm": target}, safety
        )

        assert result.status == "reject"
        assert result.reason == "path_clearance_violation"
        pair = cast(dict[str, Any], result.evidence["collision_pair"])
        assert pair["kind"] == "arm_environment"
        assert pair["arm1"] == "left_arm"


def test_fixed_snapshot_static_environment_worst_pair_matches_exact_oracle(
    dual_mirror, dual_geometry
):
    with _preserved_configuration(dual_mirror):
        _set_arm_qpos(
            dual_mirror,
            {
                "left_arm": _ENVIRONMENT_WORST_QPOS[:7],
                "right_arm": _ENVIRONMENT_WORST_QPOS[7:],
            },
        )
        safety = _wide_safety(dual_mirror, gripper_motion_model="fixed_at_snapshot")
        result = xarm_certification.inspect_xarm_batch(
            dual_mirror, _current_targets(dual_mirror), safety
        )
        exact_distances = _exact_static_distances(
            dual_geometry, dual_mirror.model, dual_mirror.data
        )
        exact_minimum, exact_index = min(exact_distances)
        exact_pair = dual_geometry.pairs[exact_index]

        assert exact_pair.kind == "arm_environment"
        assert result.status == "reject"
        assert result.evidence["minimum_certified_clearance_m"] == pytest.approx(
            exact_minimum, abs=1e-12
        )
        worst = cast(dict[str, Any], result.evidence["worst_pair"])
        assert worst["kind"] == "arm_environment"
        assert worst["geom1"] == dual_mirror.model.geom(exact_pair.geom1).name
        assert worst["geom2"] == dual_mirror.model.geom(exact_pair.geom2).name
