"""Ground on a supported roof can be removed without taking roads or terrain with it."""

import numpy as np
import pytest

from msam3.backends import MODELS
from msam3.config import load_settings
from msam3.pointcloud.postprocess import _repair_roof_surfaces, apply_postprocess


def scene(slope):
    """Known roof surrounding a Ground patch, plus ground, a terrace and a below-roof road."""
    grid = np.arange(-2.0, 2.01, 0.15)
    roof = np.array([[x, y, 4.0 + slope * x] for x in grid for y in grid], np.float32)
    roof_normal = np.array([-slope, 0, 1], np.float32)
    roof_normal /= np.linalg.norm(roof_normal)
    hole = (np.abs(roof[:, 0]) < 0.65) & (np.abs(roof[:, 1]) < 0.65)
    nearby_ground = np.array(
        [
            [x, y, z]
            for x in np.arange(2.3, 3.8, 0.15)
            for y in np.arange(-1.0, 1.0, 0.15)
            for z in (4.0 + slope * x,)
        ],
        np.float32,
    )
    outside = np.arange(-5.0, 5.1, 0.25)
    terrain = np.array(
        [[x, y, 0.0] for x in outside for y in outside if abs(x) > 2.5 or abs(y) > 2.5],
        np.float32,
    )
    road = np.array(
        [
            [x, y, 1.5 + slope * x]
            for x in np.arange(-0.4, 0.4, 0.15)
            for y in np.arange(-0.4, 0.4, 0.15)
        ],
        np.float32,
    )
    points = np.vstack((roof, nearby_ground, terrain, road))
    normals = np.tile(roof_normal, (len(points), 1))
    terrain_start = len(roof) + len(nearby_ground)
    normals[terrain_start : terrain_start + len(terrain)] = (0, 0, 1)
    return points, normals, hole, len(roof), len(road)


@pytest.mark.parametrize("model", ["sam3", "flurseg"])
@pytest.mark.parametrize("slope", [0.0, 0.75])
@pytest.mark.parametrize("tilt", [0, 30])
def test_ground_inside_flat_or_pitched_roof_only(model, slope, tilt):
    backend = MODELS[model]
    classes = backend.classes()
    cfg = backend.apply_profile(load_settings(), classes).postprocess
    points, normals, hole, roof_count, road_count = scene(slope)
    labels = np.full(len(points), 2, np.uint8)
    labels[:roof_count] = np.where(hole, 2, 6)
    labels[-road_count:] = 71 if model == "flurseg" else 11
    before = labels.copy()
    yaw = np.deg2rad(tilt)
    rotation = np.array(
        [[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]], np.float32
    )

    counts = _repair_roof_surfaces(
        points @ rotation.T, labels, normals @ rotation.T, classes, cfg, 256, rotation[:, 2]
    )

    assert counts == {2: hole.sum()}
    np.testing.assert_array_equal(labels[:roof_count], 6)
    # This includes adjacent Ground at roof elevation, the lower terrain, and every road point.
    np.testing.assert_array_equal(labels[roof_count:], before[roof_count:])


def test_ground_stays_ground_when_same_plane_has_no_lower_terrain():
    backend = MODELS["sam3"]
    classes = backend.classes()
    cfg = backend.apply_profile(load_settings(), classes).postprocess
    points, normals, hole, roof_count, _ = scene(0.0)
    labels = np.where(hole, 2, 6).astype(np.uint8)
    before = labels.copy()

    counts = _repair_roof_surfaces(
        points[:roof_count], labels, normals[:roof_count], classes, cfg, 256
    )

    assert not counts
    np.testing.assert_array_equal(labels, before)


def test_roof_filter_at_end_keeps_surrounding_pavement(tmp_path):
    backend = MODELS["flurseg"]
    classes = backend.classes()
    cfg = backend.apply_profile(load_settings(), classes).postprocess
    points, normals, hole, roof_count, road_count = scene(0.0)
    labels = np.full(len(points), 2, np.uint8)
    labels[:roof_count] = np.where(hole, 2, 6)
    points[-road_count:, 0] += 6.0
    points[-road_count:, 2] = 0.0
    labels[-road_count:] = 71
    shares = np.ones(len(points), np.float32)
    baseline = cfg.model_copy(deep=True)
    baseline.building.enabled = False

    before = apply_postprocess(
        points, labels, shares, classes, baseline, tmp_path / "before", 512, normals=normals
    )
    after = apply_postprocess(
        points, labels, shares, classes, cfg, tmp_path / "after", 512, normals=normals
    )

    changed = before != after
    assert np.any(changed[:roof_count] & hole)
    assert np.all(before[changed] == 2)
    assert np.all(after[changed] == 6)
    np.testing.assert_array_equal(after[roof_count:], before[roof_count:])
    np.testing.assert_array_equal(after[-road_count:], 71)


@pytest.mark.parametrize("model", ["flurseg", "sam3"])
@pytest.mark.parametrize("slope", [0.0, 0.55])
def test_large_enclosed_roof_gap_uses_all_dem_classes_and_preserves_vegetation(model, slope):
    backend = MODELS[model]
    classes = backend.classes()
    cfg = backend.apply_profile(load_settings(), classes).postprocess
    grid = np.arange(-5.8, 5.9, 0.2)
    roof = np.array([[x, y, 8.0 + slope * x] for x in grid for y in grid], np.float32)
    hole = np.all(np.abs(roof[:, :2]) < 3.8, axis=1)
    veg = hole & (np.abs(roof[:, 0]) < 0.5) & (np.abs(roof[:, 1]) < 0.5)
    terrain = np.array(
        [[x, y, 0.0] for x in np.arange(-9, 9.1, 0.25) for y in (-7.0, -8.0, 7.0, 8.0)],
        np.float32,
    )
    # Below the same footprint, and adjacent at roof height, remain original surfaces.
    lower = roof[hole][::5].copy()
    lower[:, 2] -= 2.5
    next_door = np.array(
        [[x, y, 8.0 + slope * x] for x in (6.4, 6.6) for y in np.arange(-2, 2.1, 0.2)], np.float32
    )
    points = np.vstack((roof, terrain, lower, next_door))
    roof_normal = np.array([-slope, 0, 1], np.float32)
    roof_normal /= np.linalg.norm(roof_normal)
    normals = np.tile(roof_normal, (len(points), 1))
    # Imperfect normals on the mislabelled points must not stop a confirmed roof gap.
    normals[np.flatnonzero(hole)] = (1, 0, 0)
    labels = np.full(len(points), 2, np.uint8)
    labels[: len(roof)] = 6
    dem_codes = (2, 71, 74, 75, 82) if model == "flurseg" else (2, 11, 73, 74, 75, 82)
    moved = np.flatnonzero(hole & ~veg)
    labels[moved] = np.resize(dem_codes, len(moved))
    labels[np.flatnonzero(veg)] = 3
    labels[np.flatnonzero(veg & (roof[:, 0] >= 0))] = 5
    labels[-len(next_door) :] = dem_codes[1]
    before = labels.copy()

    counts = _repair_roof_surfaces(points, labels, normals, classes, cfg, 512)

    assert sum(counts.values()) == len(moved)
    assert set(counts) == set(dem_codes)
    np.testing.assert_array_equal(np.flatnonzero(before != labels), moved)
    np.testing.assert_array_equal(labels[moved], 6)


def test_gable_faces_are_verified_at_their_own_heights():
    backend = MODELS["sam3"]
    classes = backend.classes()
    cfg = backend.apply_profile(load_settings(), classes).postprocess
    axis = np.arange(-5.0, 5.01, 0.2)
    roof = np.array([[x, y, 8 - 0.6 * abs(x)] for x in axis for y in axis], np.float32)
    hole = (np.abs(np.abs(roof[:, 0]) - 2.7) < 1.1) & (np.abs(roof[:, 1]) < 2.0)
    lower = roof[hole].copy()
    lower[:, 2] -= 1.5
    terrain = np.array(
        [[x, y, 0.0] for x in np.arange(-8, 8.1, 0.25) for y in (-6.0, -7.0, 6.0, 7.0)],
        np.float32,
    )
    points = np.vstack((roof, lower, terrain))
    normals = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (len(points), 1))
    normals[: len(roof), 0] = 0.6 * np.sign(roof[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    normals[np.flatnonzero(hole)] = (0, 1, 0)
    labels = np.full(len(points), 11, np.uint8)
    labels[: len(roof)] = np.where(hole, 73, 6)

    assert _repair_roof_surfaces(points, labels, normals, classes, cfg, 512) == {73: hole.sum()}
    np.testing.assert_array_equal(labels[: len(roof)], 6)
    np.testing.assert_array_equal(labels[len(roof) :], 11)


@pytest.mark.parametrize("model", ["flurseg", "sam3"])
@pytest.mark.parametrize("slope", [0.0, 0.45])
def test_roof_mislabelled_to_the_edge_does_not_spread_to_adjacent_pavement(model, slope):
    backend = MODELS[model]
    classes = backend.classes()
    cfg = backend.apply_profile(load_settings(), classes).postprocess
    axis = np.arange(-3.0, 3.01, 0.15)
    roof = np.array([[x, y, 6.0 + slope * x] for x in axis for y in axis], np.float32)
    pavement = np.array(
        [[x, y, 6.0 + slope * x] for x in np.arange(-4.5, -3.34, 0.15) for y in axis],
        np.float32,
    )
    outside = np.arange(-9, 9.1, 0.2)
    terrain = np.array(
        [[x, y, 0.0] for x in outside for y in outside if abs(x) > 5.5 or abs(y) > 3.5],
        np.float32,
    )
    points = np.vstack((roof, pavement, terrain))
    normal = np.array([-slope, 0, 1], np.float32)
    normals = np.tile(normal / np.linalg.norm(normal), (len(points), 1))
    normals[len(roof) + len(pavement) :] = (0, 0, 1)
    hole = roof[:, 0] < -0.3
    road_code = 71 if model == "flurseg" else 11
    labels = np.full(len(points), road_code, np.uint8)
    labels[: len(roof)] = np.where(hole, 2, 6)
    labels[0] = 3
    hole[0] = False

    assert _repair_roof_surfaces(points, labels, normals, classes, cfg, 512) == {2: hole.sum()}
    assert labels[0] == 3
    np.testing.assert_array_equal(labels[1 : len(roof)], 6)
    np.testing.assert_array_equal(labels[len(roof) :], road_code)


def test_roof_filter_preserves_a_road_above_an_excavation():
    backend = MODELS["flurseg"]
    classes = backend.classes()
    cfg = backend.apply_profile(load_settings(), classes).postprocess
    axis = np.arange(-10.0, 10.01, 0.2)
    road = np.array([[x, y, 3.0] for x in axis if x >= -3.0 for y in axis], np.float32)
    pit = np.array([[x, y, 0.0] for x in axis if x < -3.0 for y in axis], np.float32)
    points = np.vstack((road, pit))
    normals = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (len(points), 1))
    labels = np.full(len(points), 2, np.uint8)
    labels[: len(road)] = 71
    edge = (np.abs(road[:, 0] + 1.0) < 1.2) & (np.abs(road[:, 1]) < 3.0)
    gap = np.abs(road[:, 1]) < 0.8
    # Image voting can mistakenly mark parts of the road by the pit as Building.
    labels[np.flatnonzero(edge & ~gap)] = 6
    before = labels.copy()

    assert not _repair_roof_surfaces(points, labels, normals, classes, cfg, 512)
    np.testing.assert_array_equal(labels, before)


def test_ground_inside_a_vegetation_ring_uses_the_confirmed_roof_patch():
    backend = MODELS["flurseg"]
    classes = backend.classes()
    cfg = backend.apply_profile(load_settings(), classes).postprocess
    axis = np.arange(-5.0, 5.01, 0.15)
    roof = np.array([[x, y, 8.0] for x in axis for y in axis], np.float32)
    outside = np.arange(-9, 9.1, 0.3)
    terrain = np.array(
        [[x, y, 0.0] for x in outside for y in outside if abs(x) > 5.5 or abs(y) > 5.5],
        np.float32,
    )
    points = np.vstack((roof, terrain))
    normals = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (len(points), 1))
    labels = np.full(len(points), 2, np.uint8)
    labels[np.flatnonzero(roof[:, 0] > 1.5)] = 6
    radius = np.linalg.norm(roof[:, :2] - [-0.5, 0], axis=1)
    ring = np.flatnonzero((radius >= 0.55) & (radius < 1.05))
    labels[ring] = 3
    island = np.flatnonzero(radius < 0.55)
    # Small raised roof covering can also be assigned Ground by image voting.
    points[island, 2] += 0.42

    _repair_roof_surfaces(points, labels, normals, classes, cfg, 512)

    np.testing.assert_array_equal(labels[island], 6)
    np.testing.assert_array_equal(labels[ring], 3)
    np.testing.assert_array_equal(labels[len(roof) :], 2)
