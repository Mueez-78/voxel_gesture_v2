import math

import numpy as np
import pytest

from core.geometry import (SceneTransform, depth_from_scale, project, rot_x, rot_y, scene_rotation,
                           tan_half_fov, unproject)

TAN_H, TAN_V = tan_half_fov(52.0, 2 * math.degrees(math.atan(math.tan(math.radians(26)) / (16 / 9))))


@pytest.mark.parametrize("u,v", [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0), (0.9, 0.2), (0.13, 0.77)])
@pytest.mark.parametrize("depth", [3.0, 14.0, 20.0, 60.0])
def test_unproject_project_round_trip(u, v, depth):
    p = unproject(u, v, depth, TAN_H, TAN_V)
    assert p[2] == depth
    assert project(p, TAN_H, TAN_V) == pytest.approx((u, v), abs=1e-12)


def test_cursor_stays_under_fingertip_at_every_depth():
    """The prototype sized the plane for depth 20 but placed the cursor at 15 (error 20/15 = 1.33x)."""
    u, v = 0.8, 0.3
    screen = [project(unproject(u, v, d, TAN_H, TAN_V), TAN_H, TAN_V) for d in (5, 15, 20, 45)]
    assert all(s == pytest.approx((u, v)) for s in screen)
    # the old mapping: plane extents at depth 20, cursor depth 15 -> projects to a different pixel
    old = unproject(u, v, 20, TAN_H, TAN_V) * (15 / 20) * (20 / 15)   # same ray scaled wrongly below
    wrong = np.array([(2 * u - 1) * 20 * TAN_H, (1 - 2 * v) * 20 * TAN_V, 15.0])
    assert project(wrong, TAN_H, TAN_V)[0] != pytest.approx(u)
    assert (project(wrong, TAN_H, TAN_V)[0] - 0.5) / (u - 0.5) == pytest.approx(20 / 15)


def test_project_rejects_points_behind_camera():
    with pytest.raises(ValueError):
        project(np.array([0, 0, -1.0]), TAN_H, TAN_V)


def test_rotation_matrices_are_orthonormal_right_handed():
    for yaw, pitch in [(0, 0), (30, 20), (-120, 75), (180, -89)]:
        r = scene_rotation(yaw, pitch)
        assert r @ r.T == pytest.approx(np.eye(3), abs=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0)
    assert rot_y(90) @ np.array([1, 0, 0]) == pytest.approx([0, 0, -1])   # matches Ursina (verified in the Xvfb test)
    assert rot_x(90) @ np.array([0, 1, 0]) == pytest.approx([0, 0, 1])


def test_scene_transform_round_trip_and_snapping_consistency():
    t = SceneTransform(yaw=33, pitch=-17, zoom=1.4, pan=np.array([0.5, -0.3, 0.2]), pivot_depth=14, voxel_size=0.35)
    t.center_offset = np.array([0.7, -0.2, 0.0])
    for cell in [(0, 0, 0), (3, -4, 5), (-12, 11, -7)]:
        w = t.local_to_world(cell)
        assert t.world_to_local(w) == pytest.approx(cell, abs=1e-9)
    # the pivot (cell 0) sits at pivot + offset + pan, rotation does not move it
    assert t.local_to_world((0, 0, 0)) == pytest.approx([0.7 + 0.5, -0.2 - 0.3, 14 + 0.2])


def test_unit_cell_has_expected_world_size():
    t = SceneTransform(zoom=2.0, voxel_size=0.25)
    assert np.linalg.norm(t.local_to_world((1, 0, 0)) - t.local_to_world((0, 0, 0))) == pytest.approx(0.5)


def test_depth_from_scale_physics():
    assert depth_from_scale(0.2, 0.2, 14) == 0.0
    # hand twice as large = half the distance -> cursor moves to half of pivot depth toward the camera (clamped)
    assert depth_from_scale(0.4, 0.2, 14, half_range=100) == pytest.approx(-7.0)
    assert depth_from_scale(0.1, 0.2, 14, half_range=100) == pytest.approx(14.0)
    assert depth_from_scale(0.05, 0.2, 14, half_range=6) == 6.0        # clamped, not flung away
    assert depth_from_scale(0.0, 0.2, 14) == 0.0                         # degenerate input is safe
    assert depth_from_scale(0.4, 0.2, 14, gain=0.5, half_range=100) == pytest.approx(-3.5)
