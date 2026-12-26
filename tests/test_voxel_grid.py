import numpy as np
import pytest

from voxel.voxel_engine import build_mesh_arrays, traverse_cells
from voxel.voxel_grid import VoxelGrid
from voxel.voxel_materials import PALETTE, color_count


def test_snap_rounds_to_nearest_cell_centre():
    s = VoxelGrid.snap
    assert s((0.0, 0.0, 0.0)) == (0, 0, 0)
    assert s((0.49, -0.49, 0.5)) == (0, 0, 1)
    assert s((0.51, -0.51, -0.5)) == (1, -1, 0)
    assert s((2.4, 2.6, -2.6)) == (2, 3, -3)


def test_bounds_and_set_get():
    g = VoxelGrid(4)
    assert g.size == 8
    assert g.in_bounds((-4, -4, -4)) and g.in_bounds((3, 3, 3))
    assert not g.in_bounds((4, 0, 0)) and not g.in_bounds((0, -5, 0))
    assert g.set_raw((1, 2, 3), 6) and g.get((1, 2, 3)) == 5 and g.contains((1, 2, 3))
    assert g.count == 1
    assert not g.set_raw((9, 0, 0), 1)             # out of bounds refused
    assert g.get((9, 0, 0)) is None and g.get((0, 0, 0)) is None
    g.set_raw((1, 2, 3), 6)                         # same value: no double count
    assert g.count == 1
    g.set_raw((1, 2, 3), 0)
    assert g.count == 0 and not g.contains((1, 2, 3))


def test_cells_iteration_and_clear():
    g = VoxelGrid(3)
    g.set_raw((0, 0, 0), 1); g.set_raw((-3, 2, 1), 4)
    assert dict(g.cells()) == {(0, 0, 0): 0, (-3, 2, 1): 3}
    g.clear()
    assert g.count == 0 and list(g.cells()) == []


def test_invalid_extent():
    with pytest.raises(ValueError):
        VoxelGrid(0)


# --------------------------------------------------------------- traversal
@pytest.mark.parametrize("p0,p1", [
    ((0, 0, 0), (5, 0, 0)), ((0, 0, 0), (3.4, 2.2, -4.7)), ((5, 5, 5), (-4, -3, 2)),
    ((0.2, 0.3, 0.4), (0.3, 0.2, 0.1)), ((0, 0, 0), (0, 0, 0)), ((-2.5, 1.5, 0), (4.5, -3.5, 7.5))])
def test_traversal_is_gap_free_and_hits_endpoints(p0, p1):
    cells = traverse_cells(p0, p1, max_cells=1000)
    assert cells[0] == VoxelGrid.snap(p0) and cells[-1] == VoxelGrid.snap(p1)
    for a, b in zip(cells, cells[1:]):
        assert sum(abs(x - y) for x, y in zip(a, b)) == 1          # face-connected: exactly one axis, one step
    assert len(set(cells)) == len(cells)                           # no repeats


def test_traversal_cap_keeps_the_destination():
    cells = traverse_cells((0, 0, 0), (100, 0, 0), max_cells=10)
    assert len(cells) == 10 and cells[-1] == (100, 0, 0)


def test_traversal_diagonal_cell_count_is_manhattan():
    cells = traverse_cells((0, 0, 0), (4, 4, 4))
    assert len(cells) == 13       # 1 + (4+4+4) face-connected steps


# ------------------------------------------------------------------- mesh
def test_mesh_culls_hidden_faces():
    g = VoxelGrid(4)
    g.set_raw((0, 0, 0), 1)
    v, t, c, n = build_mesh_arrays(g)
    assert v.shape == (24, 3) and t.shape == (12, 3)               # 6 quads for a single cube
    g2 = VoxelGrid(4)
    for x in range(2):
        for y in range(2):
            for z in range(2):
                g2.set_raw((x, y, z), 1)
    v2, t2, *_ = build_mesh_arrays(g2)
    assert v2.shape[0] // 4 == 24                                   # 2x2x2 block: 24 exposed faces, not 48


def test_mesh_two_adjacent_cubes_share_no_internal_faces():
    g = VoxelGrid(4)
    g.set_raw((0, 0, 0), 1); g.set_raw((1, 0, 0), 1)
    v, *_ = build_mesh_arrays(g)
    assert v.shape[0] // 4 == 10


def test_mesh_colours_come_from_voxel_palette_and_are_shaded():
    g = VoxelGrid(4)
    g.set_raw((0, 0, 0), 2)           # palette index 1 = Red
    v, t, c, n = build_mesh_arrays(g)
    red = np.array(PALETTE[1][1]) / 255.0
    top = c[np.argmax(n[:, 1] > 0.5)]  # a vertex on the +y face
    assert top[:3] == pytest.approx(red, abs=1e-6) and top[3] == 1.0      # top face is full brightness
    side = c[np.argmax(n[:, 0] > 0.5)]
    assert 0 < side[0] < red[0]                                             # sides are darker, never black


def test_mesh_empty_and_indices_valid():
    v, t, c, n = build_mesh_arrays(VoxelGrid(2))
    assert len(v) == len(t) == len(c) == len(n) == 0
    g = VoxelGrid(3)
    g.set_raw((1, 1, 1), 3)
    v, t, c, n = build_mesh_arrays(g, inset=0.05)
    assert t.max() < len(v) and t.dtype == np.int32 and len(c) == len(v) == len(n)
    assert np.abs(v - np.array([1, 1, 1])).max() == pytest.approx(0.5 * 0.95)


def test_palette_contains_required_colours_in_order():
    assert [n for n, _ in PALETTE] == ["White", "Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Purple", "Pink"]
    assert color_count() == 9
