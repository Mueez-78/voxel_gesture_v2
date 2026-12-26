import pytest

from voxel.voxel_engine import Tool, VoxelEngine
from voxel.voxel_grid import VoxelGrid
from voxel.voxel_manager import VoxelManager


def mgr(**kw):
    return VoxelManager(VoxelGrid(8), **kw)


def test_place_remove_count_and_duplicate_prevention():
    m = mgr()
    assert m.place((0, 0, 0), 5) and m.count == 1
    assert not m.place((0, 0, 0), 5)               # exact duplicate refused
    assert not m.place((0, 0, 0), 2)               # drawing over an existing voxel keeps its colour
    assert m.grid.get((0, 0, 0)) == 5
    assert m.erase((0, 0, 0)) and m.count == 0
    assert not m.erase((0, 0, 0))                  # erasing empty space is a no-op
    assert not m.place((99, 0, 0), 1)              # out of bounds refused


def test_recolor_only_changes_existing_voxels():
    m = mgr()
    assert not m.recolor((1, 1, 1), 3)
    m.place((1, 1, 1), 5)
    m.place((2, 2, 2), 5)
    assert m.recolor((1, 1, 1), 1)
    assert m.grid.get((1, 1, 1)) == 1 and m.grid.get((2, 2, 2)) == 5   # others keep their colour
    assert not m.recolor((1, 1, 1), 1)             # already that colour


def test_undo_redo_single_edits():
    m = mgr()
    m.place((0, 0, 0), 1); m.place((1, 0, 0), 2)
    assert m.count == 2 and m.can_undo and not m.can_redo
    assert m.undo() and m.count == 1 and not m.grid.contains((1, 0, 0))
    assert m.can_redo
    assert m.redo() and m.grid.get((1, 0, 0)) == 2
    assert not m.redo()
    assert m.undo() and m.undo() and m.count == 0
    assert not m.undo()


def test_stroke_is_one_undo_step_and_new_edit_clears_redo():
    m = mgr()
    m.begin_stroke()
    for x in range(5):
        m.place((x, 0, 0), 4)
    assert m.end_stroke() and m.count == 5
    assert m.undo() and m.count == 0                # whole stroke removed at once
    assert m.redo() and m.count == 5
    m.undo()
    m.place((0, 5, 0), 1)                            # new edit invalidates redo
    assert not m.can_redo


def test_undo_during_open_stroke_commits_then_undoes():
    m = mgr()
    m.begin_stroke(); m.place((0, 0, 0), 1)
    assert m.undo() and m.count == 0


def test_overwrite_and_erase_are_undoable_with_original_colours():
    m = mgr()
    m.place((0, 0, 0), 2)
    m.recolor((0, 0, 0), 7)
    m.erase((0, 0, 0))
    m.undo(); assert m.grid.get((0, 0, 0)) == 7
    m.undo(); assert m.grid.get((0, 0, 0)) == 2
    m.undo(); assert m.count == 0


def test_clear_is_undoable():
    m = mgr()
    for i in range(10):
        m.place((i % 4, i // 4, 0), i % 9)
    before = dict(m.grid.cells())
    assert m.clear() == 10 and m.count == 0 and m.clear() == 0
    assert m.undo() and dict(m.grid.cells()) == before        # colours restored exactly
    assert m.redo() and m.count == 0


def test_voxel_limit_and_history_limit():
    m = mgr(max_voxels=3, history_limit=2)
    for i in range(5):
        m.place((i, 0, 0), 1)
    assert m.count == 3 and m.limit_hit
    assert m.undo() and m.undo() and not m.undo()      # only the last 2 steps are kept
    assert m.count == 1


def test_version_bumps_only_on_real_changes():
    m = mgr()
    v0 = m.version
    m.place((0, 0, 0), 1)
    v1 = m.version
    assert v1 > v0
    m.place((0, 0, 0), 1)            # duplicate
    m.erase((5, 5, 5))               # nothing there
    assert m.version == v1


# ------------------------------------------------------------------ engine
def eng():
    return VoxelEngine(half_extent=10)


def test_engine_draw_stroke_is_continuous_and_one_undo():
    e = eng()
    e.begin_stroke()
    e.stroke_to((0, 0, 0)); e.stroke_to((6, 0, 0)); e.stroke_to((6, 4, 2))      # sudden direction changes in 3D
    e.end_stroke()
    cells = {c for c, _ in e.grid.cells()}
    assert (0, 0, 0) in cells and (6, 0, 0) in cells and (6, 4, 2) in cells
    assert e.count == 1 + 6 + 4 + 2                                          # exactly the face-connected path, no gaps/dupes
    assert e.undo() and e.count == 0


def test_engine_fast_cursor_jump_leaves_no_gap():
    e = eng()
    e.max_jump_cells = 0                    # glitch rejection off: a deliberate huge jump is still gap-free
    e.begin_stroke()
    e.stroke_to((-8, -8, 0)); e.stroke_to((7.4, 6.6, 0))       # one frame, huge jump
    e.end_stroke()
    assert e.count == 1 + 15 + 15           # (-8,-8) -> (7,7): 30 face-connected steps + the start cell
    cells = sorted(c for c, _ in e.grid.cells())
    # connected: every cell has a face neighbour in the set (except possibly isolated ends of a 1-cell stroke)
    s = set(cells)
    for c in cells:
        assert any((c[0] + dx, c[1] + dy, c[2] + dz) in s for dx, dy, dz in
                   [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])


def test_engine_staying_put_does_not_stack_voxels():
    e = eng()
    e.begin_stroke()
    for _ in range(50):
        e.stroke_to((2.1, 2.1, 2.1))
    e.end_stroke()
    assert e.count == 1


def test_engine_colour_applies_to_new_voxels_only():
    e = eng()
    e.set_color(1)
    e.begin_stroke(); e.stroke_to((0, 0, 0)); e.end_stroke()
    e.set_color(6)
    e.begin_stroke(); e.stroke_to((3, 0, 0)); e.end_stroke()
    assert e.grid.get((0, 0, 0)) == 1 and e.grid.get((3, 0, 0)) == 6          # earlier voxels keep their colour
    with pytest.raises(ValueError):
        e.set_color(9)
    e.set_color(8)
    assert e.cycle_color() == 0 and e.cycle_color(-1) == 8


def test_engine_eraser_and_paint_modes():
    e = eng()
    e.begin_stroke(); e.stroke_to((0, 0, 0)); e.stroke_to((5, 0, 0)); e.end_stroke()
    e.set_color(1)
    e.begin_stroke(); e.stroke_to((1, 0, 0), Tool.CURSOR); e.stroke_to((3, 0, 0), Tool.CURSOR); e.end_stroke()
    assert [e.grid.get((x, 0, 0)) for x in range(6)] == [5, 1, 1, 1, 5, 5]    # recolour only along the path
    e.begin_stroke(); e.stroke_to((2, 0, 0), Tool.ERASER); e.stroke_to((4, 0, 0), Tool.ERASER); e.end_stroke()
    assert e.count == 3 and not e.grid.contains((3, 0, 0))
    e.undo(); assert e.count == 6                                            # erase stroke undone
    e.undo(); assert [e.grid.get((x, 0, 0)) for x in range(6)] == [5] * 6    # recolour stroke undone


def test_engine_out_of_bounds_path_is_clipped_not_crashing():
    e = eng()
    e.begin_stroke(); e.stroke_to((0, 0, 0)); e.stroke_to((40, 0, 0)); e.end_stroke()
    assert 0 < e.count <= 20
    assert all(e.grid.in_bounds(c) for c, _ in e.grid.cells())


def test_engine_end_stroke_resets_pen_so_new_strokes_do_not_connect():
    e = eng()
    e.begin_stroke(); e.stroke_to((0, 0, 0)); e.end_stroke()
    e.begin_stroke(); e.stroke_to((5, 0, 0)); e.end_stroke()
    assert e.count == 2          # no bridge drawn between separate strokes


def test_engine_defaults():
    e = eng()
    assert e.tool is Tool.DRAW and e.color_index == 5 and e.grid_visible
