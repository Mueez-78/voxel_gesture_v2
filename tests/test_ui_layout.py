import pytest

from ui import theme
from ui.icons import icon_names, make_icon
from ui.layout import compute_layout, fit_rect


def test_layout_regions_tile_the_window_without_overlap():
    for aspect in (1.0, 1.33, 1.66, 1.78, 2.4):
        L = compute_layout(aspect, True)
        hw = aspect / 2
        assert L.top[3] == 0.5 and L.bottom[1] == -0.5
        assert L.left[0] == -hw and L.right[2] == hw
        assert L.workspace[0] == pytest.approx(L.left[2]) and L.workspace[2] == pytest.approx(L.right[0])
        assert L.workspace[1] == pytest.approx(L.bottom[3]) and L.workspace[3] == pytest.approx(L.top[1])
        assert (L.workspace[2] - L.workspace[0]) > 0 and (L.workspace[3] - L.workspace[1]) > 0


def test_hiding_properties_gives_the_space_to_the_workspace():
    a, b = compute_layout(1.7, True), compute_layout(1.7, False)
    assert b.workspace[2] == pytest.approx(0.85) and b.workspace[2] - a.workspace[2] == pytest.approx(theme.RIGHT_W)


def test_workspace_fractions_and_hit_testing():
    L = compute_layout(1.6, True)
    cu, cv, fw, fh = L.workspace_fractions()
    assert 0 < cu < 1 and 0 < cv < 1 and 0 < fw < 1 and 0 < fh < 1
    x0, y0, x1, y1 = L.workspace
    assert not L.contains_ui((x0 + x1) / 2, (y0 + y1) / 2)
    assert L.contains_ui(-0.79, 0.0) and L.contains_ui(0.79, 0.0) and L.contains_ui(0.0, 0.49) and L.contains_ui(0.0, -0.49)


def test_fit_rect_letterboxes_and_pillarboxes():
    r = fit_rect(16 / 9, (-1, -0.5, 1, 0.5))             # region 2:1, content 16:9 -> pillarbox
    assert (r[2] - r[0]) / (r[3] - r[1]) == pytest.approx(16 / 9) and r[1] == -0.5 and r[3] == 0.5
    r = fit_rect(1.0, (-1, -0.5, 1, 0.5))                 # square content in 2:1 region
    assert r[2] - r[0] == pytest.approx(1.0)
    r = fit_rect(3.0, (-0.5, -0.5, 0.5, 0.5))             # wide content in a square -> letterbox
    assert (r[2] - r[0]) == pytest.approx(1.0) and (r[3] - r[1]) == pytest.approx(1 / 3)


def test_every_toolbar_icon_renders_non_empty():
    for name in icon_names():
        img = make_icon(name, 64)
        assert img.size == (64, 64) and img.getchannel("A").getbbox() is not None, name
    assert {"cursor", "draw", "eraser", "rotate", "grid", "undo", "redo", "settings"} <= set(icon_names())
    with pytest.raises(KeyError):
        make_icon("nope")


def test_long_camera_descriptions_are_clipped_for_the_top_bar():
    pytest.importorskip("ursina")
    from core.application import _shorten
    assert _shorten("Webcam 0", 20) == "Webcam 0"
    long = "Video file 019161d2-Recording_2026-12-26_205332.mp4"
    out = _shorten(long, 20)
    assert len(out) == 20 and out.endswith("...")
