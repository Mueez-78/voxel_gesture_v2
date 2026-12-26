"""Procedural line icons (Pillow). No emoji, no external image assets."""
from __future__ import annotations

import math
from typing import Callable, Dict

from PIL import Image, ImageDraw

_S = 4  # supersampling for smooth edges


def _canvas(size: int):
    img = Image.new("RGBA", (size * _S, size * _S), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img)


def _finish(img: Image.Image, size: int) -> Image.Image:
    return img.resize((size, size), Image.LANCZOS)


def _line_w(size: int) -> int:
    return max(2, int(size * _S * 0.075))


def _draw_cursor(d, n, w, c):
    p = [(.28, .16), (.28, .78), (.44, .63), (.56, .86), (.66, .81), (.54, .59), (.76, .58)]
    d.line([(x * n, y * n) for x, y in p + [p[0]]], fill=c, width=w, joint="curve")


def _draw_pencil(d, n, w, c):
    p = [(.2, .8), (.26, .6), (.66, .2), (.8, .34), (.4, .74), (.2, .8)]
    d.line([(x * n, y * n) for x, y in p], fill=c, width=w, joint="curve")
    d.line([(.58 * n, .28 * n), (.72 * n, .42 * n)], fill=c, width=w)


def _draw_eraser(d, n, w, c):
    p = [(.18, .62), (.50, .22), (.80, .50), (.52, .82), (.34, .82), (.18, .62)]
    d.line([(x * n, y * n) for x, y in p], fill=c, width=w, joint="curve")
    d.line([(.34 * n, .46 * n), (.64 * n, .76 * n)], fill=c, width=w)
    d.line([(.5 * n, .84 * n), (.84 * n, .84 * n)], fill=c, width=w)


def _arc_arrow(d, n, w, c, start, end, flip=False):
    box = (.2 * n, .2 * n, .8 * n, .8 * n)
    d.arc(box, start, end, fill=c, width=w)
    a = math.radians(end)
    cx = cy = .5 * n
    r = .3 * n
    ex, ey = cx + r * math.cos(a), cy + r * math.sin(a)
    t = a + (math.pi / 2 if not flip else -math.pi / 2)
    head = .13 * n
    p1 = (ex + head * math.cos(t) - head * .6 * math.cos(a), ey + head * math.sin(t) - head * .6 * math.sin(a))
    p2 = (ex - head * math.cos(t) - head * .6 * math.cos(a), ey - head * math.sin(t) - head * .6 * math.sin(a))
    d.line([p1, (ex, ey), p2], fill=c, width=w, joint="curve")


def _draw_rotate(d, n, w, c):
    _arc_arrow(d, n, w, c, 200, 500 - 360 + 340)
    d.ellipse((.44 * n, .44 * n, .56 * n, .56 * n), outline=c, width=w)


def _draw_grid(d, n, w, c):
    for t in (.2, .4, .6, .8):
        d.line([(t * n, .2 * n), (t * n, .8 * n)], fill=c, width=max(2, w - 2))
        d.line([(.2 * n, t * n), (.8 * n, t * n)], fill=c, width=max(2, w - 2))


def _draw_undo(d, n, w, c):
    d.arc((.22 * n, .30 * n, .82 * n, .86 * n), 190, 20, fill=c, width=w)
    d.line([(.38 * n, .16 * n), (.2 * n, .38 * n), (.44 * n, .5 * n)], fill=c, width=w, joint="curve")


def _draw_redo(d, n, w, c):
    d.arc((.18 * n, .30 * n, .78 * n, .86 * n), 160, 350, fill=c, width=w)
    d.line([(.62 * n, .16 * n), (.8 * n, .38 * n), (.56 * n, .5 * n)], fill=c, width=w, joint="curve")


def _draw_settings(d, n, w, c):
    for y in (.3, .5, .7):
        d.line([(.2 * n, y * n), (.8 * n, y * n)], fill=c, width=w)
    for x, y in ((.38, .3), (.64, .5), (.44, .7)):
        d.ellipse(((x - .07) * n, (y - .07) * n, (x + .07) * n, (y + .07) * n), fill=(21, 23, 27, 255), outline=c, width=w)


def _draw_reset(d, n, w, c):
    d.arc((.2 * n, .2 * n, .8 * n, .8 * n), 40, 330, fill=c, width=w)
    d.line([(.7 * n, .12 * n), (.76 * n, .34 * n), (.54 * n, .3 * n)], fill=c, width=w, joint="curve")


def _draw_trash(d, n, w, c):
    d.line([(.22 * n, .3 * n), (.78 * n, .3 * n)], fill=c, width=w)
    d.line([(.4 * n, .3 * n), (.4 * n, .2 * n), (.6 * n, .2 * n), (.6 * n, .3 * n)], fill=c, width=w)
    d.line([(.3 * n, .3 * n), (.34 * n, .82 * n), (.66 * n, .82 * n), (.7 * n, .3 * n)], fill=c, width=w, joint="curve")


_DRAWERS: Dict[str, Callable] = {
    "cursor": _draw_cursor, "draw": _draw_pencil, "eraser": _draw_eraser, "rotate": _draw_rotate,
    "grid": _draw_grid, "undo": _draw_undo, "redo": _draw_redo, "settings": _draw_settings,
    "reset": _draw_reset, "trash": _draw_trash,
}


def icon_names():
    return list(_DRAWERS)


def make_icon(name: str, size: int = 64, color=(231, 233, 238, 255)) -> Image.Image:
    if name not in _DRAWERS:
        raise KeyError(f"unknown icon {name!r}")
    img, d = _canvas(size)
    n = size * _S
    _DRAWERS[name](d, n, _line_w(size), color)
    return _finish(img, size)
