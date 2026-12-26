"""Screen layout maths (pure; unit-tested). All units are Ursina UI units (window height = 1)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from ui import theme

Rect = Tuple[float, float, float, float]  # x0, y0, x1, y1  (y up)


@dataclass(frozen=True)
class Layout:
    aspect: float
    top: Rect
    bottom: Rect
    left: Rect
    right: Rect
    workspace: Rect
    show_properties: bool

    def workspace_fractions(self) -> Tuple[float, float, float, float]:
        """Workspace as fractions of the window: (centre_u, centre_v, width, height), v down."""
        x0, y0, x1, y1 = self.workspace
        half_w = self.aspect / 2.0
        cu = ((x0 + x1) / 2.0 + half_w) / self.aspect
        cv = 0.5 - (y0 + y1) / 2.0
        return cu, cv, (x1 - x0) / self.aspect, (y1 - y0)

    def contains_ui(self, x: float, y: float) -> bool:
        """True if (x, y) lies on a bar/panel (not on the 3D workspace)."""
        return not (self.workspace[0] <= x <= self.workspace[2] and self.workspace[1] <= y <= self.workspace[3])


def compute_layout(aspect: float, show_properties: bool = True) -> Layout:
    hw = aspect / 2.0
    top = (-hw, 0.5 - theme.TOP_H, hw, 0.5)
    bottom = (-hw, -0.5, hw, -0.5 + theme.BOTTOM_H)
    left = (-hw, bottom[3], -hw + theme.LEFT_W, top[1])
    rw = theme.RIGHT_W if show_properties else 0.0
    right = (hw - rw, bottom[3], hw, top[1])
    workspace = (left[2], bottom[3], right[0] if show_properties else hw, top[1])
    return Layout(aspect, top, bottom, left, right, workspace, show_properties)


def fit_rect(content_aspect: float, region: Rect) -> Rect:
    """Largest rectangle with ``content_aspect`` (w/h) centred in ``region`` (letterbox/pillarbox)."""
    x0, y0, x1, y1 = region
    w, h = x1 - x0, y1 - y0
    if w / h > content_aspect:
        nw = h * content_aspect
        cx = (x0 + x1) / 2
        return (cx - nw / 2, y0, cx + nw / 2, y1)
    nh = w / content_aspect
    cy = (y0 + y1) / 2
    return (x0, cy - nh / 2, x1, cy + nh / 2)


def fit_window_size(width: int, height: int, screen_w: int, screen_h: int,
                    margin_x: int = 40, margin_y: int = 110) -> Tuple[int, int]:
    """Shrink ``width x height`` (keeping its aspect ratio) to fit a ``screen_w x screen_h`` desktop.

    The margins leave room for the OS title bar and task bar.  Never enlarges the window.
    """
    k = min(1.0, (screen_w - margin_x) / width, (screen_h - margin_y) / height)
    if k >= 1.0:
        return width, height
    return max(640, int(width * k)), max(400, int(height * k))
