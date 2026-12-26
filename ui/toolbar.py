"""Left tool rail: Cursor, Draw, Eraser, Rotate | Grid, Undo, Redo."""
from __future__ import annotations

from ui import theme
from ui.layout import Layout
from ui.widgets import Group, IconButton, divider, hexc, rect_entity
from voxel.voxel_engine import Tool

TOOLS = [(Tool.CURSOR, "cursor", "Cursor (V) - pinch recolours the voxel under it"),
         (Tool.DRAW, "draw", "Draw (B) - pinch places voxels"),
         (Tool.ERASER, "eraser", "Eraser (E) - pinch removes voxels"),
         (Tool.ROTATE, "rotate", "Rotate (R) - drag to orbit the scene")]


class Toolbar:
    def __init__(self, ctl):
        self.ctl = ctl
        self.g = Group()
        self.tool_buttons = {}
        self.grid_btn = self.undo_btn = self.redo_btn = None

    def build(self, layout: Layout) -> None:
        self.g.clear()
        x0, y0, x1, y1 = layout.left
        rect_entity(self.g, layout.left, hexc(theme.PANEL))
        rect_entity(self.g, (x1 - 0.0008, y0, x1, y1), hexc(theme.BORDER), z=0.4)
        cx = (x0 + x1) / 2
        y = y1 - 0.045
        step = theme.BTN + 0.014
        for tool, icon, tip in TOOLS:
            self.tool_buttons[tool] = IconButton(self.g, icon, cx, y, theme.BTN,
                                                 lambda t=tool: self.ctl.set_tool(t), tip)
            y -= step
        y += step - theme.BTN / 2 - 0.004
        divider(self.g, x0 + 0.014, x1 - 0.014, y)
        y -= theme.BTN / 2 + 0.012
        self.grid_btn = IconButton(self.g, "grid", cx, y, theme.BTN, self.ctl.toggle_grid, "Toggle grid (G)")
        y -= step
        self.undo_btn = IconButton(self.g, "undo", cx, y, theme.BTN, self.ctl.undo, "Undo (Ctrl+Z)")
        y -= step
        self.redo_btn = IconButton(self.g, "redo", cx, y, theme.BTN, self.ctl.redo, "Redo (Ctrl+Y)")
        self.refresh(self.ctl.snapshot())

    def refresh(self, s: dict) -> None:
        for tool, btn in self.tool_buttons.items():
            btn.set_state(selected=(tool is s["tool"]))
        self.grid_btn.set_state(selected=s["grid_visible"])
        self.undo_btn.set_state(enabled=s["can_undo"])
        self.redo_btn.set_state(enabled=s["can_redo"])
