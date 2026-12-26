"""Right-hand properties panel: colour, voxel size, grid, view, gesture settings, scene info."""
from __future__ import annotations

from ui import theme
from ui.layout import Layout
from ui.widgets import Group, Stepper, Swatch, TextButton, divider, hexc, label, rect_entity
from voxel.voxel_materials import PALETTE


class PropertiesPanel:
    def __init__(self, ctl):
        self.ctl = ctl
        self.g = Group()
        self.swatches = []
        self.ctrl = {}

    def build(self, layout: Layout) -> None:
        self.g.clear()
        self.swatches, self.ctrl = [], {}
        if not layout.show_properties:
            return
        x0, y0, x1, y1 = layout.right
        g, c = self.g, self.ctrl
        rect_entity(g, layout.right, hexc(theme.PANEL))
        rect_entity(g, (x0, y0, x0 + 0.0008, y1), hexc(theme.BORDER), z=0.4)
        L, R = x0 + 0.016, x1 - 0.016
        W = R - L
        y = y1 - 0.024

        def header(text):
            nonlocal y
            label(g, text, L, y, theme.FONT_SMALL, theme.TEXT_FAINT)
            y -= 0.03

        def row(name, widget_factory):
            nonlocal y
            label(g, name, L, y, theme.FONT_SMALL, theme.TEXT_MUTED)
            widget_factory(y)
            y -= 0.036

        # ---- colour
        header("COLOR")
        sw_w, sw_h, gap = (W - 2 * 0.008) / 3, 0.034, 0.008
        for i, (name, rgb) in enumerate(PALETTE):
            cx = L + sw_w / 2 + (i % 3) * (sw_w + gap)
            cy = y - (i // 3) * (sw_h + gap)
            self.swatches.append(Swatch(g, rgb, i + 1, cx, cy, sw_w, sw_h, lambda i=i: self.ctl.set_color(i),
                                        f"{name} ({i + 1})"))
        y -= 3 * (sw_h + gap) - 0.002
        c["color_name"] = label(g, "", L, y, theme.FONT_SMALL, theme.TEXT)
        y -= 0.026
        divider(g, L, R, y + 0.012)
        y -= 0.012
        # ---- voxel / grid
        header("VOXEL AND GRID")
        c["size"] = None

        def size_w(yy):
            c["size"] = Stepper(g, R - 0.105, yy, 0.105, lambda: self.ctl.change_voxel_size(-1), lambda: self.ctl.change_voxel_size(1))
        row("Size", size_w)

        def grid_w(yy):
            c["grid"] = TextButton(g, "", R - 0.0525, yy, 0.105, 0.03, self.ctl.toggle_grid)
        row("Grid", grid_w)
        c["extent"] = label(g, "", L, y, theme.FONT_SMALL, theme.TEXT_FAINT)
        y -= 0.026
        divider(g, L, R, y + 0.012)
        y -= 0.012
        # ---- view
        header("VIEW")

        def zoom_w(yy):
            c["zoom"] = Stepper(g, R - 0.105, yy, 0.105, lambda: self.ctl.zoom(-1), lambda: self.ctl.zoom(1))
        row("Zoom", zoom_w)

        def overlay_w(yy):
            c["overlay"] = TextButton(g, "", R - 0.0525, yy, 0.105, 0.03, self.ctl.cycle_overlay)
        row("Feed", overlay_w)

        def skel_w(yy):
            c["skeleton"] = TextButton(g, "", R - 0.0525, yy, 0.105, 0.03, self.ctl.toggle_skeleton)
        row("Skeleton", skel_w)

        def reset_w(yy):
            c["reset"] = TextButton(g, "Reset", R - 0.0525, yy, 0.105, 0.03, self.ctl.reset_view)
        row("View", reset_w)
        divider(g, L, R, y + 0.014)
        y -= 0.010
        # ---- gestures
        header("GESTURES")

        def smooth_w(yy):
            c["smooth"] = TextButton(g, "", R - 0.0525, yy, 0.105, 0.03, self.ctl.toggle_smoothing)
        row("Smoothing", smooth_w)

        def sens_w(yy):
            c["sens"] = TextButton(g, "", R - 0.0525, yy, 0.105, 0.03, self.ctl.cycle_sensitivity)
        row("Pinch", sens_w)

        def depth_w(yy):
            c["depth"] = TextButton(g, "", R - 0.0525, yy, 0.105, 0.03, self.ctl.toggle_depth)
        row("Depth", depth_w)

        def recenter_w(yy):
            c["recenter"] = TextButton(g, "Recenter", R - 0.0525, yy, 0.105, 0.03, self.ctl.recenter_depth)
        row("Origin", recenter_w)

        def hand_w(yy):
            c["handed"] = TextButton(g, "", R - 0.0525, yy, 0.105, 0.03, self.ctl.swap_hands)
        row("Draw hand", hand_w)
        divider(g, L, R, y + 0.014)
        y -= 0.010
        # ---- scene
        header("SCENE")
        c["count"] = label(g, "", L, y, theme.FONT, theme.TEXT)
        y -= 0.028
        c["history"] = label(g, "", L, y, theme.FONT_SMALL, theme.TEXT_MUTED)
        y -= 0.036
        c["clear"] = TextButton(g, "Clear scene", L + W / 2, y, W, 0.03, self.ctl.clear_scene)
        self.refresh(self.ctl.snapshot())

    def refresh(self, s: dict) -> None:
        if not self.ctrl:
            return
        c = self.ctrl
        for i, sw in enumerate(self.swatches):
            sw.set_selected(i == s["color_index"])
        c["color_name"].text = f"{PALETTE[s['color_index']][0]}"
        c["size"].set(f"{s['voxel_size']:.2f}")
        c["grid"].set("Visible" if s["grid_visible"] else "Hidden", selected=s["grid_visible"])
        c["extent"].text = f"{s['grid_cells']} cells per axis, snapped"
        c["zoom"].set(f"{s['zoom'] * 100:.0f}%")
        c["overlay"].set(s["overlay_text"], selected=s["overlay_text"] != "Off")
        c["skeleton"].set("On" if s["skeleton"] else "Off", selected=s["skeleton"])
        c["smooth"].set("On" if s["smoothing"] else "Off", selected=s["smoothing"])
        c["sens"].set(s["sensitivity"])
        c["depth"].set("On" if s["depth_on"] else "Off", selected=s["depth_on"])
        c["handed"].set(s["draw_hand_text"])
        c["count"].text = f"{s['voxel_count']:,} / {s['max_voxels']:,} voxels"
        c["history"].text = f"Undo {s['undo_steps']}   Redo {s['redo_steps']}"
        c["clear"].set("Confirm clear?" if s["clear_pending"] else "Clear scene", danger=s["clear_pending"])
