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
        y = y1 - 0.022
        PITCH, BH = 0.033, 0.028       # row pitch and control height (window height = 1)

        def header(text):
            nonlocal y
            label(g, text, L, y, theme.FONT_SMALL, theme.TEXT_FAINT)
            y -= 0.025

        def row(name, make, tip=None):
            nonlocal y
            label(g, name, L, y, theme.FONT_SMALL, theme.TEXT_MUTED)
            make(y)
            y -= PITCH

        def sep():
            nonlocal y
            divider(g, L, R, y + 0.010)
            y -= 0.012

        def btn(key, cb, text=""):
            return lambda yy: c.__setitem__(key, TextButton(g, text, R - 0.0525, yy, 0.105, BH, cb))

        def stepper(key, minus, plus):
            return lambda yy: c.__setitem__(key, Stepper(g, R - 0.105, yy, 0.105, minus, plus))

        # ---- colour: 9 swatches in two rows
        header("COLOR")
        cols, gap = 5, 0.006
        sw_w, sw_h = (W - (cols - 1) * gap) / cols, 0.03
        for i, (name, rgb) in enumerate(PALETTE):
            cx = L + sw_w / 2 + (i % cols) * (sw_w + gap)
            cy = y - (i // cols) * (sw_h + gap)
            self.swatches.append(Swatch(g, rgb, i + 1, cx, cy, sw_w, sw_h, lambda i=i: self.ctl.set_color(i),
                                        f"{name} ({i + 1})"))
        y -= 2 * (sw_h + gap) - 0.004
        c["color_name"] = label(g, "", L, y, theme.FONT_SMALL, theme.TEXT)
        y -= 0.024
        sep()
        # ---- drawing
        header("DRAWING")
        row("Brush", stepper("brush", lambda: self.ctl.change_brush(-1), lambda: self.ctl.change_brush(1)))
        row("Voxel size", stepper("size", lambda: self.ctl.change_voxel_size(-1), lambda: self.ctl.change_voxel_size(1)))
        row("Stabilise", btn("stabilise", self.ctl.cycle_stabilise))
        row("Interpolate", btn("interp", self.ctl.toggle_interpolation))
        row("Guides", btn("guides", self.ctl.toggle_guides))
        sep()
        # ---- view
        header("VIEW")
        c["extent"] = label(g, "", R, y + 0.025, theme.FONT_SMALL, theme.TEXT_FAINT, "right")
        row("Grid", btn("grid", self.ctl.toggle_grid))
        row("Zoom", stepper("zoom", lambda: self.ctl.zoom(-1), lambda: self.ctl.zoom(1)))
        row("Feed", btn("overlay", self.ctl.cycle_overlay))
        row("Skeleton", btn("skeleton", self.ctl.toggle_skeleton))
        row("View", btn("reset", self.ctl.reset_view, "Reset"))
        sep()
        # ---- gestures
        header("GESTURES")
        row("Smoothing", btn("smooth", self.ctl.toggle_smoothing))
        row("Pinch", btn("sens", self.ctl.cycle_sensitivity))
        row("Depth", btn("depth", self.ctl.cycle_depth_mode))
        row("Origin", btn("recenter", self.ctl.recenter_depth, "Recenter"))
        row("Draw hand", btn("handed", self.ctl.swap_hands))
        sep()
        # ---- scene
        header("SCENE")
        c["count"] = label(g, "", L, y, theme.FONT, theme.TEXT)
        y -= 0.026
        c["history"] = label(g, "", L, y, theme.FONT_SMALL, theme.TEXT_MUTED)
        y -= 0.032
        c["clear"] = TextButton(g, "Clear scene", L + W / 2, y, W, BH, self.ctl.clear_scene)
        self.bottom_y = y - BH / 2          # lowest used y (tests assert the panel does not overflow)
        self.refresh(self.ctl.snapshot())

    def refresh(self, s: dict) -> None:
        if not self.ctrl:
            return
        c = self.ctrl
        for i, sw in enumerate(self.swatches):
            sw.set_selected(i == s["color_index"])
        c["color_name"].text = f"{PALETTE[s['color_index']][0]}"
        c["size"].set(f"{s['voxel_size']:.2f}")
        c["brush"].set(f"{s['brush']}")
        c["stabilise"].set(s["stabilise"])
        c["interp"].set(s["interpolation"], selected=s["interpolation"] == "Connected")
        c["guides"].set("On" if s["guides"] else "Off", selected=s["guides"])
        c["grid"].set("Visible" if s["grid_visible"] else "Hidden", selected=s["grid_visible"])
        c["extent"].text = f"{s['grid_cells']} cells / axis"
        c["zoom"].set(f"{s['zoom'] * 100:.0f}%")
        c["overlay"].set(s["overlay_text"], selected=s["overlay_text"] != "Off")
        c["skeleton"].set("On" if s["skeleton"] else "Off", selected=s["skeleton"])
        c["smooth"].set("On" if s["smoothing"] else "Off", selected=s["smoothing"])
        c["sens"].set(s["sensitivity"])
        c["depth"].set(s["depth_text"], selected=s["depth_on"])
        c["handed"].set(s["draw_hand_text"])
        c["count"].text = f"{s['voxel_count']:,} / {s['max_voxels']:,} voxels"
        c["history"].text = f"Undo {s['undo_steps']}   Redo {s['redo_steps']}"
        c["clear"].set("Confirm clear?" if s["clear_pending"] else "Clear scene", danger=s["clear_pending"])
