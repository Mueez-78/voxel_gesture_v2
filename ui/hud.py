"""Top navigation bar, bottom status bar and transient toast messages."""
from __future__ import annotations

import time

from ursina import Entity, camera

from ui import theme
from ui.layout import Layout
from ui.widgets import Group, IconButton, hexc, label, rect_entity


class HUD:
    def __init__(self, ctl):
        self.ctl = ctl
        self.top = Group()
        self.bottom = Group()
        self.toast_g = Group()
        self._toast_until = 0.0
        self._toast_text = ""
        self._toast_color = theme.TEXT
        self.settings_btn = None
        self.layout = None

    # ---------------------------------------------------------------- build
    def build(self, layout: Layout) -> None:
        self.layout = layout
        for g in (self.top, self.bottom, self.toast_g):
            g.clear()
        # ---- top bar
        x0, y0, x1, y1 = layout.top
        rect_entity(self.top, layout.top, hexc(theme.PANEL))
        rect_entity(self.top, (x0, y0, x1, y0 + 0.0008), hexc(theme.BORDER), z=0.4)
        cy = (y0 + y1) / 2
        label(self.top, "VOXEL GESTURE", x0 + 0.02, cy, theme.FONT_TITLE, theme.TEXT)
        label(self.top, "v1.0", x0 + 0.205, cy - 0.001, theme.FONT_SMALL, theme.TEXT_FAINT)
        self.settings_btn = IconButton(self.top, "settings", x1 - 0.03, cy, 0.04, self.ctl.toggle_properties,
                                       "Show / hide properties panel (P)")
        self.chips = {}
        x = x1 - 0.085
        for key, width in (("fps", 0.115), ("hands", 0.13), ("camera", 0.34), ("state", 0.16)):
            dot = Entity(parent=camera.ui, model="circle", position=(x - width + 0.008, cy, 0.0), scale=0.011,
                         color=hexc(theme.TEXT_FAINT))
            self.top.add(dot)
            txt = label(self.top, "", x - width + 0.02, cy, theme.FONT_SMALL, theme.TEXT_MUTED)
            self.chips[key] = (dot, txt)
            x -= width + 0.022
        # ---- bottom bar
        bx0, by0, bx1, by1 = layout.bottom
        rect_entity(self.bottom, layout.bottom, hexc(theme.PANEL))
        rect_entity(self.bottom, (bx0, by1 - 0.0008, bx1, by1), hexc(theme.BORDER), z=0.4)
        by = (by0 + by1) / 2
        self.status_text = label(self.bottom, "", bx0 + 0.02, by, theme.FONT_SMALL, theme.TEXT_MUTED)
        self.perf_text = label(self.bottom, "", bx1 - 0.02, by, theme.FONT_SMALL, theme.TEXT_FAINT, "right")
        # ---- toast (workspace top-centre) and centred notice
        wx0, wy0, wx1, wy1 = layout.workspace
        self.toast_bg = rect_entity(self.toast_g, ((wx0 + wx1) / 2 - 0.2, wy1 - 0.058, (wx0 + wx1) / 2 + 0.2, wy1 - 0.022),
                                    hexc(theme.PANEL, 0.92), z=0.3)
        self.toast_txt = label(self.toast_g, "", (wx0 + wx1) / 2, wy1 - 0.04, theme.FONT, theme.TEXT, "center")
        self.notice_g = Group()
        self.notice_title = label(self.toast_g, "", (wx0 + wx1) / 2, (wy0 + wy1) / 2 + 0.03, 1.0, theme.TEXT, "center")
        self.notice_body = label(self.toast_g, "", (wx0 + wx1) / 2, (wy0 + wy1) / 2 - 0.02, theme.FONT, theme.TEXT_MUTED, "center")
        self.toast_bg.enabled = self.toast_txt.enabled = False
        self.refresh(self.ctl.snapshot())

    # --------------------------------------------------------------- dynamic
    def toast(self, text: str, level: str = "info", seconds: float = 2.2) -> None:
        self._toast_text = text
        self._toast_color = {"info": theme.TEXT, "warn": theme.WARN, "error": theme.ERROR}.get(level, theme.TEXT)
        self._toast_until = time.monotonic() + seconds

    def refresh(self, s: dict) -> None:
        if not self.layout:
            return
        self.settings_btn.set_state(selected=self.layout.show_properties)
        cam_col = {"ok": theme.OK, "warn": theme.WARN, "error": theme.ERROR, "idle": theme.TEXT_FAINT}[s["camera_level"]]
        self._chip("camera", s["camera_text"], cam_col)
        self._chip("hands", s["hands_text"], theme.OK if s["hands"] else theme.TEXT_FAINT)
        self._chip("fps", f"{s['ui_fps']:.0f} FPS", theme.OK if s["ui_fps"] >= 30 else theme.WARN)
        st = s["draw_state"]
        self._chip("state", st.upper(), {"Drawing": theme.ACCENT, "Painting": theme.ACCENT, "Erasing": theme.ERROR,
                                         "Rotating": theme.ACCENT, "Hand lost": theme.WARN,
                                         "Ready": theme.TEXT_MUTED}.get(st, theme.TEXT_FAINT))
        self.status_text.text = (f"Mode  {s['tool_label']}      Brush  {s['brush']}      Depth  {s['depth_text']}      "
                                 f"Hand  {s['active_hand']}      Gesture  {s['gesture_label']}")
        self.perf_text.text = s["perf_text"]
        now = time.monotonic()
        show = now < self._toast_until
        self.toast_bg.enabled = self.toast_txt.enabled = show
        if show:
            self.toast_txt.text = self._toast_text
            from ui.widgets import hexc as _h
            self.toast_txt.color = _h(self._toast_color)
        self.notice_title.text = s["notice_title"]
        self.notice_body.text = s["notice_body"]

    def _chip(self, key: str, text: str, col: str) -> None:
        dot, txt = self.chips[key]
        dot.color = hexc(col)
        txt.text = text
