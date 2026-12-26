"""Small Ursina widget kit with the app's dark theme. Every widget takes real callbacks."""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

from ursina import Button, Entity, Text, Texture, Tooltip, camera, color, destroy

from ui import theme
from ui.icons import make_icon

_icon_cache = {}


def hexc(h: str, a: float = 1.0):
    c = color.hex(h)
    return color.rgba(c.r, c.g, c.b, a) if a != 1.0 else c


def icon_texture(name: str) -> Texture:
    t = _icon_cache.get(name)
    if t is None:
        t = _icon_cache[name] = Texture(make_icon(name, 64))
    return t


class Group:
    """Tracks entities created for one UI region so it can be rebuilt/destroyed as a unit."""

    def __init__(self) -> None:
        self.entities: List[Entity] = []

    def add(self, e):
        self.entities.append(e)
        return e

    def clear(self) -> None:
        for e in self.entities:
            destroy(e)
        self.entities.clear()

    def set_visible(self, v: bool) -> None:
        for e in self.entities:
            e.enabled = v


def rect_entity(g: Group, rect, col, z: float = 0.5) -> Entity:
    x0, y0, x1, y1 = rect
    return g.add(Entity(parent=camera.ui, model="quad", color=col,
                        position=((x0 + x1) / 2, (y0 + y1) / 2, z), scale=(x1 - x0, y1 - y0)))


def label(g: Group, text: str, x: float, y: float, size: float = theme.FONT, col: str = theme.TEXT,
          align: str = "left") -> Text:
    ox = {"left": -0.5, "center": 0.0, "right": 0.5}[align]
    t = Text(text=text, parent=camera.ui, position=(x, y, 0.0), origin=(ox, 0), scale=size, color=hexc(col))
    t.z = -0.1
    return g.add(t)


def _style(btn: Button, selected: bool, base: str = theme.PANEL_RAISED) -> None:
    btn.color = hexc(theme.SELECTED if selected else base)
    btn.highlight_color = hexc(theme.HOVER if not selected else "#24505a")
    btn.pressed_color = hexc("#2f3540")


class IconButton:
    def __init__(self, g: Group, icon: str, x: float, y: float, size: float, on_click: Callable,
                 tooltip: str = ""):
        self.button = g.add(Button(parent=camera.ui, position=(x, y, 0.2), scale=(size, size), radius=0.12,
                                   on_click=on_click))
        _style(self.button, False)
        self.icon = Entity(parent=self.button, model="quad", texture=icon_texture(icon), scale=0.62, z=-0.1,
                           color=hexc(theme.TEXT))
        g.add(self.icon)
        if tooltip:
            self.button.tooltip = Tooltip(tooltip)
            self.button.tooltip.enabled = False
            g.add(self.button.tooltip)

    def set_state(self, selected: bool = False, enabled: bool = True) -> None:
        _style(self.button, selected)
        self.icon.color = hexc(theme.ACCENT if selected else (theme.TEXT if enabled else theme.TEXT_FAINT))


class TextButton:
    def __init__(self, g: Group, text: str, x: float, y: float, w: float, h: float, on_click: Callable,
                 size: float = theme.FONT_SMALL):
        self.button = g.add(Button(parent=camera.ui, position=(x, y, 0.2), scale=(w, h), radius=0.1,
                                   on_click=on_click, text=text, text_size=size, text_color=hexc(theme.TEXT)))
        _style(self.button, False)

    def set(self, text: Optional[str] = None, selected: Optional[bool] = None, danger: bool = False) -> None:
        if text is not None:
            self.button.text = text
        if selected is not None:
            _style(self.button, selected)
        if danger:
            self.button.color = hexc("#4a2528")
            self.button.highlight_color = hexc("#5c2d31")


class Stepper:
    """[-]  value  [+]"""

    def __init__(self, g: Group, x0: float, y: float, width: float, on_minus: Callable, on_plus: Callable):
        bw = 0.032
        self.minus = TextButton(g, "-", x0 + bw / 2, y, bw, 0.028, on_minus, size=0.8)
        self.plus = TextButton(g, "+", x0 + width - bw / 2, y, bw, 0.028, on_plus, size=0.8)
        self.value = label(g, "", x0 + width / 2, y, theme.FONT, theme.TEXT, "center")

    def set(self, text: str) -> None:
        self.value.text = text


class Swatch:
    def __init__(self, g: Group, rgb: Tuple[int, int, int], number: int, x: float, y: float, w: float, h: float,
                 on_click: Callable, tooltip: str):
        self.outline = g.add(Entity(parent=camera.ui, model="quad", position=(x, y, 0.3), scale=(w + 0.009, h + 0.009),
                                    color=hexc("#ffffff"), visible=False))
        c = color.rgb32(*rgb)
        self.button = g.add(Button(parent=camera.ui, position=(x, y, 0.2), scale=(w, h), radius=0.1, color=c,
                                   highlight_color=c.tint(0.12), pressed_color=c.tint(-0.1), on_click=on_click))
        self.button.z = 0.1
        self.outline.z = 0.2
        t = Text(text=str(number), parent=camera.ui, position=(x, y, -0.2), origin=(0, 0), scale=theme.FONT_SMALL,
                 color=hexc("#101216", 0.75))
        g.add(t)
        self.button.tooltip = Tooltip(tooltip)
        self.button.tooltip.enabled = False
        g.add(self.button.tooltip)

    def set_selected(self, s: bool) -> None:
        self.outline.visible = s


def divider(g: Group, x0: float, x1: float, y: float) -> Entity:
    return rect_entity(g, (x0, y - 0.0007, x1, y + 0.0007), hexc(theme.BORDER), z=0.4)
