"""Design tokens: a dark, low-contrast workspace with a single cyan accent."""
from __future__ import annotations

BG = "#0d0e11"          # window / workspace letterbox
PANEL = "#15171b"       # bars and panels
PANEL_RAISED = "#1c1f25"  # buttons at rest
BORDER = "#2a2e36"      # 1px separators
HOVER = "#262a32"
SELECTED = "#1d3a42"    # selected tool background (cyan at low strength)
ACCENT = "#3fd0e0"      # sole accent colour
TEXT = "#e7e9ee"
TEXT_MUTED = "#8a909c"
TEXT_FAINT = "#5b616c"
OK = "#4cc38a"
WARN = "#e8b34a"
ERROR = "#e5646a"

# metrics in Ursina UI units (window height == 1.0)
TOP_H = 0.056
BOTTOM_H = 0.036
LEFT_W = 0.074
RIGHT_W = 0.235
PAD = 0.012
BTN = 0.048
FONT_TITLE = 0.95
FONT = 0.72
FONT_SMALL = 0.62
