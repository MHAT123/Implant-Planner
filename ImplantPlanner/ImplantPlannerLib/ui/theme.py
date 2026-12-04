"""Visual language for the clinical workspace.

Pure Python (no Qt, no Slicer) so the colours, the clearance rules and the
stylesheet can be tested outside Slicer.

Design rules
------------
* Built for a dimmed operatory or reporting room: near-neutral graphite
  surfaces, no gradients, no glow, no decorative colour. Colour is reserved
  for meaning (clearance status, anatomy, the one primary action on screen).
* Status is never colour alone. Every status also has a shape (circle,
  triangle, square) and a word, so it reads on a poor monitor, in a printout
  and for colour-blind users.
* Measurements use tabular figures, one decimal, always with the unit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

# ---------------------------------------------------------------- palette --

# Surfaces, darkest to lightest. Slightly cool graphite, not pure black, so
# CBCT greys keep their contrast against the chrome around them.
BG = "#0F1113"          # window, behind viewports
SURFACE = "#16191C"     # panels
SURFACE_2 = "#1D2125"   # raised rows, inputs
SURFACE_3 = "#252A2F"   # hover, selected row
LINE = "#2C3237"        # hairlines and borders
LINE_STRONG = "#3A4148"

TEXT = "#E4E7EA"        # primary text
TEXT_2 = "#A2AAB2"      # secondary text, labels
TEXT_3 = "#6E7781"      # hints, disabled, units

# One accent, used only for the primary action and the current step.
ACCENT = "#5AA9C8"      # muted surgical blue
ACCENT_PRESSED = "#4790AD"
ON_ACCENT = "#0B1A20"

# Clearance status. Tuned to stay apart under deuteranopia (checked with a
# simulator) and to read on both dark panels and a white PDF.
SAFE = "#3DBE8B"
CAUTION = "#E3A53C"
VIOLATION = "#E5484D"
UNMEASURED = "#6E7781"

# Anatomy colours in the viewports and the tooth chart. Kept away from the
# status hues where possible; status is always shown with shape and text too.
ANATOMY = {
    "maxilla": "#E3DD90",
    "mandible": "#D4A1E6",
    "upper teeth": "#DC9565",
    "lower teeth": "#EBDFB4",
    "mandibular canal": "#F2C14E",  # nerve: yellow, the convention in most planners
    "implant": "#C9D1D9",           # titanium
    "sleeve": "#7FB7CF",
    "sinus": "#6C8CBF",
}

FONT_FAMILY = '"Segoe UI", "SF Pro Text", "Inter", "Helvetica Neue", Arial, sans-serif'
FONT_MONO = '"Cascadia Mono", "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace'

# Type scale in px (Qt stylesheets on Slicer accept px reliably on all OSes).
SIZE_CAPTION = 11
SIZE_BODY = 13
SIZE_TITLE = 15
SIZE_DISPLAY = 20

# 4 px spacing grid.
SPACE = 4

# --------------------------------------------------------------- clearance --

Status = Literal["safe", "caution", "violation", "unmeasured"]

STATUS_COLOUR = {"safe": SAFE, "caution": CAUTION, "violation": VIOLATION, "unmeasured": UNMEASURED}
STATUS_SHAPE = {"safe": "circle", "caution": "triangle", "violation": "square", "unmeasured": "ring"}
STATUS_WORD = {"safe": "Clear", "caution": "Close", "violation": "Too close", "unmeasured": "Not measured"}

# Clearance keys, in display order, as the placement engine writes them into
# PlannedImplant.clearances_mm -> (minimum: margin key in safety_margins.json or
# a fixed mm value, full label, short label for tables).
CLEARANCES = {
    "mandibular canal": ("mandibular_canal_mm", "Mandibular canal", "Canal"),
    "adjacent roots": ("adjacent_root_mm", "Adjacent roots", "Root"),
    "nearest implant": ("between_implants_mm", "Nearest implant", "Implant"),
    "bone wall": ("bone_wall_mm", "Bone wall", "Wall"),
    "bone below apex": (1.0, "Bone below apex", "Apex"),
}
# Older or alternative names, folded into the keys above (the smaller value wins).
ALIASES = {
    "adjacent root": "adjacent roots",
    "adjacent implant": "nearest implant",
    "between implants": "nearest implant",
    "buccal bone": "bone wall",
    "lingual bone": "bone wall",
}

# Within this many mm above the approved minimum the value is "Close":
# legal, but worth a second look on the cross-section.
CAUTION_BAND_MM = 1.0

_DEFAULT_MARGINS = {
    "mandibular_canal_mm": 2.0,
    "adjacent_root_mm": 1.5,
    "between_implants_mm": 3.0,
    "buccal_bone_mm": 1.0,
    "lingual_bone_mm": 1.0,
}


def load_margins(path: Optional[Path] = None) -> dict[str, float]:
    """Approved minimum distances (mm). Falls back to the approved defaults."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / "Resources" / "safety_margins.json"
    margins = dict(_DEFAULT_MARGINS)
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return margins
    for key in list(margins):
        if isinstance(data.get(key), (int, float)):
            margins[key] = float(data[key])
    return margins


def minimum_for(key: str, margins: dict[str, float]) -> float:
    rule = CLEARANCES[key][0]
    if isinstance(rule, (int, float)):
        return float(rule)
    if rule == "bone_wall_mm":
        return min(margins.get("buccal_bone_mm", 1.0), margins.get("lingual_bone_mm", 1.0))
    return margins[rule]


def normalise(measured: dict[str, float]) -> dict[str, float]:
    """Map any known key spelling onto CLEARANCES keys; keep the smallest value."""
    out: dict[str, float] = {}
    for k, v in (measured or {}).items():
        if v is None:
            continue
        key = ALIASES.get(k, k)
        if key in CLEARANCES:
            out[key] = min(out.get(key, float("inf")), float(v))
    return out


@dataclass(frozen=True)
class Clearance:
    key: str            # "mandibular canal"
    label: str          # "Canal"
    value_mm: Optional[float]
    minimum_mm: float
    status: Status
    short: str = ""     # "Canal", for table headers

    @property
    def text(self) -> str:
        if self.value_mm is None:
            return "n/a"
        return f"{self.value_mm:.1f} mm"

    @property
    def detail(self) -> str:
        if self.value_mm is None:
            return f"{self.label}: not measured (minimum {self.minimum_mm:.1f} mm)"
        return f"{self.label}: {self.value_mm:.1f} mm, minimum {self.minimum_mm:.1f} mm, {STATUS_WORD[self.status].lower()}"


def classify(value_mm: Optional[float], minimum_mm: float, band_mm: float = CAUTION_BAND_MM) -> Status:
    """Deterministic: below minimum is a violation, within band above it is caution.

    Values are rounded to 0.1 mm first, the precision shown on screen, so the
    colour always agrees with the number the clinician reads.
    """
    if value_mm is None:
        return "unmeasured"
    v = round(float(value_mm) + 0.0, 1)
    if v < minimum_mm:
        return "violation"
    if v < round(minimum_mm + band_mm, 1):
        return "caution"
    return "safe"


def clearances_for(measured: dict[str, float], margins: Optional[dict[str, float]] = None) -> list[Clearance]:
    """Every known clearance in a fixed order, measured or not."""
    margins = margins or load_margins()
    measured = normalise(measured)
    out = []
    for key, (_rule, label, short) in CLEARANCES.items():
        value = measured.get(key)
        minimum = minimum_for(key, margins)
        out.append(Clearance(key, label, value, minimum, classify(value, minimum), short))
    return out


def worst(statuses) -> Status:
    order = ["violation", "caution", "unmeasured", "safe"]
    statuses = list(statuses)
    for s in order:
        if s in statuses:
            return s
    return "unmeasured"


# --------------------------------------------------------------- stylesheet --

def stylesheet(scope: str = "#DentalWorkspace") -> str:
    """Qt stylesheet for the workspace. Scoped to one object name so it never
    restyles the rest of Slicer."""
    return _STYLE.replace("#DentalWorkspace", scope)


def _style() -> str:
    return f"""
#DentalWorkspace, #DentalWorkspace QWidget {{
    background: {SURFACE};
    color: {TEXT};
    font-family: {FONT_FAMILY};
    font-size: {SIZE_BODY}px;
}}
#DentalWorkspace QLabel {{ background: transparent; }}
#DentalWorkspace QLabel[role="caption"] {{ color: {TEXT_3}; font-size: {SIZE_CAPTION}px; font-weight: 600; letter-spacing: 0.8px; }}
#DentalWorkspace QLabel[role="label"] {{ color: {TEXT_2}; }}
#DentalWorkspace QLabel[role="title"] {{ font-size: {SIZE_TITLE}px; font-weight: 600; }}
#DentalWorkspace QLabel[role="case"] {{ font-size: {SIZE_TITLE + 1}px; font-weight: 600; }}
#DentalWorkspace QLabel[role="display"] {{ font-size: {SIZE_DISPLAY}px; font-weight: 600; }}
#DentalWorkspace QLabel[role="value"] {{ font-size: {SIZE_BODY}px; }}
#DentalWorkspace QLabel[role="site"] {{ font-size: 28px; font-weight: 600; }}
#DentalWorkspace QLabel[role="num"] {{ color: {TEXT}; font-size: {SIZE_BODY + 1}px; }}
#DentalWorkspace QLabel[role="num"][flag="caution"] {{ color: {CAUTION}; font-weight: 600; }}
#DentalWorkspace QLabel[role="num"][flag="violation"] {{ color: {VIOLATION}; font-weight: 600; }}
#DentalWorkspace QLabel[role="num"][flag="unmeasured"] {{ color: {TEXT_3}; }}
#DentalWorkspace QLabel[role="colhead"] {{ color: {TEXT_3}; font-size: {SIZE_CAPTION}px; font-weight: 600; }}
#DentalWorkspace QLabel[role="rowsel"] {{ color: {TEXT}; font-weight: 600; }}
#DentalWorkspace QLabel[role="hint"] {{ color: {TEXT_3}; font-size: {SIZE_CAPTION + 1}px; }}
#DentalWorkspace QLabel[role="body"] {{ color: {TEXT}; }}
#DentalWorkspace QLabel[role="notice"] {{ color: {TEXT_2}; background: {SURFACE_2}; border: 1px solid {LINE_STRONG};
    border-radius: 2px; padding: 8px 10px; }}
#DentalWorkspace QScrollArea {{ border: none; background: {SURFACE}; }}
#DentalWorkspace QFrame[role="sec"] {{ background: {SURFACE}; border: none; border-bottom: 1px solid {LINE}; }}
#DentalWorkspace QFrame[role="actions"] {{ background: {SURFACE}; border-top: 1px solid {LINE}; }}

#DentalWorkspace QFrame[role="header"] {{ background: {BG}; border-bottom: 1px solid {LINE}; }}
#DentalWorkspace QFrame[role="header"] QLabel, #DentalWorkspace QFrame[role="header"] StatusMark {{ background: {BG}; }}
#DentalWorkspace QFrame[role="footer"] {{ background: {BG}; border-top: 1px solid {LINE}; }}
#DentalWorkspace QFrame[role="footer"] QLabel {{ background: {BG}; }}
#DentalWorkspace QFrame[role="section"] {{ background: {SURFACE}; border: none; }}
#DentalWorkspace QFrame[role="rule"] {{ background: {LINE}; max-height: 1px; min-height: 1px; border: none; }}
#DentalWorkspace QFrame[role="row"] {{ background: {SURFACE_2}; border: 1px solid {LINE}; border-radius: 2px; }}
#DentalWorkspace QFrame[role="row"] QLabel, #DentalWorkspace QFrame[role="row"] StatusMark {{ background: transparent; }}
#DentalWorkspace QFrame[role="row"][selected="true"] {{ background: {SURFACE_3}; border: 1px solid {ACCENT}; }}

#DentalWorkspace QPushButton {{
    background: {SURFACE_2}; color: {TEXT}; border: 1px solid {LINE_STRONG};
    border-radius: 2px; padding: 6px 12px; min-height: 18px;
}}
#DentalWorkspace QPushButton:hover {{ background: {SURFACE_3}; }}
#DentalWorkspace QPushButton:disabled {{ color: {TEXT_3}; border-color: {LINE}; }}
#DentalWorkspace QPushButton[role="primary"] {{
    background: {ACCENT}; color: {ON_ACCENT}; border: 1px solid {ACCENT}; font-weight: 600;
}}
#DentalWorkspace QPushButton[role="primary"]:pressed {{ background: {ACCENT_PRESSED}; }}
#DentalWorkspace QPushButton[role="primary"]:disabled {{ background: {SURFACE_2}; color: {TEXT_3}; border-color: {LINE}; }}
#DentalWorkspace QPushButton[role="quiet"] {{ background: transparent; border: none; color: {TEXT_2}; padding: 4px 6px; }}
#DentalWorkspace QPushButton[role="quiet"]:hover {{ color: {TEXT}; }}
#DentalWorkspace QPushButton[role="nudge"] {{
    font-family: {FONT_MONO}; padding: 4px 0; min-width: 34px; max-width: 34px;
}}

#DentalWorkspace QPushButton[role="step"] {{
    background: transparent; border: none; border-bottom: 2px solid transparent; border-radius: 0;
    color: {TEXT_3}; padding: 16px 2px 14px 2px; font-weight: 600; font-size: {SIZE_BODY}px;
}}
#DentalWorkspace QFrame[role="topbar"] {{ background: {BG}; border-bottom: 1px solid {LINE}; }}
#DentalWorkspace QFrame[role="topbar"] QLabel {{ background: transparent; }}
#DentalWorkspace QFrame[role="siterow"] {{ background: transparent; border: none; border-left: 3px solid transparent;
    border-bottom: 1px solid {LINE}; }}
#DentalWorkspace QFrame[role="siterow"]:hover {{ background: {SURFACE_2}; }}
#DentalWorkspace QFrame[role="siterow"][selected="true"] {{ background: {SURFACE_3}; border-left: 3px solid {ACCENT}; }}
#DentalWorkspace QFrame[role="siterow"] QLabel {{ background: transparent; }}
#DentalWorkspace QPushButton[role="step"]:hover {{ color: {TEXT_2}; }}
#DentalWorkspace QPushButton[role="step"][state="done"] {{ color: {TEXT_2}; }}
#DentalWorkspace QPushButton[role="step"][state="current"] {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}

#DentalWorkspace QLineEdit, #DentalWorkspace QComboBox, #DentalWorkspace QDoubleSpinBox {{
    background: {SURFACE_2}; border: 1px solid {LINE_STRONG}; border-radius: 2px;
    padding: 5px 8px; selection-background-color: {ACCENT}; selection-color: {ON_ACCENT};
}}
#DentalWorkspace QLineEdit:focus, #DentalWorkspace QComboBox:focus {{ border-color: {ACCENT}; }}
#DentalWorkspace QComboBox::drop-down {{ border: none; width: 18px; }}

#DentalWorkspace QTableWidget {{
    background: {SURFACE}; border: none; gridline-color: transparent;
    selection-background-color: {SURFACE_3};
}}
#DentalWorkspace QTableWidget QWidget {{ background: transparent; }}
#DentalWorkspace QTableWidget::item {{ padding: 0 8px 0 0; border-bottom: 1px solid {LINE}; }}
#DentalWorkspace QHeaderView::section {{
    background: {SURFACE}; color: {TEXT_3}; border: none; border-bottom: 1px solid {LINE_STRONG};
    padding: 4px 8px 4px 0; font-size: {SIZE_CAPTION}px; font-weight: 600; letter-spacing: 0.8px;
}}
#DentalWorkspace QScrollBar:vertical {{ background: transparent; width: 8px; }}
#DentalWorkspace QScrollBar::handle:vertical {{ background: {LINE_STRONG}; border-radius: 2px; min-height: 24px; }}
#DentalWorkspace QScrollBar::add-line, #DentalWorkspace QScrollBar::sub-line {{ height: 0; }}
#DentalWorkspace QCheckBox {{ spacing: 8px; background: transparent; }}
#DentalWorkspace QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {LINE_STRONG}; border-radius: 3px; background: {SURFACE_2}; }}
#DentalWorkspace QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
#DentalWorkspace QCheckBox:disabled {{ color: {TEXT_3}; }}
#DentalWorkspace QProgressBar {{ background: {SURFACE_2}; border: none; border-radius: 2px; max-height: 4px; }}
#DentalWorkspace QProgressBar::chunk {{ background: {ACCENT}; border-radius: 2px; }}
"""


_STYLE = _style()
