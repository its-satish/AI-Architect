"""Colour palettes, size presets and typography settings."""
from __future__ import annotations

import colorsys
from dataclasses import dataclass, field

TEXT_COLOR = "#111111"

# --------------------------------------------------------------- palettes --
# fills: light -> deeper. stroke: None means "darken each fill".
PALETTES: dict[str, dict] = {
    "mist-blue": {"name": "Mist Blue", "kind": "single",
                  "fills": ["#EEF3F9", "#DCE6F2", "#C5D5EA", "#A9C1DE", "#8AA9CF"],
                  "stroke": "#4A6A92", "accent": "#B45309"},
    "sage": {"name": "Sage", "kind": "single",
             "fills": ["#F0F4EF", "#DFE8DC", "#C8D8C3", "#ADC5A6", "#8FAF86"],
             "stroke": "#54704C", "accent": "#9A3412"},
    "sand": {"name": "Sand", "kind": "single",
             "fills": ["#FAF6EF", "#F1E8D8", "#E5D5BA", "#D6BF98", "#C4A676"],
             "stroke": "#7D6440", "accent": "#1D4ED8"},
    "lavender": {"name": "Lavender", "kind": "single",
                 "fills": ["#F4F2F9", "#E6E1F2", "#D3CAE7", "#BCAFDA", "#A291CB"],
                 "stroke": "#5E4E8A", "accent": "#B45309"},
    "teal-mist": {"name": "Teal Mist", "kind": "single",
                  "fills": ["#EEF6F5", "#D8EBE8", "#BCDCD7", "#9CCBC4", "#79B7AE"],
                  "stroke": "#3F7D75", "accent": "#B91C1C"},
    "graphite": {"name": "Graphite", "kind": "single",
                 "fills": ["#F7F7F7", "#E8E8E8", "#D4D4D4", "#BDBDBD", "#A3A3A3"],
                 "stroke": "#525252", "accent": "#111111"},
    "tol-pale": {"name": "Tol Pale", "kind": "multi",
                 "fills": ["#BBCCEE", "#CCEEFF", "#CCDDAA", "#EEEEBB", "#FFCCCC", "#DDDDDD"],
                 "stroke": None, "accent": "#B91C1C"},
    "tol-light": {"name": "Tol Light", "kind": "multi",
                  "fills": ["#77AADD", "#99DDFF", "#44BB99", "#BBCC33", "#EEDD88", "#EE8866", "#FFAABB"],
                  "stroke": None, "accent": "#111111"},
    "okabe-ito-soft": {"name": "Okabe-Ito Soft", "kind": "multi",
                       "fills": ["#F8E2B3", "#CCE8F8", "#B3E2D5", "#FBF7C6", "#B3D5EA", "#F2CFB3", "#F0D7E6"],
                       "stroke": None, "accent": "#B91C1C"},
    "paper-pastel": {"name": "Paper Pastel", "kind": "multi",
                     "fills": ["#DCE8F5", "#E3F0DC", "#FBE9D0", "#EDE3F3", "#F8DEDE", "#E6E6E6"],
                     "stroke": None, "accent": "#B91C1C"},
    "nordic-frost": {"name": "Nordic Frost", "kind": "multi",
                     "fills": ["#DDE6EE", "#D5E6E5", "#E9E4D4", "#E7D9DE", "#DCDCE8"],
                     "stroke": None, "accent": "#9A3412"},
    "duo-blue-amber": {"name": "Duo Blue–Amber", "kind": "multi",
                       "fills": ["#DCE6F2", "#F6E3C3", "#A9C1DE", "#E8C48E"],
                       "stroke": None, "accent": "#B91C1C"},
}
DEFAULT_PALETTE = "tol-pale"

# More colours per palette (user request 2026-11-23: 8+ modules repeated colours). Appended after the
# original fills, so figures with few modules look exactly as before.
_EXTRA_FILLS = {
    "tol-pale": ["#E1D0EC", "#C9E8DA", "#F5DDC2", "#D5DCF0", "#E8E3C8", "#F0D3E4"],
    "tol-light": ["#AAAA00", "#DDDDDD", "#C2A5CF", "#A6DBA0", "#F1B6DA"],
    "okabe-ito-soft": ["#D9D9D9", "#C8C2E8", "#E6EFC2", "#F5C9C9", "#C2E0E0"],
    "paper-pastel": ["#D6EEF0", "#F3EBC8", "#E2DDF5", "#DDEEE4", "#F6E0EC", "#E9E1D6"],
    "nordic-frost": ["#E3DCEB", "#D9E8D9", "#EEDFD5", "#D3E2EC", "#E8E8D8"],
    "duo-blue-amber": ["#C5D5EA", "#F1D7A8", "#8AA9CF", "#DDB577"],
}
for _pid, _extra in _EXTRA_FILLS.items():
    PALETTES[_pid]["fills"] = PALETTES[_pid]["fills"] + _extra


def _extend_single(fills: list[str]) -> list[str]:
    """Single-hue palettes: the in-between shades come after the originals (9 fills in all)."""
    def mid(a, b):
        ra, rb = _hex_to_rgb(a), _hex_to_rgb(b)
        return _rgb_to_hex(tuple((x + y) / 2 for x, y in zip(ra, rb)))
    return fills + [mid(a, b) for a, b in zip(fills[1:], fills[2:])] + [shade(fills[-1], -0.08)]


def _hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore


def _rgb_to_hex(rgb) -> str:
    return "#" + "".join(f"{max(0, min(255, round(c * 255))):02X}" for c in rgb)


def shade(h: str, lightness_delta: float) -> str:
    """Lighten (+) or darken (-) a colour in HLS space."""
    r, g, b = _hex_to_rgb(h)
    hh, ll, ss = colorsys.rgb_to_hls(r, g, b)
    ll = max(0.0, min(1.0, ll + lightness_delta))
    return _rgb_to_hex(colorsys.hls_to_rgb(hh, ll, ss))


def mix(a: str, b: str, t: float) -> str:
    """Blend colour a toward b by t (0..1)."""
    ra, rb = _hex_to_rgb(a), _hex_to_rgb(b)
    return _rgb_to_hex(tuple(x + (y - x) * t for x, y in zip(ra, rb)))


def luminance(h: str) -> float:
    def lin(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in _hex_to_rgb(h))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


@dataclass
class Paint:
    fill: str
    stroke: str
    top: str      # 3D top face
    side: str     # 3D side face
    text: str = TEXT_COLOR


def paint_for(palette_id: str, index: int) -> Paint:
    p = PALETTES.get(palette_id, PALETTES[DEFAULT_PALETTE])
    fills = p["fills"]
    if p["kind"] == "single":
        # skip the very lightest fill for nodes (kept for frames), cycle the rest
        usable = fills[1:]
        fill = usable[index % len(usable)]
        stroke = p["stroke"]
    else:
        fill = fills[index % len(fills)]
        stroke = mix(fill, "#262626", 0.66)
    return Paint(fill=fill, stroke=stroke, top=shade(fill, 0.07), side=shade(fill, -0.10))


def palette_size(palette_id: str) -> int:
    """How many different node fills a palette has before it repeats."""
    p = PALETTES.get(palette_id, PALETTES[DEFAULT_PALETTE])
    return max(1, len(p["fills"]) - (1 if p["kind"] == "single" else 0))


def frame_paint(palette_id: str) -> Paint:
    p = PALETTES.get(palette_id, PALETTES[DEFAULT_PALETTE])
    base = p["fills"][0] if p["kind"] == "single" else "#F6F6F4"
    stroke = p["stroke"] or "#8A8A8A"
    return Paint(fill=base, stroke=stroke, top=base, side=base)


def accent(palette_id: str) -> str:
    return PALETTES.get(palette_id, PALETTES[DEFAULT_PALETTE])["accent"]


# --------------------------------------------------------- size presets --
# width/height in inches; height None = auto.
PRESETS: dict[str, dict] = {
    "ieee-1col": {"name": "IEEE single column", "w": 3.5, "h": 2.4},
    "ieee-2col": {"name": "IEEE double column", "w": 7.16, "h": 3.5},
    "acm-1col": {"name": "ACM column", "w": 3.33, "h": 2.4},
    "acm-full": {"name": "ACM full width", "w": 7.0, "h": 3.5},
    "cvpr-1col": {"name": "CVPR/ICCV column", "w": 3.25, "h": 2.4},
    "cvpr-full": {"name": "CVPR/ICCV full width", "w": 6.875, "h": 3.2},
    "neurips": {"name": "NeurIPS / ICLR text width", "w": 5.5, "h": 3.0},
    "lncs": {"name": "Springer LNCS text width", "w": 4.8, "h": 2.8},
    "elsevier-1col": {"name": "Elsevier single column", "w": 90 / 25.4, "h": 60 / 25.4},
    "elsevier-1.5col": {"name": "Elsevier 1.5 column", "w": 140 / 25.4, "h": 80 / 25.4},
    "elsevier-2col": {"name": "Elsevier double column", "w": 190 / 25.4, "h": 90 / 25.4},
    "nature-1col": {"name": "Nature single column", "w": 89 / 25.4, "h": 60 / 25.4},
    "nature-2col": {"name": "Nature double column", "w": 183 / 25.4, "h": 90 / 25.4},
    "slide-16x9": {"name": "Slide 16:9", "w": 13.333, "h": 7.5},
    "slide-4x3": {"name": "Slide 4:3", "w": 10.0, "h": 7.5},
    "a4": {"name": "A4 full page", "w": 210 / 25.4, "h": 297 / 25.4},
}
DEFAULT_PRESET = "ieee-1col"
ASPECTS = {"auto": None, "4:1": 4, "3:1": 3, "2:1": 2, "16:9": 16 / 9, "3:2": 1.5, "4:3": 4 / 3, "1:1": 1}
EXPORT_DPIS = [150, 1000, 1200, 1500, 2000, 2400]
DEFAULT_DPI = 1200


# ------------------------------------------------------------ settings --
@dataclass
class Settings:
    mode: str = "module"            # module | allinone
    palette: str = DEFAULT_PALETTE
    color_by: str = "type"          # type | module | single
    preset: str = DEFAULT_PRESET
    custom_w: float | None = None   # inches, for preset "custom"
    aspect: str = "auto"
    text_scale: float = 0.0         # +pt applied to every size
    style: str = "prompt"           # prompt | 3d | flat  (prompt = follow style_hint, else auto: 3D only for volumes)
    wrap: str = "snake"             # snake | z
    bold_math: bool = False
    tensors: bool = True            # tensor / feature-map boxes and their dims (off: folded into the arrows)
    equations: bool = False         # formulas in boxes, captions and labels (off: "L = f(x)" -> "L")
    legend: str = "prompt"          # prompt | yes | no
    overview_double: bool = True    # overview figure uses IEEE double column
    creator: str = "auto"           # auto (use Ollama when running) | off (keyword rules only)
    model: str = ""                 # Ollama model; "" = default
    validator: str = "auto"         # auto (LLM review when Ollama runs) | off  (code checks always run)
    vision: str = "off"             # on (vision check when a vision model is installed) | off (default: unreliable)

    # typography (pt at print size)
    @property
    def module_pt(self) -> float:
        return 10 + self.text_scale

    @property
    def label_pt(self) -> float:
        return 9 + self.text_scale

    @property
    def small_pt(self) -> float:
        return 8 + self.text_scale

    def width_in(self, preset: str | None = None) -> float:
        key = preset or self.preset
        if key == "custom" and self.custom_w:
            return self.custom_w
        return PRESETS.get(key, PRESETS[DEFAULT_PRESET])["w"]

    @classmethod
    def from_dict(cls, d: dict | None) -> "Settings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k) and not isinstance(getattr(type(s), k, None), property):
                if isinstance(getattr(s, k), bool) and isinstance(v, str):
                    v = v.strip().lower() in ("1", "true", "yes", "on")
                setattr(s, k, v)
        s.text_scale = float(s.text_scale or 0)
        return s

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


for _p in PALETTES.values():
    if _p["kind"] == "single":
        _p["fills"] = _extend_single(_p["fills"])
