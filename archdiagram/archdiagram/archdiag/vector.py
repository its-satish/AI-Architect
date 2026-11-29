"""Vector exports (M4): PDF, EPS, PPTX (editable shapes) and TikZ, written from our own SVG.

render.py emits a small SVG subset (rect, polygon, path with M/L/H/V/C/Q/A/Z, circle,
ellipse, line, text + tspan). `parse_svg` turns it into drawing primitives; each writer
draws those, so every format shows exactly what the SVG/PNG shows.

Fonts: Times New Roman (Windows) or Liberation Serif (bundled, metric-identical), with
Segoe UI Symbol / Cambria Math / DejaVu as fallback for maths glyphs the serif lacks.
  * PDF  — reportlab, real embedded TrueType subsets (text stays searchable)
  * EPS  — own PostScript writer; text as glyph outlines (exact look, no font needed)
  * PPTX — python-pptx: rectangles / ovals / freeforms + text boxes, grouped per element
  * TikZ — standalone .tex; labels written as LaTeX (prompt maths kept verbatim)
"""
from __future__ import annotations

import io
import math
import os
import platform
import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

FONTS_DIR = Path(__file__).resolve().parent.parent / "fonts"
SUPER_RISE, SUB_DROP = 0.36, 0.18          # baseline shift as a fraction of the line's font size


# ------------------------------------------------------------ primitives --

@dataclass
class Shape:
    segs: list                     # ("M",x,y) ("L",x,y) ("C",x1,y1,x2,y2,x,y) ("Z",)
    fill: tuple | None
    stroke: tuple | None
    sw: float = 1.0
    dash: list[float] | None = None
    cap: str = "butt"
    join: str = "miter"
    group: str = ""
    kind: str = "path"             # rect | ellipse | path
    box: tuple = ()                # rect/ellipse: (x, y, w, h, rx)


@dataclass
class Run:
    text: str
    size: float
    bold: bool
    italic: bool
    shift: str = ""


@dataclass
class Text:
    x: float
    y: float
    anchor: str
    fill: tuple
    size: float
    runs: list[Run] = field(default_factory=list)
    halo: tuple | None = None      # (rgb, width)
    tex: str | None = None         # original prompt text with $maths$ (for TikZ)
    group: str = ""


NAMED = {"white": "#FFFFFF", "black": "#000000", "red": "#FF0000", "gray": "#808080", "grey": "#808080"}


def _color(v: str | None):
    if not v or v == "none" or v == "transparent":
        return None
    v = NAMED.get(v.strip().lower(), v.strip())
    if v.startswith("#"):
        h = v[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        try:
            return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
        except ValueError:
            return (0, 0, 0)
    m = re.match(r"rgb\(\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)", v)
    return tuple(int(x) / 255 for x in m.groups()) if m else (0, 0, 0)


def _num(v, d=0.0) -> float:
    try:
        return float(re.match(r"\s*(-?[\d.]+(?:e[-+]?\d+)?)", str(v)).group(1))
    except (AttributeError, ValueError, TypeError):
        return d


# ------------------------------------------------------------ path maths --

K = 0.5522847498


def rect_segs(x, y, w, h, rx=0.0):
    rx = min(rx, w / 2, h / 2)
    if rx <= 0:
        return [("M", x, y), ("L", x + w, y), ("L", x + w, y + h), ("L", x, y + h), ("Z",)]
    k = rx * K
    return [("M", x + rx, y), ("L", x + w - rx, y), ("C", x + w - rx + k, y, x + w, y + rx - k, x + w, y + rx),
            ("L", x + w, y + h - rx), ("C", x + w, y + h - rx + k, x + w - rx + k, y + h, x + w - rx, y + h),
            ("L", x + rx, y + h), ("C", x + rx - k, y + h, x, y + h - rx + k, x, y + h - rx),
            ("L", x, y + rx), ("C", x, y + rx - k, x + rx - k, y, x + rx, y), ("Z",)]


def ellipse_segs(cx, cy, rx, ry):
    kx, ky = rx * K, ry * K
    return [("M", cx + rx, cy), ("C", cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry),
            ("C", cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy),
            ("C", cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry),
            ("C", cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy), ("Z",)]


def _arc(x1, y1, rx, ry, phi, fa, fs, x2, y2):
    """SVG elliptical arc -> cubic Béziers (endpoint to centre parameterisation)."""
    if rx == 0 or ry == 0 or (x1 == x2 and y1 == y2):
        return [("L", x2, y2)]
    cp, sp = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    x1p, y1p = cp * dx + sp * dy, -sp * dx + cp * dy
    rx, ry = abs(rx), abs(ry)
    lam = x1p ** 2 / rx ** 2 + y1p ** 2 / ry ** 2
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    co = math.sqrt(max(0.0, num / den)) if den else 0.0
    if fa == fs:
        co = -co
    cxp, cyp = co * rx * y1p / ry, -co * ry * x1p / rx
    cx, cy = cp * cxp - sp * cyp + (x1 + x2) / 2, sp * cxp + cp * cyp + (y1 + y2) / 2

    def ang(ux, uy, vx, vy):
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    t1 = ang(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dt = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not fs and dt > 0:
        dt -= 2 * math.pi
    elif fs and dt < 0:
        dt += 2 * math.pi
    n = max(1, math.ceil(abs(dt) / (math.pi / 2) - 1e-9))
    d = dt / n
    k = 4 / 3 * math.tan(d / 4)

    def tr(u, v):
        return cx + rx * u * cp - ry * v * sp, cy + rx * u * sp + ry * v * cp

    out = []
    for i in range(n):
        a1, a2 = t1 + i * d, t1 + (i + 1) * d
        c1, s1, c2, s2 = math.cos(a1), math.sin(a1), math.cos(a2), math.sin(a2)
        out.append(("C", *tr(c1 - k * s1, s1 + k * c1), *tr(c2 + k * s2, s2 - k * c2), *tr(c2, s2)))
    return out


def path_segs(d: str) -> list:
    toks = re.findall(r"[A-Za-z]|-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d)
    out, i, cmd = [], 0, ""
    x = y = sx = sy = 0.0
    last_c = None                                    # last control point (for S/T)

    def nums(n):
        nonlocal i
        v = [float(t) for t in toks[i:i + n]]
        i += n
        return v

    while i < len(toks):
        if re.match(r"[A-Za-z]", toks[i]):
            cmd = toks[i]
            i += 1
            if cmd in "Zz":
                out.append(("Z",))
                x, y = sx, sy
                last_c = None
                continue
        if not cmd or i >= len(toks):
            break
        rel = cmd.islower()
        c = cmd.upper()
        ox, oy = (x, y) if rel else (0.0, 0.0)
        if c == "M":
            a, b = nums(2)
            x, y = ox + a, oy + b
            sx, sy = x, y
            out.append(("M", x, y))
            cmd = "l" if rel else "L"
            last_c = None
        elif c == "L":
            a, b = nums(2)
            x, y = ox + a, oy + b
            out.append(("L", x, y))
            last_c = None
        elif c == "H":
            (a,) = nums(1)
            x = (x if rel else 0) + a
            out.append(("L", x, y))
            last_c = None
        elif c == "V":
            (b,) = nums(1)
            y = (y if rel else 0) + b
            out.append(("L", x, y))
            last_c = None
        elif c == "C":
            a = nums(6)
            p = [ox + a[0], oy + a[1], ox + a[2], oy + a[3], ox + a[4], oy + a[5]]
            out.append(("C", *p))
            last_c = (p[2], p[3])
            x, y = p[4], p[5]
        elif c == "S":
            a = nums(4)
            c1 = (2 * x - last_c[0], 2 * y - last_c[1]) if last_c else (x, y)
            p = [ox + a[0], oy + a[1], ox + a[2], oy + a[3]]
            out.append(("C", *c1, *p))
            last_c = (p[0], p[1])
            x, y = p[2], p[3]
        elif c in "QT":
            if c == "Q":
                a = nums(4)
                q = (ox + a[0], oy + a[1])
                ex, ey = ox + a[2], oy + a[3]
            else:
                a = nums(2)
                q = (2 * x - last_c[0], 2 * y - last_c[1]) if last_c else (x, y)
                ex, ey = ox + a[0], oy + a[1]
            out.append(("C", x + 2 / 3 * (q[0] - x), y + 2 / 3 * (q[1] - y),
                        ex + 2 / 3 * (q[0] - ex), ey + 2 / 3 * (q[1] - ey), ex, ey))
            last_c = q
            x, y = ex, ey
        elif c == "A":
            a = nums(7)
            ex, ey = ox + a[5], oy + a[6]
            out += _arc(x, y, a[0], a[1], a[2], int(a[3]), int(a[4]), ex, ey)
            x, y = ex, ey
            last_c = None
        else:
            i += 1
    return out


def flatten(segs, steps: int = 10) -> list[list[tuple[float, float]]]:
    """Subpaths as point lists (curves flattened); a closed subpath ends with its first point."""
    subs, cur, x, y = [], [], 0.0, 0.0
    for s in segs:
        if s[0] == "M":
            if len(cur) > 1:
                subs.append(cur)
            x, y = s[1], s[2]
            cur = [(x, y)]
        elif s[0] == "L":
            x, y = s[1], s[2]
            cur.append((x, y))
        elif s[0] == "C":
            x0, y0 = x, y
            _, x1, y1, x2, y2, x, y = s
            for k in range(1, steps + 1):
                t = k / steps
                mt = 1 - t
                cur.append((mt ** 3 * x0 + 3 * mt * mt * t * x1 + 3 * mt * t * t * x2 + t ** 3 * x,
                            mt ** 3 * y0 + 3 * mt * mt * t * y1 + 3 * mt * t * t * y2 + t ** 3 * y))
        elif s[0] == "Z" and cur:
            if cur[-1] != cur[0]:
                cur.append(cur[0])
            subs.append(cur)
            x, y = cur[0]
            cur = []
    if len(cur) > 1:
        subs.append(cur)
    return subs


# ---------------------------------------------------------------- parse --

def _tag(el) -> str:
    return el.tag.rsplit("}", 1)[-1]


def parse_svg(svg: str) -> tuple[float, float, list]:
    """(width pt, height pt, [Shape | Text]) from an SVG made by render.py."""
    root = ET.fromstring(svg)
    vb = [float(v) for v in root.get("viewBox", "0 0 100 100").split()]
    W, H = vb[2], vb[3]
    items: list = []

    def style_of(el, inh):
        st = dict(inh)
        for k in ("fill", "stroke", "stroke-width", "stroke-dasharray", "stroke-linecap", "stroke-linejoin",
                  "font-size", "font-weight", "font-style", "text-anchor", "paint-order"):
            if el.get(k) is not None:
                st[k] = el.get(k)
        return st

    def shape(segs, st, group, kind="path", box=()):
        dash = st.get("stroke-dasharray")
        dash = [float(v) for v in re.split(r"[\s,]+", dash.strip()) if v] if dash and dash != "none" else None
        items.append(Shape(segs, _color(st.get("fill", "#000000")), _color(st.get("stroke")),
                           _num(st.get("stroke-width"), 1.0), dash, st.get("stroke-linecap", "butt"),
                           st.get("stroke-linejoin", "miter"), group, kind, box))

    def walk(el, inh, group):
        t = _tag(el)
        if t in ("metadata", "defs", "title", "desc"):
            return
        st = style_of(el, inh)
        if t in ("g", "svg"):
            g = group or (el.get("id") or "" if t == "g" else "")
            for ch in el:
                walk(ch, st, g)
            return
        if t == "rect":
            x, y, w, h = (_num(el.get(k)) for k in ("x", "y", "width", "height"))
            rx = _num(el.get("rx", el.get("ry", 0)))
            shape(rect_segs(x, y, w, h, rx), st, group, "rect", (x, y, w, h, rx))
        elif t in ("circle", "ellipse"):
            cx, cy = _num(el.get("cx")), _num(el.get("cy"))
            rx = _num(el.get("r")) if t == "circle" else _num(el.get("rx"))
            ry = _num(el.get("r")) if t == "circle" else _num(el.get("ry"))
            shape(ellipse_segs(cx, cy, rx, ry), st, group, "ellipse", (cx - rx, cy - ry, 2 * rx, 2 * ry, 0))
        elif t in ("polygon", "polyline"):
            v = [float(a) for a in re.split(r"[\s,]+", el.get("points", "").strip()) if a]
            pts = list(zip(v[0::2], v[1::2]))
            if pts:
                segs = [("M", *pts[0])] + [("L", *p) for p in pts[1:]] + ([("Z",)] if t == "polygon" else [])
                shape(segs, st, group)
        elif t == "line":
            x1, y1, x2, y2 = (_num(el.get(k)) for k in ("x1", "y1", "x2", "y2"))
            shape([("M", x1, y1), ("L", x2, y2)], {**st, "fill": "none"}, group)
        elif t == "path":
            shape(path_segs(el.get("d", "")), st, group)
        elif t == "text":
            size = _num(st.get("font-size"), 10)
            bold0 = st.get("font-weight", "normal") in ("bold", "700", "800", "900")
            it0 = st.get("font-style", "normal") == "italic"
            runs = []
            if el.text and el.text.strip("\n"):
                runs.append(Run(el.text, size, bold0, it0))
            for ch in el:
                if _tag(ch) != "tspan":
                    continue
                cs = style_of(ch, st)
                runs.append(Run(ch.text or "", _num(cs.get("font-size"), size),
                                cs.get("font-weight", "normal") in ("bold", "700", "800", "900"),
                                cs.get("font-style", "normal") == "italic", ch.get("baseline-shift", "")))
                if ch.tail and ch.tail.strip("\n"):
                    runs.append(Run(ch.tail, size, bold0, it0))
            halo = None
            if el.get("stroke") and st.get("paint-order") == "stroke":
                halo = (_color(el.get("stroke")), _num(el.get("stroke-width"), 2))
            for r in runs:                     # y + U+0302 -> ŷ: one glyph instead of a floating accent
                r.text = unicodedata.normalize("NFC", r.text)
            items.append(Text(_num(el.get("x")), _num(el.get("y")), st.get("text-anchor", "start"),
                              _color(st.get("fill", "#000000")) or (0, 0, 0), size, [r for r in runs if r.text],
                              halo, el.get("data-tex"), group))

    for ch in root:
        walk(ch, {}, "")
    return W, H, items


# ---------------------------------------------------------------- fonts --

def _font_dirs() -> list[Path]:
    dirs = []
    if platform.system() == "Windows":
        dirs.append(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts")
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    dirs += [FONTS_DIR, Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/truetype/liberation"),
             Path("/Library/Fonts"), Path("/System/Library/Fonts/Supplemental")]
    return dirs


def _find(name: str) -> Path | None:
    for d in _font_dirs():
        p = d / name
        if p.exists():
            return p
    return None


SERIF = {(True, False): ("timesbd.ttf", "LiberationSerif-Bold.ttf"),
         (False, False): ("times.ttf", "LiberationSerif-Regular.ttf"),
         (False, True): ("timesi.ttf", "LiberationSerif-Italic.ttf"),
         (True, True): ("timesbi.ttf", "LiberationSerif-BoldItalic.ttf")}
FALLBACK = [("seguisym.ttf", 0), ("cambria.ttc", 1), ("DejaVuSerif.ttf", 0), ("DejaVuSans.ttf", 0),
            ("STIXTwoMath.otf", 0)]


@dataclass(frozen=True)
class FontKey:
    path: str
    index: int = 0


class Fonts:
    """Picks a font per character (serif first, then symbol fallbacks) and measures/outlines glyphs."""

    def __init__(self):
        self.serif = {}
        for k, names in SERIF.items():
            p = next((q for q in (_find(n) for n in names) if q), None)
            if p is None:
                raise RuntimeError("no Times New Roman or Liberation Serif font found (fonts/ folder missing?)")
            self.serif[k] = FontKey(str(p), 0)
        self.fallback = [FontKey(str(p), i) for p, i in ((_find(n), i) for n, i in FALLBACK) if p]

    @staticmethod
    @lru_cache(maxsize=None)
    def tt(key: FontKey):
        from fontTools.ttLib import TTFont
        return TTFont(key.path, fontNumber=key.index, lazy=True)

    @lru_cache(maxsize=None)
    def cmap(self, key: FontKey) -> dict:
        return self.tt(key).getBestCmap() or {}

    def family(self, key: FontKey) -> str:
        name = self.tt(key)["name"]
        return str(name.getDebugName(1) or Path(key.path).stem)

    def split(self, text: str, bold: bool, italic: bool) -> list[tuple[FontKey, str]]:
        base = self.serif[(bold, italic)]
        out: list[tuple[FontKey, str]] = []
        for ch in text:
            key = base
            if ord(ch) not in self.cmap(base) and not ch.isspace():
                key = next((f for f in [self.serif[(False, False)]] + self.fallback if ord(ch) in self.cmap(f)), base)
            if out and out[-1][0] == key:
                out[-1] = (key, out[-1][1] + ch)
            else:
                out.append((key, ch))
        return out

    @lru_cache(maxsize=None)
    def _adv(self, key: FontKey, ch: str) -> float:
        f = self.tt(key)
        g = self.cmap(key).get(ord(ch))
        upm = f["head"].unitsPerEm
        if g is None:
            return 0.5
        return f["hmtx"][g][0] / upm

    def width(self, key: FontKey, text: str, size: float) -> float:
        return sum(self._adv(key, c) for c in text) * size

    @lru_cache(maxsize=None)
    def outline(self, key: FontKey, ch: str):
        """Glyph outline in em units (y up) as segments, or [] for blanks/missing."""
        from fontTools.pens.basePen import BasePen
        f = self.tt(key)
        g = self.cmap(key).get(ord(ch))
        if g is None:
            return []
        upm = f["head"].unitsPerEm
        segs: list = []

        class Pen(BasePen):
            def _moveTo(self, p):
                segs.append(("M", p[0] / upm, p[1] / upm))

            def _lineTo(self, p):
                segs.append(("L", p[0] / upm, p[1] / upm))

            def _curveToOne(self, a, b, c):
                segs.append(("C", a[0] / upm, a[1] / upm, b[0] / upm, b[1] / upm, c[0] / upm, c[1] / upm))

            def _closePath(self):
                segs.append(("Z",))

            def _endPath(self):
                pass

        gs = f.getGlyphSet()
        gs[g].draw(Pen(gs))
        return segs


_FONTS: Fonts | None = None


def fonts() -> Fonts:
    global _FONTS
    if _FONTS is None:
        _FONTS = Fonts()
    return _FONTS


def layout_text(t: Text) -> list[tuple[float, float, FontKey, str, Run]]:
    """Absolute pieces (x, baseline y, font, text, run) of a text item, anchor applied."""
    F = fonts()
    pieces, x = [], 0.0
    for r in t.runs:
        dy = -SUPER_RISE * t.size if r.shift == "super" else (SUB_DROP * t.size if r.shift == "sub" else 0.0)
        for key, s in F.split(r.text, r.bold, r.italic):
            pieces.append([x, t.y + dy, key, s, r])
            x += F.width(key, s, r.size)
    off = {"middle": -x / 2, "end": -x}.get(t.anchor, 0.0)
    return [(t.x + p[0] + off, p[1], p[2], p[3], p[4]) for p in pieces]


def text_extent(t: Text) -> tuple[float, float]:
    """(left x, width) of a text item."""
    ps = layout_text(t)
    if not ps:
        return t.x, 0.0
    F = fonts()
    right = max(p[0] + F.width(p[2], p[3], p[4].size) for p in ps)
    return ps[0][0], right - ps[0][0]


# ------------------------------------------------------------------ PDF --

def pdf_bytes(svg: str, meta: dict | None = None) -> bytes:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont as RLFont
    from reportlab.pdfgen import canvas

    W, H, items = parse_svg(svg)
    buf = io.BytesIO()
    registered: dict[FontKey, str] = {}

    def font_name(key: FontKey) -> str:
        if key not in registered:
            name = f"F{len(registered)}_{re.sub(r'[^A-Za-z0-9]', '', Path(key.path).stem)}"
            pdfmetrics.registerFont(RLFont(name, key.path, subfontIndex=key.index))
            registered[key] = name
        return registered[key]

    # an embedded serif as the initial font, so no unembedded Helvetica reference ends up in the PDF
    c = canvas.Canvas(buf, pagesize=(W, H), pageCompression=1,
                      initialFontName=font_name(fonts().serif[(True, False)]), initialFontSize=10)
    meta = meta or {}
    c.setTitle(meta.get("title", "Diagram"))
    c.setCreator("ArchDiagram AI")
    c.setAuthor(meta.get("author", ""))
    c.setSubject(meta.get("subject", ""))
    c.transform(1, 0, 0, -1, 0, H)                 # SVG coordinates (y down)
    for it in items:
        if isinstance(it, Shape):
            if not it.fill and not it.stroke:
                continue
            p = c.beginPath()
            for s in it.segs:
                if s[0] == "M":
                    p.moveTo(s[1], s[2])
                elif s[0] == "L":
                    p.lineTo(s[1], s[2])
                elif s[0] == "C":
                    p.curveTo(*s[1:])
                elif s[0] == "Z":
                    p.close()
            if it.fill:
                c.setFillColorRGB(*it.fill)
            if it.stroke:
                c.setStrokeColorRGB(*it.stroke)
                c.setLineWidth(it.sw)
                c.setLineCap({"round": 1, "square": 2}.get(it.cap, 0))
                c.setLineJoin({"round": 1, "bevel": 2}.get(it.join, 0))
                c.setDash(it.dash or [])
            c.drawPath(p, stroke=1 if it.stroke else 0, fill=1 if it.fill else 0)
        else:
            pieces = layout_text(it)
            for halo in ([True] if it.halo else []) + [False]:
                for x, y, key, s, r in pieces:
                    c.saveState()
                    c.translate(x, y)
                    c.scale(1, -1)
                    to = c.beginText(0, 0)
                    to.setFont(font_name(key), r.size)
                    if halo:
                        c.setStrokeColorRGB(*it.halo[0])
                        c.setLineWidth(it.halo[1])
                        c.setLineJoin(1)
                        c.setDash([])
                        to.setTextRenderMode(1)
                    else:
                        c.setFillColorRGB(*it.fill)
                        to.setTextRenderMode(0)
                    to.textOut(s)
                    c.drawText(to)
                    c.restoreState()
    c.showPage()
    c.save()
    return buf.getvalue()


# ------------------------------------------------------------------ EPS --

def _ps_path(segs, out: list[str]):
    for s in segs:
        if s[0] == "M":
            out.append(f"{s[1]:.3f} {s[2]:.3f} m")
        elif s[0] == "L":
            out.append(f"{s[1]:.3f} {s[2]:.3f} l")
        elif s[0] == "C":
            out.append(" ".join(f"{v:.3f}" for v in s[1:]) + " c")
        elif s[0] == "Z":
            out.append("h")


def _glyph_segs(t: Text) -> list:
    """All glyph outlines of a text item in page coordinates (y down)."""
    F = fonts()
    segs: list = []
    for x, y, key, s, r in layout_text(t):
        for ch in s:
            for g in F.outline(key, ch):
                if g[0] == "Z":
                    segs.append(g)
                    continue
                v = list(g[1:])
                pts = [(x + v[i] * r.size, y - v[i + 1] * r.size) for i in range(0, len(v), 2)]
                segs.append((g[0], *[c for p in pts for c in p]))
            x += F.width(key, ch, r.size)
    return segs


def eps_bytes(svg: str, meta: dict | None = None) -> bytes:
    W, H, items = parse_svg(svg)
    meta = meta or {}
    title = re.sub(r"[()\\\r\n]", " ", meta.get("title", "Diagram"))
    out = ["%!PS-Adobe-3.0 EPSF-3.0",
           f"%%BoundingBox: 0 0 {math.ceil(W)} {math.ceil(H)}",
           f"%%HiResBoundingBox: 0 0 {W:.3f} {H:.3f}",
           f"%%Title: ({title})", "%%Creator: ArchDiagram AI", "%%LanguageLevel: 2", "%%Pages: 1",
           "%%EndComments", "%%BeginProlog",
           "/m {moveto} bind def /l {lineto} bind def /c {curveto} bind def /h {closepath} bind def",
           "%%EndProlog", "%%Page: 1 1", "save", f"0 {H:.3f} translate 1 -1 scale"]
    for it in items:
        if isinstance(it, Shape):
            if not it.fill and not it.stroke:
                continue
            out.append("newpath")
            _ps_path(it.segs, out)
            if it.fill:
                out.append(("gsave " if it.stroke else "") + "{:.4f} {:.4f} {:.4f} setrgbcolor fill".format(*it.fill)
                           + (" grestore" if it.stroke else ""))
            if it.stroke:
                dash = "[" + " ".join(f"{d:.2f}" for d in (it.dash or [])) + "] 0 setdash"
                out.append("{:.4f} {:.4f} {:.4f} setrgbcolor {:.3f} setlinewidth {} setlinecap {} setlinejoin {} stroke"
                           .format(*it.stroke, it.sw, {"round": 1, "square": 2}.get(it.cap, 0),
                                   {"round": 1, "bevel": 2}.get(it.join, 0), dash))
        else:
            segs = _glyph_segs(it)
            if not segs:
                continue
            if it.halo:
                out.append("newpath")
                _ps_path(segs, out)
                out.append("{:.4f} {:.4f} {:.4f} setrgbcolor {:.3f} setlinewidth 1 setlinejoin [] 0 setdash stroke"
                           .format(*it.halo[0], it.halo[1]))
            out.append("newpath")
            _ps_path(segs, out)
            out.append("{:.4f} {:.4f} {:.4f} setrgbcolor fill".format(*it.fill))
    out += ["restore", "showpage", "%%Trailer", "%%EOF", ""]
    return "\n".join(out).encode("ascii", "replace")


# ----------------------------------------------------------------- PPTX --

EMU = 12700  # per pt


def pptx_bytes(svgs: list[tuple[str, str]], meta: dict | None = None) -> bytes:
    """One slide per (title, svg); slide size = the largest figure. Every element is a native,
    editable shape; each node / arrow / label is one group."""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
    from pptx.util import Emu, Pt

    parsed = [(title, *parse_svg(svg)) for title, svg in svgs]
    prs = Presentation()
    prs.slide_width = Emu(int(max(p[1] for p in parsed) * EMU))
    prs.slide_height = Emu(int(max(p[2] for p in parsed) * EMU))
    if meta:
        prs.core_properties.title = meta.get("title", "")
        prs.core_properties.author = meta.get("author", "") or "ArchDiagram AI"
    F = fonts()

    def rgb(c):
        return RGBColor(*(max(0, min(255, round(v * 255))) for v in c))

    def style(shp, it: Shape):
        if it.fill:
            shp.fill.solid()
            shp.fill.fore_color.rgb = rgb(it.fill)
        else:
            shp.fill.background()
        ln = shp.line
        if it.stroke:
            ln.color.rgb = rgb(it.stroke)
            ln.width = Pt(it.sw)
            if it.dash:
                ln.dash_style = MSO_LINE_DASH_STYLE.ROUND_DOT if it.dash[0] < 0.6 else MSO_LINE_DASH_STYLE.DASH
        else:
            ln.fill.background()
        shp.shadow.inherit = False

    for title, W, H, items in parsed:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        groups: dict[str, object] = {}

        def target(g: str):
            if not g:
                return slide.shapes
            if g not in groups:
                groups[g] = slide.shapes.add_group_shape()
                groups[g].name = g
            return groups[g].shapes

        first = True
        for it in items:
            if isinstance(it, Shape):
                if first and it.kind == "rect" and not it.group and it.box[2] >= W - 0.5:
                    first = False              # page background: the slide is white already
                    continue
                first = False
                if not it.fill and not it.stroke:
                    continue
                shapes = target(it.group)
                if it.kind in ("rect", "ellipse") and it.box[2] > 0 and it.box[3] > 0:
                    x, y, w, h, rx = it.box
                    kind = MSO_SHAPE.OVAL if it.kind == "ellipse" else (
                        MSO_SHAPE.ROUNDED_RECTANGLE if rx > 0 else MSO_SHAPE.RECTANGLE)
                    shp = shapes.add_shape(kind, Emu(int(x * EMU)), Emu(int(y * EMU)), Emu(int(w * EMU)),
                                           Emu(int(h * EMU)))
                    if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
                        shp.adjustments[0] = min(0.5, rx / max(1e-6, min(w, h)))
                else:
                    subs = flatten(it.segs)
                    if not subs:
                        continue
                    b = shapes.build_freeform(subs[0][0][0], subs[0][0][1], scale=EMU)
                    for k, sub in enumerate(subs):
                        if k:
                            b.move_to(sub[0][0], sub[0][1])
                        closed = len(sub) > 2 and sub[-1] == sub[0]
                        b.add_line_segments(sub[1:-1] if closed else sub[1:], close=closed)
                    shp = b.convert_to_shape()
                style(shp, it)
            else:
                if not it.runs:
                    continue
                pieces = layout_text(it)
                left, width = text_extent(it)
                size = max(r.size for r in it.runs)
                pad = 1.5
                shapes = target(it.group)
                tb = shapes.add_textbox(Emu(int((left - pad) * EMU)), Emu(int((it.y - size * 0.97) * EMU)),
                                        Emu(int((width + 2 * pad) * EMU)), Emu(int(size * 1.25 * EMU)))
                tf = tb.text_frame
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                tf.word_wrap = False
                tf.auto_size = MSO_AUTO_SIZE.NONE
                tf.vertical_anchor = MSO_ANCHOR.TOP
                p = tf.paragraphs[0]
                p.alignment = {"middle": PP_ALIGN.CENTER, "end": PP_ALIGN.RIGHT}.get(it.anchor, PP_ALIGN.LEFT)
                for x, y, key, s, r in pieces:
                    run = p.add_run()
                    run.text = s
                    run.font.size = Pt(it.size if r.shift else r.size)   # PowerPoint shrinks sub/superscripts itself
                    run.font.bold = r.bold
                    run.font.italic = r.italic
                    fam = F.family(key)
                    run.font.name = "Times New Roman" if key in F.serif.values() else fam
                    run.font.color.rgb = rgb(it.fill)
                    if r.shift:
                        run.font._rPr.set("baseline", "30000" if r.shift == "super" else "-25000")
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


# ----------------------------------------------------------------- TikZ --

UNI_TEX = {
    "×": r"$\times$", "→": r"$\rightarrow$", "←": r"$\leftarrow$", "↑": r"$\uparrow$", "↓": r"$\downarrow$",
    "↔": r"$\leftrightarrow$", "·": r"$\cdot$", "⊕": r"$\oplus$", "⊗": r"$\otimes$", "⊙": r"$\odot$",
    "‖": r"$\|$", "∑": r"$\sum$", "∏": r"$\prod$", "√": r"$\surd$", "∞": r"$\infty$", "∈": r"$\in$",
    "≤": r"$\leq$", "≥": r"$\geq$", "≠": r"$\neq$", "≈": r"$\approx$", "∂": r"$\partial$", "∇": r"$\nabla$",
    "ℝ": r"$\mathbb{R}$", "²": r"$^{2}$", "³": r"$^{3}$", "¹": r"$^{1}$", "⁻": r"$^{-}$", "½": r"$\frac{1}{2}$",
    "¼": r"$\frac{1}{4}$", "⅛": r"$\frac{1}{8}$", "—": "---", "–": "--", "…": r"\ldots{}", "°": r"$^\circ$",
    "±": r"$\pm$", "∘": r"$\circ$", "⋅": r"$\cdot$", "−": r"$-$", "′": r"$'$", "∥": r"$\|$", "∗": r"$\ast$",
    "ℓ": r"$\ell$", "π": r"$\pi$", "∀": r"$\forall$", "∃": r"$\exists$", "∩": r"$\cap$", "∪": r"$\cup$",
    "⊂": r"$\subset$", "∼": r"$\sim$", "≡": r"$\equiv$", "⇒": r"$\Rightarrow$", "↦": r"$\mapsto$",
    "‘": "`", "’": "'", "“": "``", "”": "''", "\u00a0": "~",
}
TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
               "<": r"\textless{}", ">": r"\textgreater{}"}


ACCENTS = {"̃": "tilde", "̂": "hat", "̄": "bar", "̅": "bar", "̇": "dot", "̈": "ddot",
           "́": "acute", "̀": "grave", "̌": "check", "̆": "breve", "⃗": "vec"}


def _greek(ch: str) -> str | None:
    m = re.match(r"GREEK (SMALL|CAPITAL) LETTER (\w+)$", unicodedata.name(ch, ""))
    if not m:
        return None
    g = {"lamda": "lambda", "final sigma": "varsigma"}.get(m.group(2).lower(), m.group(2).lower())
    if g == "omicron":
        return "o" if m.group(1) == "SMALL" else "O"
    return "\\" + (g.capitalize() if m.group(1) == "CAPITAL" else g)


def _tex_pieces(s: str, math: bool) -> list[tuple[str, bool, bool]]:
    """(latex, needs math mode, is a command that may need a following space)."""
    out: list[tuple[str, bool, bool]] = []
    for ch in s:
        if unicodedata.combining(ch):
            if ch in ACCENTS and out:                   # α + U+0303 -> \tilde{\alpha}
                prev, _, _ = out.pop()
                out.append((f"\{ACCENTS[ch]}{{{prev}}}", True, False))
            continue
        if ord(ch) <= 127:
            out.append((ch if math else TEX_SPECIAL.get(ch, ch), math, False))
            continue
        if ch in UNI_TEX:
            v = UNI_TEX[ch]
            if v.startswith("$") and v.endswith("$"):
                v = v[1:-1]
                out.append((v, True, v[-1:].isalpha()))
            else:
                out.append((v if not math else r"\text{" + v + "}", math, False))
            continue
        g = _greek(ch)
        if g:
            out.append((g, True, g.startswith("\\")))
            continue
        dec = unicodedata.normalize("NFD", ch)        # ŷ -> \hat{y}
        if len(dec) > 1 and ord(dec[0]) <= 127 and all(c in ACCENTS for c in dec[1:]):
            body = dec[0]
            for c in dec[1:]:
                body = f"\{ACCENTS[c]}{{{body}}}"
            out.append((body, True, False))
            continue
        base = unicodedata.normalize("NFKD", ch)
        out.append(((base[0] if base and ord(base[0]) < 128 else "?"), math, False))
    return out


def _join(pieces) -> str:
    s = ""
    for k, (t, _, cmd) in enumerate(pieces):
        s += t
        if cmd and k + 1 < len(pieces) and pieces[k + 1][0][:1].isalpha():
            s += " "
    return s


def tex_escape(s: str) -> str:
    """Text-mode LaTeX: specials escaped, symbols/Greek/accents as inline maths."""
    res, buf = [], []
    for p in _tex_pieces(s, False):
        if p[1]:
            buf.append(p)
            continue
        if buf:
            res.append("$" + _join(buf) + "$")
            buf = []
        res.append(p[0])
    if buf:
        res.append("$" + _join(buf) + "$")
    return "".join(res)


def tex_math(s: str) -> str:
    """Prompt maths stay verbatim; only non-ASCII characters (≠, ·, α, α̃ …) become LaTeX commands."""
    return _join(_tex_pieces(s, True))


def _tex_label(t: Text) -> str:
    if t.tex:                                         # prompt text with $maths$: maths kept verbatim
        from .text import prettify
        parts = re.split(r"(?<!\\)\$", t.tex)
        return "".join(("$" + tex_math(p) + "$") if k % 2 else tex_escape(prettify(p)) for k, p in enumerate(parts))
    out = []
    for r in t.runs:
        s = tex_escape(r.text)
        if r.bold:
            s = r"\textbf{" + s + "}"
        if r.italic:
            s = r"\textit{" + s + "}"
        if r.shift == "super":
            s = r"\textsuperscript{" + s + "}"
        elif r.shift == "sub":
            s = r"\textsubscript{" + s + "}"
        out.append(s)
    return "".join(out)


def tikz_source(svg: str, meta: dict | None = None) -> str:
    W, H, items = parse_svg(svg)
    colors: dict[tuple, str] = {}

    def col(c):
        key = tuple(round(v * 255) for v in c)
        if key not in colors:
            colors[key] = f"ad{len(colors)}"
        return colors[key]

    def P(x, y):
        return f"({x:.2f},{y:.2f})"

    body = []
    for it in items:
        if isinstance(it, Shape):
            if not it.fill and not it.stroke:
                continue
            opts = []
            if it.fill:
                opts.append(f"fill={col(it.fill)}")
            if it.stroke:
                opts += [f"draw={col(it.stroke)}", f"line width={it.sw:.2f}pt"]
                if it.cap == "round":
                    opts.append("line cap=round")
                if it.join == "round":
                    opts.append("line join=round")
                if it.dash:
                    d = it.dash + it.dash if len(it.dash) % 2 else it.dash
                    opts.append("dash pattern=" + " ".join(
                        f"{'on' if k % 2 == 0 else 'off'} {v:.2f}pt" for k, v in enumerate(d)))
            parts = []
            for s in it.segs:
                if s[0] == "M":
                    parts.append(P(s[1], s[2]))
                elif s[0] == "L":
                    parts.append("-- " + P(s[1], s[2]))
                elif s[0] == "C":
                    parts.append(f".. controls {P(s[1], s[2])} and {P(s[3], s[4])} .. {P(s[5], s[6])}")
                elif s[0] == "Z":
                    parts.append("-- cycle")
            body.append(f"\\path[{','.join(opts)}] " + " ".join(parts) + ";")
        else:
            if not it.runs:
                continue
            anchor = {"middle": "base", "end": "base east"}.get(it.anchor, "base west")
            # prompt maths stay regular weight (user decision); plain runs carry their own \textbf
            font = f"\\fontsize{{{it.size:g}}}{{{it.size * 1.2:.1f}}}\\selectfont" + ("\\bfseries" if it.tex else "")
            halo = ",fill=white,fill opacity=0.85,text opacity=1,inner sep=0.6pt" if it.halo else ",inner sep=0pt"
            body.append(f"\\node[anchor={anchor}{halo},text={col(it.fill)},font={font}] at {P(it.x, it.y)} "
                        f"{{{_tex_label(it)}}};")
    title = (meta or {}).get("title", "Diagram")
    head = [f"% {tex_escape(title)} — generated by ArchDiagram AI",
            "% Compile with pdflatex (standalone). Fonts: Times (newtx); maths from the prompt is kept as LaTeX.",
            "% To include in a paper: copy the tikzpicture environment and \\usepackage{tikz,newtxtext,newtxmath} in your preamble.",
            r"\documentclass[tikz,border=0pt]{standalone}", r"\usepackage[T1]{fontenc}", r"\usepackage[utf8]{inputenc}",
            r"\usepackage{newtxtext,newtxmath}", r"\begin{document}"]
    head += [f"\\definecolor{{{n}}}{{RGB}}{{{k[0]},{k[1]},{k[2]}}}" for k, n in colors.items()]
    head += [r"\begin{tikzpicture}[x=1pt,y=-1pt,line join=round]",
             f"\\useasboundingbox (0,0) rectangle ({W:.2f},{H:.2f});"]
    return "\n".join(head + body + [r"\end{tikzpicture}", r"\end{document}", ""])
