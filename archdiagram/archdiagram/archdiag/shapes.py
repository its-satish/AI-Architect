"""Parametric shape library (2D + isometric-oblique 3D).

Every shape is a ShapeDef with:
  label   'inside' (text on the front face) or 'below' (icon + caption under it)
  cat     colour category used by colour-by-type
  size()  graphic size in pt, given the label block size
  draw()  list of SVG elements for a graphic bbox

3D: any polygon outline is extruded up-right by (dx, dy); faces are shaded
with the palette's top/side tones. Icons and operators stay flat.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable

from .styles import Paint, TEXT_COLOR, shade

BOX_SW = 1.0          # box outline, pt
DEPTH = (5.0, 3.6)    # default extrusion (dx, dy) for 3D boxes
PAD_X, PAD_Y = 5.0, 3.6
OP_R = 6.8


@dataclass
class Geo:
    x: float
    y: float
    w: float
    h: float
    paint: Paint
    d3: bool = False
    dx: float = 0.0
    dy: float = 0.0
    sw: float = BOX_SW
    stroke: str | None = None   # override (highlight)
    params: dict = field(default_factory=dict)

    @property
    def st(self) -> str:
        return self.stroke or self.paint.stroke

    def face(self) -> tuple[float, float, float, float]:
        if self.d3:
            return self.x, self.y + self.dy, self.w - self.dx, self.h - self.dy
        return self.x, self.y, self.w, self.h


@dataclass
class ShapeDef:
    id: str
    group: str                 # basic2d | solid3d | nn | op | io
    cat: str                   # colour category
    label: str                 # inside | below | none
    draw: Callable[[Geo], list[str]]
    size: Callable[[float, float, bool, dict], tuple[float, float]]
    keywords: tuple[str, ...] = ()
    can3d: bool = True         # extrudes in 3D mode
    pptx: str = "rect"
    symbol: str = ""           # operators: text drawn inside
    face: Callable[[Geo], tuple[float, float, float, float]] | None = None  # label area override
    force3d: bool = False      # always drawn extruded (solid 3D primitives)
    depth: float = 1.0         # extrusion scale relative to DEPTH


# ------------------------------------------------------------ primitives --

def _f(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def rect(x, y, w, h, fill, stroke, sw, rx=0.0, dash=None, extra=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    r = f' rx="{_f(rx)}"' if rx else ""
    return (f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}"{r} fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{_f(sw)}" stroke-linejoin="round"{d}{extra}/>')


def poly(pts, fill, stroke, sw, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    p = " ".join(f"{_f(a)},{_f(b)}" for a, b in pts)
    return f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{_f(sw)}" stroke-linejoin="round"{d}/>'


def path(d, fill, stroke, sw, dash=None, extra=""):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{_f(sw)}" '
            f'stroke-linejoin="round" stroke-linecap="round"{da}{extra}/>')


def circle(cx, cy, r, fill, stroke, sw, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<circle cx="{_f(cx)}" cy="{_f(cy)}" r="{_f(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{_f(sw)}"{d}/>'


def ellipse(cx, cy, rx, ry, fill, stroke, sw, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<ellipse cx="{_f(cx)}" cy="{_f(cy)}" rx="{_f(rx)}" ry="{_f(ry)}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{_f(sw)}"{d}/>')


def line(x1, y1, x2, y2, stroke, sw):
    return (f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" stroke="{stroke}" '
            f'stroke-width="{_f(sw)}" stroke-linecap="round"/>')


def text_c(cx, cy, s, size, color=TEXT_COLOR, bold=True, italic=False):
    from .text import FONT_FAMILY
    from xml.sax.saxutils import escape
    st = ' font-style="italic"' if italic else ""
    return (f'<text x="{_f(cx)}" y="{_f(cy + size * 0.34)}" font-family="{FONT_FAMILY}" font-size="{_f(size)}" '
            f'font-weight="{"bold" if bold else "normal"}"{st} fill="{color}" text-anchor="middle">{escape(s)}</text>')


def extrude(pts, dx, dy, paint: Paint, stroke, sw, dash=None) -> list[str]:
    """Oblique extrusion of a convex front polygon toward the upper right."""
    n = len(pts)
    cx = sum(p[0] for p in pts) / n
    cy = sum(p[1] for p in pts) / n
    out = []
    v = (dx, -dy)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        ex, ey = b[0] - a[0], b[1] - a[1]
        nx, ny = ey, -ex
        mx, my = (a[0] + b[0]) / 2 - cx, (a[1] + b[1]) / 2 - cy
        if nx * mx + ny * my < 0:
            nx, ny = -nx, -ny
        if nx * v[0] + ny * v[1] > 1e-6:
            face = [a, b, (b[0] + dx, b[1] - dy), (a[0] + dx, a[1] - dy)]
            col = paint.top if ny < -abs(nx) * 0.3 else paint.side
            out.append(poly(face, col, stroke, sw, dash))
    out.append(poly(pts, paint.fill, stroke, sw, dash))
    return out


# --------------------------------------------------------- outline kinds --

def outline(kind: str, x, y, w, h) -> list[tuple[float, float]]:
    if kind == "rect":
        return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    if kind == "taper-in":      # wide left, narrow right (encoder, flatten)
        k = h * 0.16
        return [(x, y), (x + w, y + k), (x + w, y + h - k), (x, y + h)]
    if kind == "taper-out":     # narrow left, wide right (decoder, embedding)
        k = h * 0.16
        return [(x, y + k), (x + w, y), (x + w, y + h), (x, y + h - k)]
    if kind == "parallelogram":
        k = min(w * 0.18, h * 0.5)
        return [(x + k, y), (x + w, y), (x + w - k, y + h), (x, y + h)]
    if kind == "trapezoid":
        k = min(w * 0.18, h * 0.6)
        return [(x + k, y), (x + w - k, y), (x + w, y + h), (x, y + h)]
    if kind == "hexagon":
        k = min(h * 0.35, w * 0.25)
        return [(x + k, y), (x + w - k, y), (x + w, y + h / 2), (x + w - k, y + h), (x + k, y + h), (x, y + h / 2)]
    if kind == "octagon":
        k = min(w, h) * 0.29
        return [(x + k, y), (x + w - k, y), (x + w, y + k), (x + w, y + h - k), (x + w - k, y + h),
                (x + k, y + h), (x, y + h - k), (x, y + k)]
    if kind == "chevron":
        k = min(h * 0.4, w * 0.3)
        return [(x, y), (x + w - k, y), (x + w, y + h / 2), (x + w - k, y + h), (x, y + h), (x + k, y + h / 2)]
    if kind == "diamond":
        return [(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h), (x, y + h / 2)]
    if kind == "triangle":
        return [(x + w / 2, y), (x + w, y + h), (x, y + h)]
    if kind == "pinch":         # bottleneck: wide - narrow - wide
        k = h * 0.2
        return [(x, y), (x + w / 2, y + k), (x + w, y), (x + w, y + h), (x + w / 2, y + h - k), (x, y + h)]
    raise ValueError(kind)


# ------------------------------------------------------------- builders --

def box_size(pad_w=1.0, pad_h=1.0, min_w=26.0, min_h=17.0, extra_w=0.0, extra_h=0.0):
    def size(lw, lh, d3, p):
        w = max(min_w, lw * pad_w + 2 * PAD_X + extra_w)
        h = max(min_h, lh * pad_h + 2 * PAD_Y + extra_h)
        if d3:
            w, h = w + DEPTH[0], h + DEPTH[1]
        return w, h
    return size


def box_draw(kind="rect", rx=2.2, dash=None, decor=None, flat_kind=None):
    def draw(g: Geo):
        fx, fy, fw, fh = g.face()
        if g.d3:
            out = extrude(outline(kind, fx, fy, fw, fh), g.dx, g.dy, g.paint, g.st, g.sw, dash)
        else:
            k = flat_kind or kind
            if k == "rect":
                out = [rect(fx, fy, fw, fh, g.paint.fill, g.st, g.sw, rx=rx, dash=dash)]
            elif k == "pill":
                out = [rect(fx, fy, fw, fh, g.paint.fill, g.st, g.sw, rx=fh / 2, dash=dash)]
            else:
                out = [poly(outline(k, fx, fy, fw, fh), g.paint.fill, g.st, g.sw, dash)]
        if decor:
            out += decor(g, fx, fy, fw, fh)
        return out
    return draw


def fixed(w, h, w3=None, h3=None):
    def size(lw, lh, d3, p):
        if d3 and w3 is not None:
            return w3, h3
        return w, h
    return size


# ------------------------------------------------------------ decorators --

def stacked_draw(kind="rect", n=3, step=2.6):
    """n copies offset up-right behind the front box (multi-head attention)."""
    inner = box_draw(kind)

    def draw(g: Geo):
        out = []
        off = step * (n - 1)
        for i in range(n - 1, -1, -1):
            sub = Geo(g.x + i * step, g.y + off - i * step, g.w - off, g.h - off, g.paint, g.d3, g.dx, g.dy,
                      g.sw, g.stroke, g.params)
            if i:
                sub.paint = Paint(shade(g.paint.fill, 0.04 * i), g.paint.stroke, g.paint.top, g.paint.side)
            out += inner(sub)
        return out
    return draw


def stacked_size(n=3, step=2.6):
    base = box_size()

    def size(lw, lh, d3, p):
        w, h = base(lw, lh, d3, p)
        return w + step * (n - 1), h + step * (n - 1)
    return size


def _loop_above(g, fx, fy, fw, fh):
    # recurrent loop arrow on top of the face
    cx, top = fx + fw * 0.5, fy
    r = 3.2
    d = (f"M {_f(cx - r)} {_f(top)} C {_f(cx - r)} {_f(top - 2 * r)}, {_f(cx + r)} {_f(top - 2 * r)}, "
         f"{_f(cx + r)} {_f(top - 0.4)}")
    head = [(cx + r - 1.6, top - 2.2), (cx + r + 1.6, top - 2.2), (cx + r, top - 0.2)]
    return [path(d, "none", g.st, 0.8), poly(head, g.st, g.st, 0.4)]


def _skip_arc(g, fx, fy, fw, fh):
    y = fy + 2.2
    d = f"M {_f(fx + 3)} {_f(y + 2)} Q {_f(fx + fw / 2)} {_f(y - 4)} {_f(fx + fw - 3)} {_f(y + 2)}"
    return [path(d, "none", g.st, 0.6, dash="1.4 1")]


# ---------------------------------------------------------------- icons --

def _image(g: Geo):
    out = []
    n = 3 if g.d3 else 1
    off = 3.0
    fw, fh = g.w - off * (n - 1), g.h - off * (n - 1)
    tints = [shade(g.paint.fill, -0.05), shade(g.paint.fill, 0.02), g.paint.fill]
    for i in range(n):
        k = n - 1 - i
        x, y = g.x + off * k, g.y + off * (n - 1 - k) * 0 + (off * (n - 1) - off * k)
        out.append(rect(x, y, fw, fh, tints[i] if n > 1 else g.paint.fill, g.st, g.sw, rx=1.2))
    x, y = g.x, g.y + off * (n - 1)
    # mountains + sun on the front frame
    out.append(poly([(x + fw * 0.12, y + fh * 0.82), (x + fw * 0.40, y + fh * 0.42), (x + fw * 0.62, y + fh * 0.82)],
                    g.st, g.st, 0.4))
    out.append(poly([(x + fw * 0.45, y + fh * 0.82), (x + fw * 0.66, y + fh * 0.55), (x + fw * 0.88, y + fh * 0.82)],
                    shade(g.st, 0.2), shade(g.st, 0.2), 0.4))
    out.append(circle(x + fw * 0.74, y + fh * 0.30, min(fw, fh) * 0.09, g.st, g.st, 0.3))
    return out


def _cells(vertical: bool, n: int):
    def draw(g: Geo):
        out = []
        if vertical:
            ch = g.h / n
            for i in range(n):
                out.append(rect(g.x, g.y + i * ch, g.w, ch, g.paint.fill if i % 2 == 0 else g.paint.top, g.st, 0.8))
        else:
            cw = g.w / n
            for i in range(n):
                out.append(rect(g.x + i * cw, g.y, cw, g.h, g.paint.fill if i % 2 == 0 else g.paint.top, g.st, 0.8))
        return out
    return draw


def _grid(g: Geo, n=3):
    out = [rect(g.x, g.y, g.w, g.h, g.paint.fill, g.st, g.sw)]
    for i in range(1, n):
        out.append(line(g.x + g.w * i / n, g.y, g.x + g.w * i / n, g.y + g.h, g.st, 0.6))
        out.append(line(g.x, g.y + g.h * i / n, g.x + g.w, g.y + g.h * i / n, g.st, 0.6))
    return out


def _wave_circle(g: Geo):
    cx, cy, r = g.x + g.w / 2, g.y + g.h / 2, min(g.w, g.h) / 2
    pts = []
    for i in range(25):
        t = i / 24
        pts.append((cx - r * 0.7 + 1.4 * r * t, cy - r * 0.38 * math.sin(t * 2 * math.pi)))
    d = "M " + " L ".join(f"{_f(a)} {_f(b)}" for a, b in pts)
    return [circle(cx, cy, r, g.paint.fill, g.st, g.sw), path(d, "none", g.st, 0.8)]


def _gaussian(g: Geo):
    out = [rect(g.x, g.y, g.w, g.h, g.paint.fill, g.st, g.sw, rx=1.5)]
    pts = []
    for i in range(31):
        t = -3 + 6 * i / 30
        pts.append((g.x + 2 + (g.w - 4) * (t + 3) / 6, g.y + g.h - 2.5 - (g.h - 5) * math.exp(-t * t / 2)))
    out.append(path("M " + " L ".join(f"{_f(a)} {_f(b)}" for a, b in pts), "none", g.st, 0.9))
    return out


def _neurons(g: Geo, n=4):
    out = [rect(g.x, g.y, g.w, g.h, g.paint.top, g.st, 0.6, rx=g.w / 2, dash="1.5 1.2")]
    r = min(g.w * 0.36, g.h / (n * 2.6))
    for i in range(n):
        cy = g.y + g.h * (i + 0.5) / n
        out.append(circle(g.x + g.w / 2, cy, r, g.paint.fill, g.st, 0.8))
    return out


def _neuron(g: Geo):
    return [circle(g.x + g.w / 2, g.y + g.h / 2, min(g.w, g.h) / 2, g.paint.fill, g.st, g.sw)]


def _cylinder(g: Geo):
    ry = min(3.2, g.h * 0.16)
    x, y, w, h = g.x, g.y, g.w, g.h
    d = (f"M {_f(x)} {_f(y + ry)} L {_f(x)} {_f(y + h - ry)} A {_f(w / 2)} {_f(ry)} 0 0 0 {_f(x + w)} {_f(y + h - ry)} "
         f"L {_f(x + w)} {_f(y + ry)}")
    return [path(d, g.paint.fill, g.st, g.sw), ellipse(x + w / 2, y + ry, w / 2, ry, g.paint.top, g.st, g.sw)]


def _document(g: Geo):
    x, y, w, h = g.face()
    k = min(3.0, h * 0.14)
    d = (f"M {_f(x)} {_f(y)} L {_f(x + w)} {_f(y)} L {_f(x + w)} {_f(y + h - k)} "
         f"C {_f(x + w * 0.75)} {_f(y + h - 2.6 * k)}, {_f(x + w * 0.25)} {_f(y + h + 0.6 * k)}, {_f(x)} {_f(y + h - k)} Z")
    return [path(d, g.paint.fill, g.st, g.sw)]


def _cloud(g: Geo):
    x, y, w, h = g.face()
    d = (f"M {_f(x + w * 0.22)} {_f(y + h)} "
         f"C {_f(x - w * 0.05)} {_f(y + h)}, {_f(x - w * 0.02)} {_f(y + h * 0.48)}, {_f(x + w * 0.20)} {_f(y + h * 0.5)} "
         f"C {_f(x + w * 0.18)} {_f(y + h * 0.08)}, {_f(x + w * 0.55)} {_f(y - h * 0.05)}, {_f(x + w * 0.62)} {_f(y + h * 0.28)} "
         f"C {_f(x + w * 0.75)} {_f(y + h * 0.12)}, {_f(x + w * 0.98)} {_f(y + h * 0.25)}, {_f(x + w * 0.88)} {_f(y + h * 0.52)} "
         f"C {_f(x + w * 1.06)} {_f(y + h * 0.6)}, {_f(x + w * 1.02)} {_f(y + h)}, {_f(x + w * 0.8)} {_f(y + h)} Z")
    return [path(d, g.paint.fill, g.st, g.sw)]


def _cylinder3d(g: Geo):
    return _cylinder(g)


def _sphere(g: Geo):
    cx, cy, r = g.x + g.w / 2, g.y + g.h / 2, min(g.w, g.h) / 2
    return [circle(cx, cy, r, g.paint.fill, g.st, g.sw),
            ellipse(cx, cy, r, r * 0.32, "none", g.st, 0.5, dash="1.2 1"),
            ellipse(cx - r * 0.35, cy - r * 0.38, r * 0.22, r * 0.14, g.paint.top, "none", 0)]


def _pyramid(g: Geo):
    x, y, w, h = g.x, g.y, g.w, g.h
    apex = (x + w * 0.45, y)
    front = [apex, (x + w * 0.8, y + h), (x, y + h)]
    side = [apex, (x + w, y + h * 0.78), (x + w * 0.8, y + h)]
    return [poly(side, g.paint.side, g.st, g.sw), poly(front, g.paint.fill, g.st, g.sw)]


def _user(g: Geo):
    cx = g.x + g.w / 2
    r = g.w * 0.24
    body = (f"M {_f(g.x)} {_f(g.y + g.h)} C {_f(g.x)} {_f(g.y + g.h * 0.52)}, {_f(g.x + g.w)} {_f(g.y + g.h * 0.52)}, "
            f"{_f(g.x + g.w)} {_f(g.y + g.h)} Z")
    return [path(body, g.paint.fill, g.st, g.sw), circle(cx, g.y + r + 0.5, r, g.paint.fill, g.st, g.sw)]


def _server(g: Geo):
    out, n = [], 3
    hh = g.h / n
    for i in range(n):
        y = g.y + i * hh
        out.append(rect(g.x, y, g.w, hh - 0.8, g.paint.fill, g.st, g.sw, rx=1))
        out.append(circle(g.x + g.w - 3.5, y + hh / 2 - 0.4, 0.9, g.st, g.st, 0.2))
        out.append(line(g.x + 2.5, y + hh / 2 - 0.4, g.x + g.w * 0.5, y + hh / 2 - 0.4, g.st, 0.6))
    return out


def _gpu(g: Geo):
    out = [rect(g.x, g.y, g.w, g.h, g.paint.fill, g.st, g.sw, rx=1.5),
           rect(g.x + g.w * 0.3, g.y + g.h * 0.25, g.w * 0.4, g.h * 0.5, g.paint.top, g.st, 0.7)]
    for i in range(5):
        x = g.x + g.w * (0.2 + 0.15 * i)
        out.append(line(x, g.y + g.h, x, g.y + g.h + 1.8, g.st, 0.7))
    return out


def _sensor(g: Geo):
    cx, cy = g.x + g.w / 2, g.y + g.h * 0.62
    out = [circle(cx, cy, g.w * 0.16, g.paint.fill, g.st, g.sw)]
    for k in (0.32, 0.48):
        r = g.w * k
        out.append(path(f"M {_f(cx - r * 0.7)} {_f(cy - r * 0.7)} A {_f(r)} {_f(r)} 0 0 1 {_f(cx + r * 0.7)} {_f(cy - r * 0.7)}",
                        "none", g.st, 0.8))
    return out


def _port(g: Geo):
    """Link to another module / the figure's input or output: a square-cornered dashed box."""
    return [rect(g.x, g.y, g.w, g.h, "#FFFFFF", g.st, 0.9, dash="2 1.2")]


# ---------------------------------------------------------------- conv --

def parse_dims(s: str | None) -> list[int]:
    if not s:
        return []
    return [int(v) for v in re.findall(r"\d+", s)]


def _conv_geom(p: dict) -> tuple[float, float, float]:
    """thickness (front width), height, recede depth — PlotNeuralNet-style."""
    dims = p.get("dims") or []
    if len(dims) >= 3:
        H, W, C = dims[0], dims[1], dims[2]
    elif len(dims) == 2:
        H, W, C = dims[0], dims[0], dims[1]
    elif len(dims) == 1:
        H, W, C = 1, 1, dims[0]
    else:
        H, W, C = 32, 32, 64
    t = max(3.0, min(16.0, 2.0 + 1.5 * math.log2(max(C, 1))))
    hh = max(14.0, min(44.0, 7.0 + 5.0 * math.log2(max(H, 1))))
    dep = max(6.0, min(24.0, 3.0 + 2.8 * math.log2(max(W, 1))))
    return t, hh, dep


def _conv_size(lw, lh, d3, p):
    t, hh, dep = _conv_geom(p)
    if not d3:
        return box_size(min_w=30)(lw, lh, False, p)
    return t + dep * 0.7, hh + dep * 0.5


def _conv_draw(g: Geo):
    if not g.d3:
        return box_draw("rect")(g)
    t, hh, dep = _conv_geom(g.params)
    dx, dy = dep * 0.7, dep * 0.5
    return extrude(outline("rect", g.x, g.y + dy, g.w - dx, g.h - dy), dx, dy, g.paint, g.st, 0.8)


def _feature_stack(g: Geo):
    out, n = [], 3
    step = 3.0
    if g.d3:
        fw = g.w - step * (n - 1)
        fh = g.h - step * (n - 1)
        for i in range(n - 1, -1, -1):
            out += extrude(outline("rect", g.x + i * step, g.y + (n - 1 - i) * step, fw - 4, fh), 4, 0.01, g.paint, g.st, 0.8)
        return out
    fw, fh = g.w - step * (n - 1), g.h - step * (n - 1)
    for i in range(n - 1, -1, -1):
        out.append(rect(g.x + i * step, g.y + (n - 1 - i) * step, fw, fh, g.paint.fill, g.st, 0.8, rx=1))
    return out


# --------------------------------------------------------------- ops --

def _op_draw(sym: str):
    def draw(g: Geo):
        cx, cy, r = g.x + g.w / 2, g.y + g.h / 2, min(g.w, g.h) / 2
        out = [circle(cx, cy, r, "#FFFFFF", g.st, 1.0)]
        k = r * 0.58
        if sym in ("+", "xor"):
            out += [line(cx - k, cy, cx + k, cy, g.st, 1.0), line(cx, cy - k, cx, cy + k, g.st, 1.0)]
        elif sym == "x":
            k2 = k * 0.75
            out += [line(cx - k2, cy - k2, cx + k2, cy + k2, g.st, 1.0), line(cx - k2, cy + k2, cx + k2, cy - k2, g.st, 1.0)]
        elif sym == "o.":
            out.append(circle(cx, cy, r * 0.22, g.st, g.st, 0.2))
        elif sym == "split":
            out += [line(cx - k, cy, cx, cy, g.st, 0.9), line(cx, cy, cx + k, cy - k * 0.8, g.st, 0.9),
                    line(cx, cy, cx + k, cy + k * 0.8, g.st, 0.9)]
        else:
            from .text import text_width
            size = r * 1.25
            avail = 2 * r - 2.6
            tw = text_width(sym, size)
            if tw > avail:
                size *= avail / tw
            out.append(text_c(cx, cy, sym, size, g.st, bold=True, italic=sym in ("σ",)))
        return out
    return draw


# ----------------------------------------------------------- registry --

SHAPES: dict[str, ShapeDef] = {}


def _add(s: ShapeDef):
    SHAPES[s.id] = s


# basic 2D (16)
for sid, kind, kw, extra in [
    ("rect", "rect", ("box",), {}),
    ("rounded-rect", "rect", ("rounded",), {}),
    ("parallelogram", "parallelogram", ("io",), {"extra_w": 10}),
    ("trapezoid", "trapezoid", (), {"extra_w": 10}),
    ("hexagon", "hexagon", ("process",), {"extra_w": 10}),
    ("octagon", "octagon", ("stop",), {"extra_w": 8, "extra_h": 4}),
    ("chevron", "chevron", ("step", "stage"), {"extra_w": 14}),
    ("diamond", "diamond", ("decision",), {"pad_w": 1.5, "pad_h": 1.9}),
    ("triangle", "triangle", (), {"pad_w": 1.8, "pad_h": 1.4, "extra_h": 8}),
]:
    if sid == "triangle":
        _add(ShapeDef(sid, "basic2d", "block", "inside", box_draw(kind), box_size(**extra), kw, can3d=False,
                      face=lambda g: (g.x + g.w * 0.2, g.y + g.h * 0.42, g.w * 0.6, g.h * 0.56)))
        continue
    rx = 0 if sid == "rect" else 2.2
    _add(ShapeDef(sid, "basic2d", "block", "inside", box_draw(kind, rx=rx), box_size(**extra), kw))
_add(ShapeDef("square", "basic2d", "block", "inside", box_draw("rect", rx=0),
              lambda lw, lh, d3, p: (lambda s: (s + (DEPTH[0] if d3 else 0), s + (DEPTH[1] if d3 else 0)))(max(lw + 2 * PAD_X, lh + 2 * PAD_Y, 22)), ("square",)))
_add(ShapeDef("pill", "basic2d", "block", "inside", box_draw("rect", flat_kind="pill"), box_size(extra_w=6), ("pill", "terminal")))
_add(ShapeDef("ellipse", "basic2d", "block", "inside",
              lambda g: [ellipse(g.x + g.w / 2, g.y + g.h / 2, g.w / 2, g.h / 2, g.paint.fill, g.st, g.sw)],
              lambda lw, lh, d3, p: (lw * 1.3 + 8, lh * 1.5 + 6), ("ellipse", "oval"), can3d=False, pptx="ellipse"))
_add(ShapeDef("circle", "basic2d", "block", "inside",
              lambda g: [circle(g.x + g.w / 2, g.y + g.h / 2, min(g.w, g.h) / 2, g.paint.fill, g.st, g.sw)],
              lambda lw, lh, d3, p: (lambda s: (s, s))(max(lw * 1.15 + 6, lh * 1.3 + 6, 18)), ("circle",), can3d=False, pptx="ellipse"))
_add(ShapeDef("document", "basic2d", "io", "inside", _document, box_size(extra_h=4), ("document", "file", "report"), can3d=False))
_add(ShapeDef("cylinder", "basic2d", "io", "inside", _cylinder, box_size(extra_h=8), ("cylinder", "storage"), can3d=False, pptx="can"))
_add(ShapeDef("cloud", "basic2d", "io", "inside", _cloud, box_size(pad_w=1.2, extra_h=8, extra_w=6), ("cloud",), can3d=False, pptx="cloud"))

# solid 3D primitives (10) — always drawn in 3D
def _always3d_size(extra=1.6, **kw):
    base = box_size(**kw)

    def size(lw, lh, d3, p):
        w, h = base(lw, lh, False, p)
        return w + DEPTH[0] * extra, h + DEPTH[1] * extra
    return size


def _solid(sid, kind, size, kw, depth, pptx="cube"):
    _add(ShapeDef(sid, "solid3d", "block", "inside", box_draw(kind), size, kw, pptx=pptx, force3d=True, depth=depth))


_solid("cube", "rect", lambda lw, lh, d3, p: (lambda s: (s + DEPTH[0] * 1.6, s + DEPTH[1] * 1.6))(max(lw + 2 * PAD_X, lh + 2 * PAD_Y, 24)), ("cube",), 1.6)
_solid("cuboid", "rect", _always3d_size(1.6), ("cuboid", "3d box"), 1.6)
_solid("box-3d", "rect", _always3d_size(1.0), ("block 3d",), 1.0)
_solid("slab", "rect", _always3d_size(2.6, min_h=12), ("slab", "plate"), 2.6)
_solid("frustum", "taper-in", _always3d_size(1.6, extra_w=6, extra_h=6), ("frustum", "funnel"), 1.6, "trapezoid")
_solid("prism", "hexagon", _always3d_size(1.6, extra_w=10), ("prism",), 1.6, "hexagon")
_add(ShapeDef("feature-stack", "solid3d", "conv", "below", _feature_stack, fixed(22, 30, 30, 34), ("feature map", "feature maps", "activation map")))
_add(ShapeDef("cylinder-3d", "solid3d", "io", "below", _cylinder3d, fixed(22, 26), ("drum",), can3d=False, pptx="can"))
_add(ShapeDef("pyramid", "solid3d", "block", "below", _pyramid, fixed(26, 24), ("pyramid", "hierarchy"), can3d=False, pptx="triangle"))
_add(ShapeDef("sphere", "solid3d", "block", "below", _sphere, fixed(22, 22), ("sphere", "ball"), can3d=False, pptx="ellipse"))

# neural-network layers (34)
NN = [
    # id, cat, label, draw, size, keywords
    ("conv", "conv", "below", _conv_draw, _conv_size, ("conv", "convolution", "conv1d", "conv2d", "conv3d", "depthwise", "separable")),
    ("pool", "pool", "below", _conv_draw, _conv_size, ("pool", "maxpool", "avgpool", "pooling", "global average pool")),
    ("upsample", "up", "below", _conv_draw, _conv_size, ("upsample", "upsampling", "interpolate", "unpool")),
    ("deconv", "up", "below", _conv_draw, _conv_size, ("deconv", "convtranspose", "transposed conv", "upconv")),
    ("dense", "dense", "inside", box_draw("rect"), box_size(), ("linear", "dense", "fc", "fully connected", "mlp", "feed-forward", "feedforward", "ffn", "projection", "proj", "classifier", "head")),
    ("dense-neurons", "dense", "below", _neurons, fixed(12, 40), ("neurons", "perceptron layer"), False),
    ("neuron", "dense", "below", _neuron, fixed(11, 11), ("neuron", "unit", "node"), False),
    ("embedding", "embed", "inside", box_draw("taper-out", flat_kind="taper-out"), box_size(extra_w=8, extra_h=9), ("embedding", "embed", "lookup")),
    ("token-row", "embed", "below", _cells(False, 5), fixed(36, 8), ("tokens", "token", "sequence"), False),
    ("patch-grid", "embed", "below", lambda g: _grid(g, 3), fixed(22, 22), ("patch", "patches", "patchify"), False),
    ("positional-encoding", "embed", "below", _wave_circle, fixed(15, 15), ("positional", "position encoding", "pos enc"), False),
    ("attention", "attn", "inside", box_draw("rect"), box_size(), ("attention", "self-attention", "cross-attention")),
    ("multi-head-attention", "attn", "inside", stacked_draw(), stacked_size(), ("multi-head", "multihead", "mha")),
    ("transformer-block", "attn", "inside", box_draw("rect", rx=3), box_size(extra_h=4), ("transformer", "encoder layer", "decoder layer", "transformer block")),
    ("lstm", "rnn", "inside", box_draw("rect", decor=_loop_above), box_size(), ("lstm", "bilstm")),
    ("gru", "rnn", "inside", box_draw("rect", decor=_loop_above), box_size(), ("gru", "bigru")),
    ("rnn", "rnn", "inside", box_draw("rect", decor=_loop_above), box_size(), ("rnn", "recurrent")),
    ("residual-block", "block", "inside", box_draw("rect", decor=_skip_arc), box_size(extra_h=3), ("residual", "resblock", "res block")),
    ("bottleneck", "block", "inside", box_draw("pinch", flat_kind="pinch"), box_size(extra_h=6), ("bottleneck",)),
    ("norm", "norm", "inside", box_draw("rect"), box_size(min_w=20, min_h=15), ("batchnorm", "layernorm", "groupnorm", "instancenorm", "rmsnorm", "norm", "normalization", "bn", "ln")),
    ("dropout", "drop", "inside", box_draw("rect", dash="2.2 1.4"), box_size(min_w=20, min_h=15), ("dropout", "droppath", "stochastic depth")),
    ("activation", "act", "inside", box_draw("rect", rx=4, flat_kind="pill"), box_size(min_w=20, min_h=15), ("relu", "gelu", "silu", "swish", "elu", "leaky", "leakyrelu", "mish", "prelu", "sigmoid", "tanh", "activation", "glu", "selu")),
    ("softmax", "act", "inside", box_draw("rect", rx=4, flat_kind="pill"), box_size(min_w=20, min_h=15), ("softmax", "log-softmax", "logsoftmax")),
    ("flatten", "dense", "inside", box_draw("taper-in", flat_kind="taper-in"), box_size(extra_w=8, extra_h=9), ("flatten", "unflatten", "reshape", "view")),
    ("latent", "embed", "below", _cells(True, 4), fixed(9, 30), ("latent", "z", "code"), False),
    ("gaussian", "embed", "below", _gaussian, fixed(26, 17), ("gaussian", "sampling", "reparameterization", "reparam", "distribution", "noise"), False),
    ("generator", "block", "inside", box_draw("taper-out", flat_kind="taper-out"), box_size(extra_w=8, extra_h=6), ("generator",)),
    ("discriminator", "block", "inside", box_draw("taper-in", flat_kind="taper-in"), box_size(extra_w=8, extra_h=6), ("discriminator", "critic")),
    ("encoder", "block", "inside", box_draw("taper-in", flat_kind="taper-in"), box_size(extra_w=8, extra_h=8), ("encoder",)),
    ("decoder", "block", "inside", box_draw("taper-out", flat_kind="taper-out"), box_size(extra_w=8, extra_h=8), ("decoder",)),
    ("image", "io", "below", _image, fixed(26, 21, 32, 27), ("image", "img", "photo", "picture", "frame", "scan", "mri", "x-ray"), False),
    ("vector", "io", "below", _cells(True, 5), fixed(9, 32), ("vector", "logits", "scores", "classes", "probabilities", "prediction", "output vector"), False),
    ("tensor", "conv", "below", _conv_draw, _conv_size, ("tensor", "feature volume")),
    ("block", "block", "inside", box_draw("rect"), box_size(), ("module", "layer")),
]
for row in NN:
    sid, cat, lab, draw, size, kw = row[:6]
    c3 = row[6] if len(row) > 6 else True
    _add(ShapeDef(sid, "nn", cat, lab, draw, size, kw, can3d=c3))

# multi-head attention: stacked copies behind (drawn by renderer as a 2-layer stack)
SHAPES["multi-head-attention"].pptx = "stack"
SHAPES["multi-head-attention"].face = lambda g: Geo(g.x, g.y + 5.2, g.w - 5.2, g.h - 5.2, g.paint, g.d3, g.dx, g.dy).face()

# operators (20)
OPS = {
    "add": "+", "mul": "x", "hadamard": "o.", "xor": "xor", "dot": "·", "matmul": "×", "concat": "‖",
    "sum": "Σ", "transpose": "T", "split": "split", "scale": "÷", "mean": "μ", "max": "max",
    "sigmoid": "σ", "tanh": "tanh", "softmax": "SM", "mask": "M", "stopgrad": "sg", "argmax": "arg", "relu": "R",
}
for name, sym in OPS.items():
    _add(ShapeDef(f"op-{name}", "op", "op", "none", _op_draw(sym), fixed(2 * OP_R, 2 * OP_R), (name,),
                  can3d=False, pptx="ellipse", symbol=sym))

# io / system (8)
_add(ShapeDef("database", "io", "io", "below", _cylinder, fixed(20, 24), ("database", "db", "dataset", "data store", "vector store", "vector db", "vector database"), False, "can"))
_add(ShapeDef("file", "io", "io", "below", lambda g: _document(Geo(g.x, g.y, g.w, g.h, g.paint, False, sw=g.sw, stroke=g.stroke)),
              fixed(18, 23), ("file", "csv", "json"), False))
_add(ShapeDef("text-input", "io", "io", "below",
              lambda g: _document(Geo(g.x, g.y, g.w, g.h, g.paint, False, sw=g.sw, stroke=g.stroke))
              + [line(g.x + 3, g.y + g.h * (0.25 + 0.17 * i), g.x + g.w - 3, g.y + g.h * (0.25 + 0.17 * i), g.st, 0.6) for i in range(3)],
              fixed(18, 23), ("text", "sentence", "caption", "prompt", "query", "document input"), False))
_add(ShapeDef("user", "io", "io", "below", _user, fixed(16, 19), ("user", "person", "client"), False))
_add(ShapeDef("server", "io", "io", "below", _server, fixed(20, 24), ("server", "service", "backend"), False))
_add(ShapeDef("gpu", "io", "io", "below", _gpu, fixed(24, 15), ("gpu", "accelerator", "tpu"), False))
_add(ShapeDef("sensor", "io", "io", "below", _sensor, fixed(18, 18), ("sensor", "camera", "lidar", "signal"), False))
def _port_size(lw, lh, d3, p):
    side = max(18.0, lh + 2 * PAD_Y, lw + 2 * PAD_X)      # square (user decision 2026-11-20)
    return side, side


_add(ShapeDef("port", "io", "io", "inside", _port, _port_size, ("port",), False))

from . import shapes_more  # noqa: E402  (42 more shapes: data / security / vision / training)


# ------------------------------------------------------------ inference --

INFER_ORDER = [
    "multi-head-attention", "attention", "transformer-block", "lstm", "gru", "rnn", "deconv", "upsample",
    "conv", "pool", "norm", "dropout", "softmax", "activation", "embedding", "positional-encoding",
    "patch-grid", "token-row", "flatten", "residual-block", "bottleneck", "latent", "gaussian",
    "generator", "discriminator", "encoder", "decoder", "image", "text-input", "database", "vector",
    "user", "server", "gpu", "sensor", "cloud", "dense", "feature-stack",
]
INFER_ORDER = shapes_more.NEW_INFER_FIRST + INFER_ORDER[:INFER_ORDER.index("dense")] + shapes_more.NEW_INFER + \
    INFER_ORDER[INFER_ORDER.index("dense"):]


DATA_SHAPES = {"latent", "gaussian", "image", "vector", "tensor", "token-row", "patch-grid"}


def infer_shape(text: str) -> str:
    head = re.split(r"\s+(?:→|->)\s+", text, maxsplit=1)
    if len(head) > 1 and re.search(r"[A-Za-z]", head[0]):
        text = head[0]          # 'ECDF → Gaussian latent': the step, not what it produces
    text = re.sub(r"\$[^$]*\$", " ", text)       # maths are symbols, not names ($z_{b,m}$ is no latent)
    t = " " + re.sub(r"[_]", " ", text.lower()) + " "
    words = re.findall(r"[a-z]+", t)
    last = words[-1] if words else ""
    for sid in INFER_ORDER:
        for kw in SHAPES[sid].keywords:
            if re.search(r"(?<![a-z])" + re.escape(kw) + r"(?![a-z])", t):
                # the last word names what it is: 'Latent renormalisation' is a step on a latent,
                # 'Top-k Retriever' a retriever, not a latent code / a top-k chart
                if (sid in DATA_SHAPES or sid in shapes_more.ICONS) and len(words) > 1 and kw not in last and \
                        re.search(r"(tion|sion|ing|ment|ance|ence|age|er|or)$", last):
                    break
                return sid
    return "block"


def op_shape(name: str) -> str:
    return f"op-{name}" if f"op-{name}" in SHAPES else "op-add"


CATEGORY_INDEX = {"conv": 0, "dense": 1, "act": 2, "pool": 3, "attn": 4, "norm": 5, "embed": 2,
                  "rnn": 3, "up": 0, "drop": 5, "block": 1, "io": 5, "other": 1, "op": 0}
