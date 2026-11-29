"""More shapes (user request 2026-11-23): tabular / statistics ML, security / network,
graph / vision / signal, and training / RL / LLM. Registered into `shapes.SHAPES` on import.

Icons ("below": the label sits under the icon) have a fixed size; "inside" shapes grow with their text.
Everything is drawn from the box geometry and the palette paint, so the shapes follow the palette,
3D off, the highlight stroke and every export (SVG → PDF / EPS / PPTX / TikZ) like the others."""
from __future__ import annotations

import math

from .shapes import (Geo, ShapeDef, _add, _document, _f, _user, box_size, circle, ellipse, fixed, line, path, poly,
                     rect, stacked_draw, stacked_size)
from .styles import mix, shade

# ------------------------------------------------------------------ helpers --


def _dark(g: Geo, t: float = 0.55) -> str:
    """A deeper tone of the fill toward the stroke (for 'filled' cells, bars, selected items)."""
    return mix(g.paint.fill, g.st, t)


def _arrow_head(x, y, dx, dy, color, s=1.8):
    L = math.hypot(dx, dy) or 1
    ux, uy = dx / L, dy / L
    return poly([(x, y), (x - ux * s * 1.6 - uy * s, y - uy * s * 1.6 + ux * s),
                 (x - ux * s * 1.6 + uy * s, y - uy * s * 1.6 - ux * s)], color, color, 0.3)


def _cells_grid(g: Geo, rows: int, cols: int, level, x=None, y=None, w=None, h=None, sw=0.5):
    """A grid whose cell (r, c) is filled with level(r, c) in 0..1 (0 = fill, 1 = deep tone)."""
    x = g.x if x is None else x
    y = g.y if y is None else y
    w = g.w if w is None else w
    h = g.h if h is None else h
    cw, ch = w / cols, h / rows
    out = []
    for r in range(rows):
        for c in range(cols):
            out.append(rect(x + c * cw, y + r * ch, cw, ch, mix(g.paint.fill, g.st, 0.85 * level(r, c)), g.st, sw))
    out.append(rect(x, y, w, h, "none", g.st, g.sw))
    return out


def _rand(k: int) -> float:
    """Deterministic 0..1 values (same drawing every time)."""
    return (math.sin(k * 12.9898 + 78.233) * 43758.5453) % 1.0


# -------------------------------------------------------------- tabular / stats --

def _table(g: Geo):
    out = [rect(g.x, g.y, g.w, g.h, g.paint.fill, g.st, g.sw, rx=1)]
    hh = g.h / 4.5
    out.append(rect(g.x, g.y, g.w, hh, shade(g.paint.fill, -0.10), g.st, g.sw, rx=1))
    for i in (1, 2):
        out.append(line(g.x + g.w * i / 3, g.y, g.x + g.w * i / 3, g.y + g.h, g.st, 0.5))
    for k in range(1, 4):
        y = g.y + hh + (g.h - hh) * k / 4
        out.append(line(g.x, y, g.x + g.w, y, g.st, 0.4))
    return out


def _matrix(g: Geo):
    out = _cells_grid(g, 4, 4, lambda r, c: 0.0, x=g.x + 2.5, w=g.w - 5)
    for x, s in ((g.x, 1), (g.x + g.w, -1)):           # brackets
        out.append(path(f"M {_f(x + 2 * s)} {_f(g.y)} L {_f(x)} {_f(g.y)} L {_f(x)} {_f(g.y + g.h)} "
                        f"L {_f(x + 2 * s)} {_f(g.y + g.h)}", "none", g.st, 0.9))
    return out


def _heatmap(g: Geo):
    return _cells_grid(g, 4, 4, lambda r, c: _rand(r * 4 + c + 3))


def _corr(g: Geo):
    def lv(r, c):
        return 1.0 if r == c else 0.15 + 0.6 * _rand(min(r, c) * 5 + max(r, c))
    return _cells_grid(g, 4, 4, lv)


def _histogram(g: Geo):
    hs = [0.3, 0.62, 1.0, 0.74, 0.42, 0.2]
    bw = (g.w - 2) / len(hs)
    out = []
    for i, h in enumerate(hs):
        bh = (g.h - 2) * h
        out.append(rect(g.x + 1 + i * bw, g.y + g.h - 1 - bh, bw, bh, g.paint.fill if i % 2 else shade(g.paint.fill, -0.06),
                        g.st, 0.7))
    out.append(line(g.x, g.y + g.h - 1, g.x + g.w, g.y + g.h - 1, g.st, 1.0))
    return out


def _distribution(g: Geo):
    pts = []
    for i in range(33):
        t = i / 32
        v = (t ** 1.6) * math.exp(-6 * t) * 9.0          # right-skewed density
        pts.append((g.x + 1 + (g.w - 2) * t, g.y + g.h - 1.2 - (g.h - 3) * min(1.0, v / 0.218)))
    d = "M " + " L ".join(f"{_f(a)} {_f(b)}" for a, b in pts)
    area = d + f" L {_f(g.x + g.w - 1)} {_f(g.y + g.h - 1.2)} L {_f(g.x + 1)} {_f(g.y + g.h - 1.2)} Z"
    return [path(area, g.paint.fill, "none", 0), path(d, "none", g.st, 1.0),
            line(g.x, g.y + g.h - 1.2, g.x + g.w, g.y + g.h - 1.2, g.st, 0.9)]


def _funnel_pts(x, y, w, h):
    return [(x, y), (x + w, y), (x + w * 0.6, y + h * 0.74), (x + w * 0.6, y + h), (x + w * 0.4, y + h),
            (x + w * 0.4, y + h * 0.74)]


def _funnel(g: Geo):
    return [poly(_funnel_pts(g.x, g.y, g.w, g.h), g.paint.fill, g.st, g.sw)]


def _topk(g: Geo):
    hs = [1.0, 0.82, 0.6, 0.42, 0.28]
    bw = (g.w - 2) / len(hs)
    out = []
    for i, h in enumerate(hs):
        bh = (g.h - 2) * h
        out.append(rect(g.x + 1 + i * bw + 0.4, g.y + g.h - 1 - bh, bw - 0.8, bh,
                        _dark(g) if i < 2 else g.paint.fill, g.st, 0.7))
    out.append(line(g.x, g.y + g.h - 1, g.x + g.w, g.y + g.h - 1, g.st, 1.0))
    return out


def _venn(union: bool):
    def draw(g: Geo):
        r = min(g.h / 2, g.w / 3.2)
        cy, d = g.y + g.h / 2, r * 0.55
        c1, c2 = g.x + g.w / 2 - d, g.x + g.w / 2 + d
        hy = math.sqrt(max(0.0, r * r - d * d))
        cx = g.x + g.w / 2
        lens = (f"M {_f(cx)} {_f(cy - hy)} A {_f(r)} {_f(r)} 0 0 1 {_f(cx)} {_f(cy + hy)} "
                f"A {_f(r)} {_f(r)} 0 0 1 {_f(cx)} {_f(cy - hy)} Z")
        if union:
            return [circle(c1, cy, r, g.paint.fill, g.st, g.sw), circle(c2, cy, r, g.paint.fill, "none", 0),
                    circle(c2, cy, r, "none", g.st, g.sw), path(lens, _dark(g, 0.3), "none", 0),
                    circle(c1, cy, r, "none", g.st, 0.6, dash="1.2 1")]
        return [circle(c1, cy, r, "#FFFFFF", g.st, g.sw), circle(c2, cy, r, "none", g.st, g.sw),
                path(lens, _dark(g, 0.45), g.st, 0.7)]
    return draw


def _dice(g: Geo):
    s = min(g.w, g.h)
    x, y = g.x + (g.w - s) / 2, g.y + (g.h - s) / 2
    out = [rect(x, y, s, s, g.paint.fill, g.st, g.sw, rx=s * 0.18)]
    for px, py in ((0.27, 0.27), (0.73, 0.27), (0.5, 0.5), (0.27, 0.73), (0.73, 0.73)):
        out.append(circle(x + s * px, y + s * py, s * 0.07, g.st, g.st, 0.2))
    return out


def _calibration(g: Geo):
    x, y, w, h = g.x, g.y, g.w, g.h
    out = [rect(x, y, w, h, g.paint.fill, g.st, g.sw, rx=1)]
    out.append(path(f"M {_f(x + 2)} {_f(y + h - 2)} L {_f(x + w - 2)} {_f(y + 2)}", "none", g.st, 0.6, dash="1.4 1"))
    steps, px, py = 5, x + 2, y + h - 2
    d = f"M {_f(px)} {_f(py)}"
    for k in range(1, steps + 1):
        t = k / steps
        nx = x + 2 + (w - 4) * t
        ny = y + h - 2 - (h - 4) * (t ** 1.5)
        d += f" L {_f(nx)} {_f(py)} L {_f(nx)} {_f(ny)}"
        py = ny
    out.append(path(d, "none", _dark(g, 0.85), 1.0))
    return out


def _gradient(g: Geo):
    s = min(g.w, g.h)
    x, y = g.x + (g.w - s) / 2, g.y + (g.h - s) / 2
    out = [rect(x, y, s, s, g.paint.fill, g.st, g.sw, rx=2)]
    out.append(poly([(x + s * 0.22, y + s * 0.26), (x + s * 0.78, y + s * 0.26), (x + s * 0.5, y + s * 0.78)],
                    "none", g.st, 1.1))     # nabla
    return out


# ------------------------------------------------------------ security / network --

def _packet(g: Geo):
    hw = g.w * 0.3
    out = [rect(g.x, g.y, g.w, g.h, g.paint.fill, g.st, g.sw, rx=1),
           rect(g.x, g.y, hw, g.h, shade(g.paint.fill, -0.10), g.st, g.sw, rx=1)]
    for k in (0.35, 0.55, 0.75):
        out.append(line(g.x + hw + 2, g.y + g.h * k, g.x + g.w - 2.5, g.y + g.h * k, g.st, 0.6))
    return out


def _netflow(g: Geo):
    out = [rect(g.x, g.y, g.w, g.h, g.paint.fill, g.st, 0.6, rx=g.h * 0.3)]
    for k, (a, b) in enumerate(((0.12, 0.72), (0.28, 0.88), (0.12, 0.62))):
        y = g.y + g.h * (0.28 + 0.22 * k)
        x1, x2 = g.x + g.w * a, g.x + g.w * b
        out.append(line(x1, y, x2 - 1.5, y, g.st, 0.9))
        out.append(_arrow_head(x2, y, 1, 0, g.st, 1.3))
    return out


def _firewall(g: Geo):
    out = [rect(g.x, g.y, g.w, g.h, g.paint.fill, g.st, g.sw)]
    rows = 4
    rh = g.h / rows
    for r in range(rows):
        y = g.y + r * rh
        if r:
            out.append(line(g.x, y, g.x + g.w, y, g.st, 0.6))
        off = 0 if r % 2 == 0 else g.w / 6
        x = g.x + off + g.w / 3
        while x < g.x + g.w - 0.5:
            out.append(line(x, y, x, y + rh, g.st, 0.6))
            x += g.w / 3
    return out


def _shield_d(x, y, w, h):
    return (f"M {_f(x + w / 2)} {_f(y)} L {_f(x + w)} {_f(y + h * 0.18)} L {_f(x + w)} {_f(y + h * 0.45)} "
            f"C {_f(x + w)} {_f(y + h * 0.75)}, {_f(x + w * 0.7)} {_f(y + h * 0.9)}, {_f(x + w / 2)} {_f(y + h)} "
            f"C {_f(x + w * 0.3)} {_f(y + h * 0.9)}, {_f(x)} {_f(y + h * 0.75)}, {_f(x)} {_f(y + h * 0.45)} "
            f"L {_f(x)} {_f(y + h * 0.18)} Z")


def _shield(g: Geo):
    out = [path(_shield_d(g.x, g.y, g.w, g.h), g.paint.fill, g.st, g.sw)]
    cx, cy = g.x + g.w / 2, g.y + g.h * 0.48
    out.append(path(f"M {_f(cx - g.w * 0.2)} {_f(cy)} L {_f(cx - g.w * 0.04)} {_f(cy + g.h * 0.14)} "
                    f"L {_f(cx + g.w * 0.22)} {_f(cy - g.h * 0.14)}", "none", g.st, 1.1))
    return out


def _lock(g: Geo):
    bx, by, bw, bh = g.x, g.y + g.h * 0.42, g.w, g.h * 0.58
    r = g.w * 0.3
    cx = g.x + g.w / 2
    out = [path(f"M {_f(cx - r)} {_f(by)} L {_f(cx - r)} {_f(g.y + r)} A {_f(r)} {_f(r)} 0 0 1 {_f(cx + r)} {_f(g.y + r)} "
                f"L {_f(cx + r)} {_f(by)}", "none", g.st, 1.4),
           rect(bx, by, bw, bh, g.paint.fill, g.st, g.sw, rx=1.5),
           circle(cx, by + bh * 0.4, bw * 0.09, g.st, g.st, 0.2),
           line(cx, by + bh * 0.45, cx, by + bh * 0.72, g.st, 1.0)]
    return out


def _key(g: Geo):
    r = g.h * 0.42
    cx, cy = g.x + r + 0.5, g.y + g.h / 2
    out = [circle(cx, cy, r, g.paint.fill, g.st, g.sw), circle(cx, cy, r * 0.35, "#FFFFFF", g.st, 0.7)]
    sx = cx + r
    out.append(rect(sx, cy - g.h * 0.09, g.x + g.w - sx, g.h * 0.18, g.paint.fill, g.st, 0.8))
    for k in (0.55, 0.8):
        x = sx + (g.x + g.w - sx) * k
        out.append(rect(x - 1, cy + g.h * 0.09, 2, g.h * 0.2, g.paint.fill, g.st, 0.7))
    return out


def _router(g: Geo):
    cx, cy, r = g.x + g.w / 2, g.y + g.h / 2, min(g.w, g.h) / 2
    out = [circle(cx, cy, r, g.paint.fill, g.st, g.sw)]
    k = r * 0.62
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        x1, y1 = cx + dx * r * 0.18, cy + dy * r * 0.18
        x2, y2 = cx + dx * k, cy + dy * k
        out.append(line(x1, y1, x2 - dx * 1.2, y2 - dy * 1.2, g.st, 0.9))
        out.append(_arrow_head(x2, y2, dx, dy, g.st, 1.2))
    return out


def _switch(g: Geo):
    out = [rect(g.x, g.y, g.w, g.h, g.paint.fill, g.st, g.sw, rx=1.5)]
    for k, s in ((0.35, 1), (0.65, -1)):
        y = g.y + g.h * k
        x1, x2 = (g.x + g.w * 0.2, g.x + g.w * 0.8) if s > 0 else (g.x + g.w * 0.8, g.x + g.w * 0.2)
        out.append(line(x1, y, x2 - s * 1.4, y, g.st, 0.9))
        out.append(_arrow_head(x2, y, s, 0, g.st, 1.2))
    return out


def _attacker(g: Geo):
    out = _user(g)
    r = g.w * 0.24
    cx, cy = g.x + g.w / 2, g.y + r + 0.5
    out.append(circle(cx, cy, r, g.st, g.st, g.sw))                                    # hooded head
    out.append(rect(cx - r * 0.7, cy - r * 0.28, r * 1.4, r * 0.42, "#FFFFFF", "none", 0, rx=r * 0.2))   # eye slit
    return out


def _alarm(g: Geo):
    x, y, w, h = g.x, g.y, g.w, g.h
    cx = x + w / 2
    d = (f"M {_f(x + w * 0.18)} {_f(y + h * 0.78)} L {_f(x + w * 0.26)} {_f(y + h * 0.62)} L {_f(x + w * 0.26)} {_f(y + h * 0.42)} "
         f"C {_f(x + w * 0.26)} {_f(y + h * 0.18)}, {_f(x + w * 0.74)} {_f(y + h * 0.18)}, {_f(x + w * 0.74)} {_f(y + h * 0.42)} "
         f"L {_f(x + w * 0.74)} {_f(y + h * 0.62)} L {_f(x + w * 0.82)} {_f(y + h * 0.78)} Z")
    out = [path(d, g.paint.fill, g.st, g.sw), circle(cx, y + h * 0.86, w * 0.09, g.st, g.st, 0.2),
           line(cx, y + h * 0.1, cx, y + h * 0.2, g.st, 0.9)]
    for s in (-1, 1):
        out.append(path(f"M {_f(cx + s * w * 0.42)} {_f(y + h * 0.18)} Q {_f(cx + s * w * 0.52)} {_f(y + h * 0.35)} "
                        f"{_f(cx + s * w * 0.44)} {_f(y + h * 0.52)}", "none", g.st, 0.8))
    return out


def _logfile(g: Geo):
    out = _document(Geo(g.x, g.y, g.w, g.h, g.paint, False, sw=g.sw, stroke=g.stroke))
    for i in range(4):
        y = g.y + g.h * (0.2 + 0.16 * i)
        out.append(circle(g.x + 3.2, y, 0.7, g.st, g.st, 0.2))
        out.append(line(g.x + 5.2, y, g.x + g.w - 2.8 - (i % 2) * 3, y, g.st, 0.6))
    return out


# ------------------------------------------------------------ graph / vision / signal --

GRAPH_NODES = [(0.15, 0.3), (0.45, 0.15), (0.82, 0.32), (0.3, 0.8), (0.72, 0.78)]
GRAPH_EDGES = [(0, 1), (1, 2), (0, 3), (1, 4), (3, 4), (2, 4)]


def _graph_at(g: Geo, x, y, w, h, r):
    out = []
    pts = [(x + w * a, y + h * b) for a, b in GRAPH_NODES]
    for i, j in GRAPH_EDGES:
        out.append(line(*pts[i], *pts[j], g.st, 0.7))
    for k, (px, py) in enumerate(pts):
        out.append(circle(px, py, r, _dark(g, 0.45) if k == 1 else g.paint.fill, g.st, 0.8))
    return out


def _graph(g: Geo):
    return _graph_at(g, g.x, g.y, g.w, g.h, min(g.w, g.h) * 0.12)


GNN_ICON = 13.0


def _gnn(g: Geo):
    out = [rect(g.x, g.y, g.w, g.h, g.paint.fill, g.st, g.sw, rx=2.2)]
    return out + _graph_at(g, g.x + 2.5, g.y + g.h / 2 - 5, GNN_ICON - 4, 10, 1.5)


def _bbox(g: Geo):
    out = [rect(g.x, g.y, g.w, g.h, g.paint.fill, g.st, g.sw, rx=1)]
    out.append(poly([(g.x + g.w * 0.08, g.y + g.h * 0.9), (g.x + g.w * 0.36, g.y + g.h * 0.5), (g.x + g.w * 0.6, g.y + g.h * 0.9)],
                    shade(g.paint.fill, -0.12), "none", 0))
    bx, by, bw, bh = g.x + g.w * 0.42, g.y + g.h * 0.22, g.w * 0.44, g.h * 0.58
    out.append(rect(bx, by, bw, bh, "none", _dark(g, 0.9), 1.0, dash="1.6 1"))
    out.append(rect(bx, by - 3, bw * 0.45, 3, _dark(g, 0.9), _dark(g, 0.9), 0.3))
    return out


def _segmask(g: Geo):
    blob = {(1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (2, 4), (3, 1), (3, 2), (3, 3), (3, 4), (4, 2), (4, 3)}
    return _cells_grid(g, 6, 6, lambda r, c: 0.9 if (r, c) in blob else 0.0, sw=0.3)


def _pointcloud(g: Geo):
    out = []
    for k in range(26):
        a, rr = 2 * math.pi * _rand(k), math.sqrt(_rand(k + 50))
        x = g.x + g.w / 2 + math.cos(a) * rr * g.w * 0.45
        y = g.y + g.h / 2 + math.sin(a) * rr * g.h * 0.42
        out.append(circle(x, y, 0.95, _dark(g, 0.6 + 0.4 * _rand(k + 9)), "none", 0))
    out.append(ellipse(g.x + g.w / 2, g.y + g.h / 2, g.w / 2, g.h / 2, "none", g.st, 0.5, dash="1.2 1"))
    return out


def _waveform(g: Geo):
    cy = g.y + g.h / 2
    pts = []
    for i in range(61):
        t = i / 60
        amp = math.sin(math.pi * t) * (0.55 + 0.45 * math.sin(t * 7.3))
        pts.append((g.x + g.w * t, cy - (g.h / 2 - 1) * amp * math.sin(t * 2 * math.pi * 6)))
    return [line(g.x, cy, g.x + g.w, cy, g.st, 0.4),
            path("M " + " L ".join(f"{_f(a)} {_f(b)}" for a, b in pts), "none", g.st, 0.9)]


def _spectrogram(g: Geo):
    def lv(r, c):
        return max(0.0, min(1.0, (0.9 - r * 0.16) * (0.5 + 0.5 * math.sin(c * 0.9 + r)) + 0.25 * _rand(r * 9 + c)))
    return _cells_grid(g, 5, 8, lv, sw=0.25)


def _noise(g: Geo):
    out = [rect(g.x, g.y, g.w, g.h, g.paint.fill, g.st, g.sw, rx=1)]
    for k in range(60):
        out.append(rect(g.x + 0.8 + (g.w - 2.6) * _rand(k), g.y + 0.8 + (g.h - 2.6) * _rand(k + 100), 1.0, 1.0,
                        _dark(g, 0.3 + 0.7 * _rand(k + 200)), "none", 0))
    return out


# ------------------------------------------------------------ training / RL / LLM --

def _loss(g: Geo):
    x, y, w, h = g.x, g.y, g.w, g.h
    out = [rect(x, y, w, h, g.paint.fill, g.st, g.sw, rx=1)]
    k = 1 - math.exp(-4)
    pts = [(x + 3 + (w - 5.5) * t / 20, y + 2.5 + (h - 5.5) * (1 - math.exp(-4 * t / 20)) / k) for t in range(21)]
    out.append(path("M " + " L ".join(f"{_f(a)} {_f(b)}" for a, b in pts), "none", _dark(g, 0.9), 1.0))
    out.append(path(f"M {_f(x + 2)} {_f(y + 2)} L {_f(x + 2)} {_f(y + h - 2)} L {_f(x + w - 2)} {_f(y + h - 2)}",
                    "none", g.st, 0.6))
    return out


def _optimizer(g: Geo):
    cx, cy = g.x + g.w * 0.62, g.y + g.h * 0.58
    out = []
    for k, s in enumerate((1.0, 0.68, 0.36)):
        out.append(ellipse(cx, cy, g.w * 0.36 * s, g.h * 0.4 * s, mix(g.paint.fill, g.st, 0.12 * k), g.st, 0.6))
    pts = [(g.x + 1.5, g.y + 2), (g.x + g.w * 0.3, g.y + g.h * 0.42), (g.x + g.w * 0.45, g.y + g.h * 0.36),
           (g.x + g.w * 0.55, g.y + g.h * 0.55), (cx, cy)]
    out.append(path("M " + " L ".join(f"{_f(a)} {_f(b)}" for a, b in pts), "none", _dark(g, 0.95), 0.9))
    for px, py in pts[:-1]:
        out.append(circle(px, py, 0.9, _dark(g, 0.95), "none", 0))
    out.append(circle(cx, cy, 1.2, _dark(g, 0.95), "none", 0))
    return out


def _checkpoint(g: Geo):
    s = min(g.w, g.h)
    x, y = g.x + (g.w - s) / 2, g.y + (g.h - s) / 2
    k = s * 0.2
    out = [poly([(x, y), (x + s - k, y), (x + s, y + k), (x + s, y + s), (x, y + s)], g.paint.fill, g.st, g.sw),
           rect(x + s * 0.22, y, s * 0.5, s * 0.32, "#FFFFFF", g.st, 0.7),
           rect(x + s * 0.55, y + s * 0.05, s * 0.1, s * 0.2, g.st, g.st, 0.2),
           rect(x + s * 0.16, y + s * 0.52, s * 0.68, s * 0.42, "#FFFFFF", g.st, 0.7)]
    return out


def _agent(g: Geo):
    x, y, w, h = g.x, g.y, g.w, g.h
    out = [line(x + w / 2, y + h * 0.05, x + w / 2, y + h * 0.22, g.st, 0.9), circle(x + w / 2, y + h * 0.05, 1.2, g.st, g.st, 0.2),
           rect(x + w * 0.1, y + h * 0.22, w * 0.8, h * 0.66, g.paint.fill, g.st, g.sw, rx=2.5),
           circle(x + w * 0.34, y + h * 0.48, w * 0.08, g.st, g.st, 0.2), circle(x + w * 0.66, y + h * 0.48, w * 0.08, g.st, g.st, 0.2),
           line(x + w * 0.36, y + h * 0.72, x + w * 0.64, y + h * 0.72, g.st, 0.9),
           rect(x, y + h * 0.4, w * 0.1, h * 0.24, g.paint.fill, g.st, 0.6), rect(x + w * 0.9, y + h * 0.4, w * 0.1, h * 0.24, g.paint.fill, g.st, 0.6)]
    return out


def _environment(g: Geo):
    out = _cells_grid(g, 3, 3, lambda r, c: 0.75 if (r, c) == (0, 2) else (0.35 if (r, c) == (1, 1) else 0.0))
    cw, ch = g.w / 3, g.h / 3
    out.append(circle(g.x + cw * 0.5, g.y + ch * 2.5, min(cw, ch) * 0.28, _dark(g, 0.95), "none", 0))     # agent
    fx, fy = g.x + cw * 2.35, g.y + ch * 0.2
    out += [line(fx, fy, fx, fy + ch * 0.62, g.st, 0.8), poly([(fx, fy), (fx + cw * 0.38, fy + ch * 0.14), (fx, fy + ch * 0.28)],
                                                               g.st, g.st, 0.3)]           # goal flag
    return out


def _reward(g: Geo):
    cx, cy = g.x + g.w / 2, g.y + g.h * 0.54
    R, r = min(g.w, g.h) * 0.5, min(g.w, g.h) * 0.21
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        rad = R if k % 2 == 0 else r
        pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    return [poly(pts, g.paint.fill, g.st, g.sw)]


def _replay(g: Geo):
    out = []
    n = 4
    sh = (g.h - 2) / n
    for i in range(n):
        out.append(rect(g.x, g.y + 1 + i * sh, g.w * 0.72, sh - 0.8, g.paint.fill if i % 2 else shade(g.paint.fill, -0.06), g.st, 0.7, rx=0.8))
    x = g.x + g.w * 0.72
    out.append(path(f"M {_f(x + 0.8)} {_f(g.y + g.h - 3)} C {_f(g.x + g.w + 1)} {_f(g.y + g.h - 3)}, {_f(g.x + g.w + 1)} {_f(g.y + 3)}, "
                    f"{_f(x + 2.4)} {_f(g.y + 3)}", "none", g.st, 0.9))
    out.append(_arrow_head(x + 1.2, g.y + 3, -1, 0, g.st, 1.2))
    return out


def _bubble_d(x, y, w, h, tail=5.0):
    r = min(4.0, h * 0.3)
    b = y + h - tail
    return (f"M {_f(x + r)} {_f(y)} L {_f(x + w - r)} {_f(y)} Q {_f(x + w)} {_f(y)} {_f(x + w)} {_f(y + r)} "
            f"L {_f(x + w)} {_f(b - r)} Q {_f(x + w)} {_f(b)} {_f(x + w - r)} {_f(b)} "
            f"L {_f(x + w * 0.32)} {_f(b)} L {_f(x + w * 0.18)} {_f(y + h)} L {_f(x + w * 0.2)} {_f(b)} "
            f"L {_f(x + r)} {_f(b)} Q {_f(x)} {_f(b)} {_f(x)} {_f(b - r)} L {_f(x)} {_f(y + r)} Q {_f(x)} {_f(y)} {_f(x + r)} {_f(y)} Z")


def _llm(g: Geo):
    x, y, w, h = g.face()
    return [path(_bubble_d(x, y, w, h), g.paint.fill, g.st, g.sw)]


def _tokenizer(g: Geo):
    from .shapes import text_c
    x, y, w, h = g.x, g.y, g.w, g.h
    out = [rect(x, y, w * 0.36, h, g.paint.fill, g.st, 0.8, rx=1), text_c(x + w * 0.18, y + h * 0.5, "Aa", h * 0.48, g.st, bold=False)]
    ax = x + w * 0.44
    out.append(line(ax, y + h / 2, ax + w * 0.08, y + h / 2, g.st, 0.8))
    out.append(_arrow_head(ax + w * 0.12, y + h / 2, 1, 0, g.st, 1.1))
    cw = (w * 0.4) / 3
    for k in range(3):
        out.append(rect(x + w * 0.6 + k * cw, y + h * 0.25, cw, h * 0.5, g.paint.fill if k % 2 else shade(g.paint.fill, -0.08), g.st, 0.7))
    return out


# --------------------------------------------------------------------- registry --

ICONS: set[str] = set()      # fixed-size icons (shapes.infer_shape: a role noun at the end wins over them)


def _icon(sid, group, cat, draw, size, kw):
    ICONS.add(sid)
    _add(ShapeDef(sid, group, cat, "below", draw, fixed(*size), kw, can3d=False))


def _inside(sid, group, cat, draw, size, kw, face=None, pptx="rect"):
    _add(ShapeDef(sid, group, cat, "inside", draw, size, kw, can3d=False, face=face, pptx=pptx))


# tabular / statistics (14)
_icon("table", "data", "io", _table, (28, 22), ("table", "dataframe", "tabular data", "spreadsheet", "records"))
_icon("matrix", "data", "embed", _matrix, (24, 22), ("matrix",))
_icon("heatmap", "data", "embed", _heatmap, (24, 24), ("heatmap", "heat map"))
_icon("correlation-matrix", "data", "embed", _corr, (24, 24), ("correlation", "covariance", "corr matrix"))
_icon("histogram", "data", "embed", _histogram, (26, 20), ("histogram", "binning"))
_icon("distribution", "data", "embed", _distribution, (26, 18), ("ecdf", "cdf", "pdf", "density", "kde", "quantile"))
_inside("funnel", "data", "block", _funnel, box_size(pad_w=1.6, extra_w=6, extra_h=12, min_w=34, min_h=26),
        ("filter", "filtering", "feature selection"),
        face=lambda g: (g.x + g.w * 0.12, g.y + 1, g.w * 0.76, g.h * 0.62))
_icon("top-k", "data", "block", _topk, (24, 20), ("top-k", "topk", "top k", "top-n", "top-", "ranking"))
_icon("set-union", "data", "block", _venn(True), (28, 18), ("union", "∪"))
_icon("set-intersection", "data", "block", _venn(False), (28, 18), ("intersection", "∩"))
_icon("dice", "data", "block", _dice, (18, 18), ("random draw", "random sampling", "dice", "uniform sampling"))
_inside("ensemble", "data", "block", stacked_draw("rect", n=3, step=2.4), stacked_size(n=3, step=2.4),
        ("ensemble", "bagging", "boosting", "random forest"),
        face=lambda g: Geo(g.x, g.y + 4.8, g.w - 4.8, g.h - 4.8, g.paint, g.d3, g.dx, g.dy).face(), pptx="stack")
_icon("calibration", "data", "norm", _calibration, (22, 22), ("calibration", "temperature scaling", "platt scaling"))
_icon("gradient", "data", "norm", _gradient, (20, 20), ("gradient", "gradients", "jacobian", "∇"))

# security / network (11)
_icon("packet", "security", "io", _packet, (26, 16), ("packet", "packets", "pcap"))
_icon("network-flow", "security", "io", _netflow, (28, 16), ("netflow", "network flow", "flow record", "traffic"))
_icon("firewall", "security", "block", _firewall, (24, 20), ("firewall",))
_icon("shield", "security", "block", _shield, (18, 22), ("shield", "defense", "defence", "protection"))
_icon("lock", "security", "block", _lock, (16, 20), ("lock", "encryption", "encrypt", "cipher"))
_icon("key", "security", "block", _key, (26, 12), ("secret key", "private key", "public key", "api key", "keypair"))
_icon("router", "security", "io", _router, (22, 22), ("network router", "gateway"))
_icon("switch", "security", "io", _switch, (26, 14), ("network switch",))
_icon("attacker", "security", "io", _attacker, (16, 19), ("attacker", "adversary", "intruder"))
_icon("alarm", "security", "act", _alarm, (18, 20), ("alarm", "alert", "intrusion detection"))
_icon("log-file", "security", "io", _logfile, (18, 23), ("log file", "logs", "audit log", "syslog"))

# graph / vision / signal (8)
_icon("graph", "vision", "attn", _graph, (26, 20), ("graph", "knowledge graph", "adjacency"))


def _gnn_size(lw, lh, d3, p):
    w, h = box_size()(lw, lh, False, p)
    return w + GNN_ICON, max(h, 16.0)


_inside("gnn-layer", "vision", "attn", _gnn, _gnn_size,
        ("gnn", "gcn", "gat", "graph conv", "graph convolution", "message passing", "graphsage"),
        face=lambda g: (g.x + GNN_ICON, g.y, g.w - GNN_ICON, g.h))
_icon("bounding-box", "vision", "io", _bbox, (26, 21), ("bounding box", "bbox", "bboxes"))
_icon("segmentation-mask", "vision", "io", _segmask, (24, 24), ("segmentation mask", "seg mask", "mask map"))
_icon("point-cloud", "vision", "io", _pointcloud, (26, 20), ("point cloud", "pointcloud", "point set"))
_icon("waveform", "vision", "io", _waveform, (28, 16), ("waveform", "audio", "speech"))
_icon("spectrogram", "vision", "io", _spectrogram, (26, 20), ("spectrogram", "mel", "stft", "fft"))
_icon("noise", "vision", "embed", _noise, (22, 22), ("diffusion step", "denoise", "denoising", "noisy", "noised"))

# training / RL / LLM (9)
_icon("loss", "training", "norm", _loss, (24, 20), ("loss curve", "training loss"))
_icon("optimizer", "training", "norm", _optimizer, (26, 20), ("optimizer", "optimiser", "adam", "adamw", "sgd"))
_icon("checkpoint", "training", "io", _checkpoint, (18, 18), ("checkpoint", "pretrained weights", "weights file"))
_icon("agent", "training", "block", _agent, (20, 20), ("agent", "policy", "actor"))
_icon("environment", "training", "io", _environment, (22, 22), ("environment", "simulator", "grid world"))
_icon("reward", "training", "act", _reward, (20, 20), ("reward", "rewards"))
_icon("replay-buffer", "training", "io", _replay, (26, 22), ("replay buffer", "replay memory", "experience replay"))
_inside("llm", "training", "attn", _llm, box_size(extra_h=6, extra_w=4),
        ("llm", "language model", "gpt", "chatbot"),
        face=lambda g: (g.x, g.y, g.w, g.h - 5.0))
_icon("tokenizer", "training", "embed", _tokenizer, (28, 16), ("tokenizer", "tokeniser", "tokenization", "bpe", "wordpiece", "sentencepiece"))

NEW_INFER_FIRST = ["gnn-layer", "tokenizer"]          # before conv / token-row, which would catch them
NEW_INFER = ["correlation-matrix", "matrix", "heatmap", "histogram", "distribution", "funnel", "top-k", "set-union",
             "set-intersection", "dice", "ensemble", "calibration", "gradient", "packet", "network-flow", "firewall",
             "shield", "lock", "key", "router", "switch", "attacker", "alarm", "log-file", "graph", "bounding-box",
             "segmentation-mask", "point-cloud", "waveform", "spectrogram", "noise", "loss", "optimizer", "checkpoint",
             "agent", "environment", "reward", "replay-buffer", "llm", "table"]
