"""Measure and draw IR elements as SVG (units: pt)."""
from __future__ import annotations

import json
import math
from xml.sax.saxutils import escape

from .ir import EdgeIR, Figure, Group, Node
from .shapes import DEPTH, SHAPES, Geo, _conv_geom, rect, poly, path, text_c
from .styles import TEXT_COLOR, Settings, accent, frame_paint, paint_for, shade
from .text import FONT_FAMILY, LINE_HEIGHT, svg_text, text_width, wrap_label

CAP_GAP = 2.2
WRAP_W = 62.0
PORT_WRAP_W = 24.0     # link boxes ("M3") sit beside the module frame: keep them narrow
EDGE_COLOR = "#2B2B2B"
# line weight per arrow style (user decision 2026-11-20): main flow bold, skip dashed, loss dotted
EDGE_SW = 1.6
EDGE_WIDTHS = {"solid": 1.6, "both": 1.6, "thick": 2.4, "skip": 1.1, "dashed": 1.1, "dotted": 1.1}
ARROW_L, ARROW_W = 4.6, 3.6


def edge_width(style: str) -> float:
    return EDGE_WIDTHS.get(style, EDGE_SW)


def arrow_size(style: str) -> tuple[float, float]:
    k = 0.8 + 0.25 * edge_width(style)          # 1.1 pt -> 4.6 x 3.6; 1.6 pt -> 5.5 x 4.3
    return ARROW_L * k / 1.075, ARROW_W * k / 1.075
GROUP_PAD = 7.0


# ------------------------------------------------------------- measure --

def effective_d3(n: Node) -> bool:
    sd = SHAPES[n.shape]
    return sd.force3d or (n.d3 and sd.can3d)


CONV_LIKE = ("conv", "pool", "upsample", "deconv", "tensor")


def label_mode(n: Node) -> str:
    """Conv-like blocks are 3D volumes with a caption, or flat boxes with the label inside."""
    sd = SHAPES[n.shape]
    if n.shape in CONV_LIKE and not effective_d3(n):
        return "inside"
    return sd.label


def measure_node(n: Node, s: Settings) -> None:
    sd = SHAPES[n.shape]
    d3 = effective_d3(n)
    mode = label_mode(n)
    lp, sp = s.label_pt, s.small_pt
    if n.kind == "port":                               # "M3" / "M2, M4": narrow box beside the frame
        title_lines = wrap_label(n.title, lp, PORT_WRAP_W)
    else:
        title_lines = wrap_label(n.title, lp, WRAP_W) if n.title else []
    sub_lines = wrap_label(n.sub, sp, WRAP_W * 1.35) if n.sub else []
    cap: list[tuple[str, float]] = []
    if mode == "inside":
        lw = max([text_width(t, lp) for t in title_lines] + [text_width(t, sp) for t in sub_lines] + [0])
        lh = len(title_lines) * lp * LINE_HEIGHT + len(sub_lines) * sp * LINE_HEIGHT
        gw, gh = sd.size(lw, lh, d3, n.params)
        cap = [(c, sp) for c in n.caption]
    elif mode == "below":
        gw, gh = sd.size(0, 0, d3, n.params)
        cap = [(t, lp) for t in title_lines] + [(t, sp) for t in sub_lines] + [(c, sp) for c in n.caption]
    else:
        gw, gh = sd.size(0, 0, d3, n.params)
        cap = [(c, sp) for c in n.caption]
    n.title_lines = title_lines + ["\x00" + t for t in sub_lines]  # \x00 marks small lines
    if d3:
        if n.shape in CONV_LIKE:
            _, _, dep = _conv_geom(n.params)
            n.dx, n.dy = dep * 0.7, dep * 0.5
        elif mode == "inside":
            n.dx, n.dy = DEPTH[0] * sd.depth, DEPTH[1] * sd.depth
        else:
            n.dx = n.dy = 0
    else:
        n.dx = n.dy = 0
    cap_w = max([text_width(t, z) for t, z in cap] + [0])
    cap_h = sum(z * LINE_HEIGHT for _, z in cap)
    n.params["_cap"] = cap
    n.gw, n.gh = gw, gh
    n.w = max(gw, cap_w)
    n.h = gh + (CAP_GAP + cap_h if cap else 0)
    if n.repeat > 1:
        n.w = max(n.w, gw + 6)


def place_node(n: Node, x: float, y: float) -> None:
    n.x, n.y = x, y
    n.gx = x + (n.w - n.gw) / 2
    n.gy = y


def node_obstacles(n: Node) -> list[tuple[float, float, float, float]]:
    obs = [(n.gx, n.gy, n.gw, n.gh)]
    if n.h > n.gh + 0.5:
        cw = max([text_width(t, z) for t, z in n.params.get("_cap", [])] + [0])
        obs.append((n.cx - cw / 2, n.gy + n.gh, cw, n.h - n.gh))
    if n.repeat > 1:
        obs.append((n.gx + n.gw - 8, n.gy - 6, 16, 9))
    if n.tag:
        obs.append((n.gx, n.gy + n.dy - 9, text_width(n.tag, 8) + 8, 12))
    return obs


def group_badges(gp: Group, s: Settings) -> list[tuple[str, float, float]]:
    """Badges in a group's title row, right to left: module number (M3), then ×repeat. (text, centre x, width)"""
    out, x = [], gp.x + gp.w - 4
    for t in ([gp.tag] if gp.tag else []) + ([f"×{gp.repeat}"] if gp.repeat > 1 else []):
        w = text_width(t, s.small_pt) + 5
        out.append((t, x - w / 2, w))
        x -= w + 3
    return out


def group_badges_w(gp: Group, s: Settings) -> float:
    ws = [w for _, _, w in group_badges(gp, s)]
    return sum(w + 3 for w in ws) + (4 if ws else 0)


# ---------------------------------------------------------------- draw --

def _badge(x, y, text, size, stroke):
    w = text_width(text, size) + 5
    h = size * 1.25
    return [rect(x - w / 2, y - h / 2, w, h, "#FFFFFF", stroke, 0.8, rx=h / 2),
            svg_text(x, y + size * 0.34, text, size, TEXT_COLOR)]


def draw_node(n: Node, s: Settings) -> str:
    sd = SHAPES[n.shape]
    d3 = effective_d3(n)
    paint = custom_paint(n.params["fill"]) if n.params.get("fill") else paint_for(s.palette, n.color)
    if n.kind == "op":
        paint.stroke = "#333333"
    if n.kind == "port":
        paint.stroke = "#666666"
    hl = accent(s.palette) if n.highlight else None
    g = Geo(n.gx, n.gy, n.gw, n.gh, paint, d3, n.dx, n.dy, 1.6 if n.highlight else 1.0, hl, n.params)
    out = sd.draw(g)
    lp, sp = s.label_pt, s.small_pt
    if label_mode(n) == "inside" and n.title_lines:
        fx, fy, fw, fh = sd.face(g) if sd.face else g.face()
        sizes = [sp if t.startswith("\x00") else lp for t in n.title_lines]
        total = sum(z * LINE_HEIGHT for z in sizes)
        y = fy + (fh - total) / 2
        for t, z in zip(n.title_lines, sizes):
            out.append(svg_text(fx + fw / 2, y + z * 0.86, t.lstrip("\x00"), z, TEXT_COLOR))
            y += z * LINE_HEIGHT
    cap = n.params.get("_cap", [])
    if cap:
        y = n.gy + n.gh + CAP_GAP
        for t, z in cap:
            out.append(svg_text(n.cx, y + z * 0.86, t, z, TEXT_COLOR))
            y += z * LINE_HEIGHT
    if n.repeat > 1:
        out += _badge(n.gx + n.gw - 1, n.gy + 0.5, f"×{n.repeat}", sp, hl or paint.stroke)
    if n.tag:
        tw = text_width(n.tag, sp) + 5
        # sits on the top-left corner, mostly above the border, so it never covers the title
        out += _badge(n.gx + tw / 2 + 2, n.gy + n.dy - sp * 0.3, n.tag, sp, hl or paint.stroke)
    src =escape(",".join(n.source_ids), {'"': "&quot;"})
    box = f"{n.gx:.2f} {n.gy:.2f} {n.gw:.2f} {n.gh:.2f}"
    return f'<g id="node-{escape(n.id)}" class="ad-node" data-src="{src}" data-kind="{n.kind}" data-box="{box}">' + \
        "".join(out) + "</g>"


def custom_paint(fill: str):
    """A colour picked on the canvas (or [color=#hex] in the prompt)."""
    from .styles import Paint, mix
    return Paint(fill=fill, stroke=mix(fill, "#262626", 0.66), top=shade(fill, 0.07), side=shade(fill, -0.10))


def draw_group(gp: Group, s: Settings) -> str:
    fp = custom_paint(gp.fill) if gp.fill else frame_paint(s.palette)
    hl = accent(s.palette) if gp.highlight else None
    out = [rect(gp.x, gp.y, gp.w, gp.h, fp.fill, hl or shade(fp.stroke, 0.15), 1.4 if hl else 0.8, rx=4,
                dash=None if hl else "3 1.6")]
    for k, line in enumerate(gp.title_lines or [gp.title]):
        out.append(svg_text(gp.x + GROUP_PAD, gp.y + s.module_pt * (1.15 + 1.2 * k), line, s.module_pt, TEXT_COLOR,
                            anchor="start"))
    for t, cx, _ in group_badges(gp, s):
        out += _badge(cx, gp.y + s.module_pt * 0.8, t, s.small_pt, hl or fp.stroke)
    if gp.note_lines:                     # module notes: bottom of the frame, left aligned
        y0 = gp.y + gp.h - GROUP_PAD - gp.note_h + 3 + s.small_pt * 0.9
        for k, line in enumerate(gp.note_lines):
            out.append(svg_text(gp.x + GROUP_PAD, y0 + k * s.small_pt * 1.2, line, s.small_pt, TEXT_COLOR,
                                anchor="start"))
    box = f"{gp.x:.2f} {gp.y:.2f} {gp.w:.2f} {gp.h:.2f}"
    return f'<g id="group-{escape(gp.id)}" class="ad-group" data-box="{box}">' + "".join(out) + "</g>"


def _arrowhead(p_from, p_to, color, size=(ARROW_L, ARROW_W)):
    (x1, y1), (x2, y2) = p_from, p_to
    al, aw = size
    L = math.hypot(x2 - x1, y2 - y1) or 1
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    bx, by = x2 - ux * al, y2 - uy * al
    px, py = -uy * aw / 2, ux * aw / 2
    return poly([(x2, y2), (bx + px, by + py), (bx - px, by - py)], color, color, 0.3)


def draw_edge(e: EdgeIR, s: Settings) -> str:
    pts = list(e.points)
    if len(pts) < 2:
        return ""
    sw = edge_width(e.style)
    head = arrow_size(e.style)
    dash = {"skip": "3.2 2", "dashed": "3.2 2", "dotted": "0.2 2.1"}.get(e.style)
    # shorten line under arrowheads
    def trim(a, b, k):
        L = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
        return (b[0] - (b[0] - a[0]) / L * k, b[1] - (b[1] - a[1]) / L * k)
    body = pts[:]
    body[-1] = trim(pts[-2], pts[-1], head[0] * 0.8)
    if e.style == "both":
        body[0] = trim(pts[1], pts[0], head[0] * 0.8)
    d = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in body)
    extra = ' stroke-linecap="round"' if e.style == "dotted" else ""
    out = [f'<path d="{d}" fill="none" stroke="{EDGE_COLOR}" stroke-width="{sw}" stroke-linejoin="round"'
           + (f' stroke-dasharray="{dash}"' if dash else "") + extra + "/>"]
    out.append(_arrowhead(pts[-2], pts[-1], EDGE_COLOR, head))
    if e.style == "both":
        out.append(_arrowhead(pts[1], pts[0], EDGE_COLOR, head))
    pts_attr = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)      # canvas editing reads the full path
    q = {'"': "&quot;"}
    return (f'<g id="edge-{escape(e.id)}" class="ad-edge" data-from="{escape(e.src, q)}" data-to="{escape(e.dst, q)}" '
            f'data-pts="{pts_attr}">' + "".join(out) + "</g>")


def draw_edge_label(e: EdgeIR, s: Settings) -> str:
    if not e.label or not e.label_at:
        return ""
    x, y = e.label_at
    halo = ' stroke="#FFFFFF" stroke-width="2.6" stroke-linejoin="round" paint-order="stroke"'
    return (f'<g id="label-{escape(e.id)}" class="ad-label">'
            + svg_text(x, y, e.label, s.small_pt, TEXT_COLOR, anchor=e.label_anchor, extra=halo) + "</g>")


def draw_legend(f: Figure, s: Settings) -> str:
    if not f.legend or not f.legend_box:
        return ""
    x0, y0, w, h = f.legend_box
    out = [rect(x0, y0, w, h, "#FFFFFF", "#9A9A9A", 0.6, rx=2)]
    for item, (ix, iy) in zip(f.legend, legend_positions(f, s)):
        cy = iy
        if item.kind == "op":
            sd = SHAPES[item.key]
            g = Geo(ix, cy - 5, 10, 10, paint_for(s.palette, 0), False)
            g.paint.stroke = "#333333"
            out += sd.draw(g)
            out.append(svg_text(ix + 13, cy + s.small_pt * 0.34, item.text, s.small_pt, TEXT_COLOR, anchor="start"))
        elif item.kind == "abbr":
            out.append(svg_text(ix, cy + s.small_pt * 0.34, f"{item.key}: {item.text}", s.small_pt, TEXT_COLOR,
                                anchor="start"))
        else:
            e = EdgeIR(id="lg", src="", dst="", style=item.key, points=[(ix, cy), (ix + 16, cy)])
            out.append(draw_edge(e, s))
            out.append(svg_text(ix + 19, cy + s.small_pt * 0.34, item.text, s.small_pt, TEXT_COLOR, anchor="start"))
    return '<g id="legend" class="ad-legend">' + "".join(out) + "</g>"


def legend_item_w(item, s: Settings) -> float:
    if item.kind == "abbr":
        return text_width(f"{item.key}: {item.text}", s.small_pt) + 10
    icon = 13 if item.kind == "op" else 19
    return icon + text_width(item.text, s.small_pt) + 8


def legend_positions(f: Figure, s: Settings) -> list[tuple[float, float]]:
    if not f.legend_box:
        return []
    x0, y0, w, h = f.legend_box
    pos, x, y = [], x0 + 5, y0 + 7.5
    for item in f.legend:
        iw = legend_item_w(item, s)
        if x + iw > x0 + w - 3 and x > x0 + 5:
            x, y = x0 + 5, y + 12
        pos.append((x, y))
        x += iw
    return pos


def figure_elements(f: Figure, s: Settings) -> list[tuple[str, str, str]]:
    """(kind, id, svg) in drawing order — used for live streaming."""
    els = []
    for gp in f.groups:
        els.append(("group", gp.id, draw_group(gp, s)))
    for n in f.nodes:
        els.append(("node", n.id, draw_node(n, s)))
    for e in f.edges:
        els.append(("edge", e.id, draw_edge(e, s)))
    for e in f.edges:
        lab = draw_edge_label(e, s)
        if lab:
            els.append(("label", e.id, lab))
    lg = draw_legend(f, s)
    if lg:
        els.append(("legend", "legend", lg))
    return els


def svg_open(f: Figure) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{f.width / 72:.4f}in" height="{f.height / 72:.4f}in" '
            f'viewBox="0 0 {f.width:.2f} {f.height:.2f}" font-family="{FONT_FAMILY}">'
            f'<rect x="0" y="0" width="{f.width:.2f}" height="{f.height:.2f}" fill="#FFFFFF"/>')


def figure_svg(f: Figure, s: Settings, metadata: dict | None = None) -> str:
    body = "".join(el for _, _, el in figure_elements(f, s))
    meta = ""
    if metadata:
        meta = "<metadata><![CDATA[" + json.dumps(metadata).replace("]]>", "]] >") + "]]></metadata>"
    return svg_open(f) + meta + body + "</svg>"
