"""Parsed prompt (AST) -> Diagram IR figures, for each output mode.

Modes
  module    : one Overview figure + one detailed figure per module (separate files)
  allinone  : one figure; each module is a frame showing only its key parts

In M1 the shape for each component is chosen by keyword rules; from M2 the
Creator agent (local LLM) refines these choices.
"""
from __future__ import annotations

import re
from collections import deque

from .ir import DiagramIR, EdgeIR, Figure, Group, LegendItem, Node
from .layout import layout_figure
from .parser import Doc, Item, Module, op_name
from .render import legend_item_w, measure_node
from .router import route_figure
from .shapes import CATEGORY_INDEX, SHAPES, infer_shape, op_shape, parse_dims
from .styles import PRESETS, Settings, ASPECTS
from .text import prettify

OP_TEXT = {
    "add": "Element-wise addition", "mul": "Element-wise product", "hadamard": "Hadamard product",
    "xor": "XOR", "dot": "Dot product", "matmul": "Matrix multiplication", "concat": "Concatenation",
    "sum": "Summation", "transpose": "Transpose", "split": "Split", "scale": "Scaling", "mean": "Mean",
    "max": "Max", "sigmoid": "Sigmoid", "tanh": "Tanh", "softmax": "Softmax", "mask": "Mask",
    "stopgrad": "Stop-gradient", "argmax": "Argmax", "relu": "ReLU",
}
EDGE_TEXT = {"solid": "Main flow", "skip": "Skip / residual", "dashed": "Skip / residual", "dotted": "Loss / optional",
             "thick": "Main path", "both": "Bidirectional"}
MINOR_CATS = {"norm", "act", "drop"}
MARGIN = 6.0


# -------------------------------------------------------------- helpers --

def _style_d3(doc: Doc, s: Settings) -> str:
    """UI 3D/2D setting > prompt style_hint 3d/flat > 'auto' (user decision 2026-11-20: 3D only for volumes)."""
    if s.style in ("3d", "flat"):
        return s.style
    hint = (doc.meta.get("style_hint") or "").strip().lower()
    return {"3d": "3d", "flat": "flat", "2d": "flat"}.get(hint, "auto")


def _d3_for(shape: str, mode: str, dims: list[int] | None = None) -> bool:
    if mode == "3d":
        return True
    if mode == "auto":
        # first number = channels: C×D×H×W (4+ numbers) is a volume -> 3D; C×H×W, H×W, vectors and
        # everything without dims (layers, ops, blocks) stay flat
        return len(dims or []) >= 4
    return False


def _color(cat: str, module_index: int, s: Settings) -> int:
    if s.color_by == "module":
        return module_index
    if s.color_by == "single":
        return 0
    return CATEGORY_INDEX.get(cat, 1)


def module_colors(doc: Doc, s: Settings, hl: set[str]) -> dict[str, int]:
    """Colour slot of every module (overview boxes, module frames, colour-by-module).

    Proposed modules (the `highlight:` line) all share one colour; the other modules take the
    remaining colours in prompt order and never reuse the proposed one, even when the palette wraps."""
    from .styles import palette_size
    n = palette_size(s.palette)
    proposed = [m for m in doc.modules if m in hl]
    out, k, pslot = {}, 0, None
    for mid in doc.modules:
        if mid in hl and len(proposed) >= 1:
            if pslot is None:
                pslot = k
                k += 1
            out[mid] = pslot
            continue
        while pslot is not None and n > 1 and k % n == pslot % n:
            k += 1
        out[mid] = k
        k += 1
    # slots taken before the proposed one was known must not collide with it either
    if pslot is not None and n > 1:
        for mid, v in out.items():
            if mid not in hl and v % n == pslot % n:
                out[mid] = v + 1
    return out


def module_tags(doc: Doc) -> dict[str, str]:
    """M1, M2, ... in prompt order; a module's `number:` (the author's own numbering) wins, and
    modules without one take the next free numbers after the highest used."""
    used = {m.number for m in doc.modules.values() if m.number}
    out, k = {}, (max(used) if used else 0)
    for i, (mid, m) in enumerate(doc.modules.items()):
        if m.number:
            out[mid] = f"M{m.number}"
        elif not used:
            out[mid] = f"M{i + 1}"
        else:
            k += 1
            out[mid] = f"M{k}"
    return out


def _highlights(doc: Doc) -> set[str]:
    return {h.strip() for h in doc.emphasis.get("highlight", "").split(",") if h.strip()}


def _item_node(it: Item, nid: str, kind: str, d3mode: str, s: Settings, mi: int, src: str) -> Node:
    shape = it.attrs.get("shape")
    if shape not in SHAPES:
        shape = infer_shape(it.text if kind in ("input", "output") else f"{it.type} {it.text}")
        if kind in ("input", "output") and shape == "block":
            shape = "vector" if kind == "output" else "rounded-rect"
    dims = parse_dims(it.attrs.get("dims"))
    sd = SHAPES[shape]
    if kind in ("input", "output"):
        title, sub = prettify(it.text), ""
    else:
        title, sub = it.type, prettify(it.params)
    caption = []
    raw = (it.attrs.get("dims") or "").strip()
    if raw and re.search(r"[^\d\sxX×,]", raw):                # symbolic shape (N×45): shown as written
        caption.append(prettify(re.sub(r"\s*×\s*", "×", raw)))
    elif dims:
        caption.append("×".join(str(d) for d in dims))
    if it.attrs.get("note"):  # `\\` breaks a note into several caption lines
        caption += [x.strip() for x in it.attrs["note"].split("\\\\") if x.strip()]
    params = {"dims": dims}
    col = (it.attrs.get("color") or "").strip()
    if re.fullmatch(r"#[0-9A-Fa-f]{6}", col):        # [color=#RRGGBB] fixes this box's fill
        params["fill"] = col.upper()
    return Node(id=nid, shape=shape, title=title, sub=sub, caption=caption, kind=kind, cat=sd.cat,
                color=_color(sd.cat, mi, s), d3=_d3_for(shape, d3mode, dims), params=params,
                source_ids=[src, f"line {it.line}"])


def _op_node(op_id: str, nid: str, src: str, line: int) -> Node:
    name = op_name(op_id)
    return Node(id=nid, shape=op_shape(name), title="", kind="op", cat="op", color=0,
                params={"op": name}, source_ids=[src, f"line {line}"])


def _resolve_port(doc: Doc, ref: str) -> tuple[str, str]:
    """'enc.in' -> ('enc', 'in'); 'enc' -> ('enc', ''); 'img' -> ('img', '')."""
    mid, _, port = ref.partition(".")
    return mid, port


def _legend(fig: Figure, doc: Doc, s: Settings):
    want = s.legend if s.legend in ("yes", "no") else ("yes" if doc.emphasis.get("legend", "no").lower() in ("yes", "true") else "no")
    if want != "yes":
        return
    from .validator import ABBREVIATIONS, COMMON, abbreviations_in
    abbr = []
    for n in fig.nodes:
        for a in abbreviations_in(f"{n.title} {n.sub}"):
            if a not in COMMON and a not in abbr:
                abbr.append(a)
    ops, styles = [], []
    for n in fig.nodes:
        if n.kind == "op" and n.shape not in ops:
            ops.append(n.shape)
    for e in fig.edges:
        if e.style in EDGE_TEXT and e.style not in styles and EDGE_TEXT[e.style] not in [EDGE_TEXT[x] for x in styles]:
            styles.append(e.style)
    if styles == ["solid"]:
        styles = []                                  # one arrow style needs no key
    styles.sort(key=lambda x: x != "solid")
    for sh in ops:
        fig.legend.append(LegendItem(kind="op", key=sh, text=OP_TEXT.get(sh[3:], sh[3:])))
    for st in styles:
        fig.legend.append(LegendItem(kind="edge", key=st, text=EDGE_TEXT[st]))
    for a in abbr:                                   # M3: abbreviation legend inside the figure
        fig.legend.append(LegendItem(kind="abbr", key=a, text=ABBREVIATIONS[a]))


def _align_ports(fig: Figure):
    """A port tag alone on its row moves over the box it connects to."""
    from .render import place_node
    for p in [n for n in fig.nodes if n.kind == "port"]:
        if any(o is not p and o.y < p.y + p.h and o.y + o.h > p.y for o in fig.nodes) or \
                any(g.y < p.y + p.h and g.y + g.h > p.y for g in fig.groups):
            continue
        peers = [e.dst for e in fig.edges if e.src == p.id] + [e.src for e in fig.edges if e.dst == p.id]
        peers = [fig.node(x) for x in peers if any(n.id == x for n in fig.nodes)]
        if not peers:
            continue
        q = peers[0]
        cx = q.port("top")[0] if p.y < q.y else q.port("bottom")[0]
        x = min(max(cx - p.w / 2, MARGIN), fig.width - MARGIN - p.w)
        place_node(p, x, p.y)


def _finish(fig: Figure, doc: Doc, s: Settings, width_in: float):
    """Layout, size the canvas, route edges, place the legend."""
    direction = doc.meta.get("direction", "LR").upper()
    direction = direction if direction in ("LR", "TB") else "LR"
    _legend(fig, doc, s)
    place_figure(fig, s, width_in, direction)


def resize_node(n: Node, w: float, h: float) -> None:
    """A box the user resized (canvas edit): it grows, never below the size its text needs."""
    w0, h0 = n.params.setdefault("_size0", [n.gw, n.gh])
    gw, gh = max(w, w0), max(h, h0)
    n.h += gh - n.gh
    n.w = max(n.w - n.gw + gw, gw)
    n.gw, n.gh = gw, gh


def place_figure(fig: Figure, s: Settings, width_in: float, direction: str, sizes: dict | None = None):
    """Layout (with the user's frame / box sizes), canvas size, legend box, arrows."""
    W = width_in * 72
    fig.width = W
    for key, (w, h) in (sizes or {}).items():
        n = next((n for n in fig.nodes if n.id == key), None)
        if n is not None and n.kind != "port":
            resize_node(n, w, h)
    layout_figure(fig, s, direction, W - 2 * MARGIN, MARGIN, sizes=sizes)
    if fig.kind != "module":          # module figures place their link boxes in layout._layout_module
        _align_ports(fig)
    xs = [n.x + n.w for n in fig.nodes] + [g.x + g.w for g in fig.groups]
    ys = [n.y + n.h for n in fig.nodes] + [g.y + g.h for g in fig.groups]
    content_r = max(xs) if xs else W
    if content_r > W - MARGIN + 0.5:
        fig.warnings.append(f"content is {(content_r + MARGIN) / 72:.2f} in wide, wider than {width_in:.2f} in; "
                            "use a wider preset or split the module")
        fig.width = content_r + MARGIN
    H = (max(ys) if ys else 40) + MARGIN + 4
    fig.legend_box = None
    if fig.legend:
        lw = fig.width - 2 * MARGIN
        rows, x = 1, 0.0
        for it in fig.legend:
            iw = legend_item_w(it, s)
            if x + iw > lw - 8 and x > 0:
                rows, x = rows + 1, 0.0
            x += iw
        lh = rows * 12 + 4
        fig.legend_box = (MARGIN, H, lw, lh)
        H += lh + MARGIN
    asp = ASPECTS.get(s.aspect)
    if asp:
        target = fig.width / asp
        if target >= H:
            shift = (target - H) / 2
            for n in fig.nodes:
                n.y += shift
                n.gy += shift
            for g in fig.groups:
                g.y += shift
            if fig.legend_box:
                x0, y0, w0, h0 = fig.legend_box
                fig.legend_box = (x0, y0 + shift, w0, h0)
            H = target
        else:
            fig.warnings.append(f"content needs {H / 72:.2f} in of height; aspect {s.aspect} would cut it, so height is auto")
    fig.height = H
    route_figure(fig, s)


# ---------------------------------------------------------------- modes --

def _module_internals(doc: Doc, mod: Module, mi: int, d3mode: str, s: Settings, prefix: str,
                      group: str | None, hl: set[str]) -> tuple[list[Node], list[EdgeIR]]:
    nodes, edges = [], []
    for cid, c in mod.components.items():
        n = _item_node(c, f"{prefix}{cid}", "component", d3mode, s, mi, f"{mod.id}.{cid}")
        n.group = group
        n.highlight = cid in hl or f"{mod.id}.{cid}" in hl
        nodes.append(n)
    for oid, o in mod.ops.items():
        n = _op_node(oid, f"{prefix}{oid}", f"{mod.id}.{oid}", o.line)
        n.group = group
        nodes.append(n)
    return nodes, edges


def build_module_figure(doc: Doc, mod: Module, mi: int, s: Settings, hl: set[str],
                        tags: dict[str, str] | None = None) -> Figure:
    tags = tags or {}
    d3mode = _style_d3(doc, s)
    tag = tags.get(mod.id, "")
    fig = Figure(id=f"module-{mod.id}", title=f"{tag} · {mod.name}" if tag else mod.name, kind="module",
                 preset=s.preset)
    gid = f"g-{mod.id}"
    fig.groups.append(Group(id=gid, title=mod.name, repeat=mod.repeat, highlight=False, tag=tag,
                            color=mi, notes=list(mod.notes), source_ids=[mod.id, f"line {mod.line}"]))
    nodes, _ = _module_internals(doc, mod, mi, d3mode, s, "", gid, hl)
    fig.nodes = list(nodes)
    flow_edges = [EdgeIR(id=f"e{k}", src=e.src, dst=e.dst, style=e.style, label=e.label,
                         source_ids=[f"line {e.line}"]) for k, e in enumerate(mod.edges)]
    _link_boxes(doc, mod, fig, flow_edges, tags)
    fig.edges = flow_edges + [e for e in fig.edges if e not in flow_edges]
    for n in fig.nodes:
        measure_node(n, s)
    _finish(fig, doc, s, s.width_in())
    return fig



# ------------------------------------------------------------ link boxes --

def _port(pid: str, title: str, src_ids: list[str]) -> Node:
    return Node(id=pid, shape="port", title=title, kind="port", cat="io", color=5, source_ids=src_ids)


def _link_name(doc: Doc, ref: str, tags: dict[str, str] | None) -> str:
    """What a link box says: the module number (M3); an input / output keeps a short name."""
    mid, _ = _resolve_port(doc, ref)
    if tags and mid in tags:
        return tags[mid]
    if mid in doc.modules:
        return doc.modules[mid].name
    it = doc.inputs.get(mid) or doc.outputs.get(mid)
    if not it:
        return mid
    name = re.sub(r"\s*\([^)]*\)", "", prettify(it.text)).strip() or prettify(it.text)
    return name


def boundary_used(doc: Doc, mid: str, port: str) -> bool:
    """True when some connection uses `mid.in` (or the bare module id) / `mid.out`."""
    for e in doc.connections:
        ref = e.dst if port == "in" else e.src
        m, p = _resolve_port(doc, ref)
        if m == mid and p in ("", port):
            return True
    return False


def _link_boxes(doc: Doc, mod: Module, fig: Figure, flow: list[EdgeIR], tags: dict[str, str] | None) -> None:
    """Link boxes of a module figure (user decision 2026-11-20): each says only the other module's number,
    and there is one box per linked module and inner box, so it is clear which module feeds which box.

    `in` / `out` of the flow: one box per linked module when `in` feeds a single box (or a single box
    feeds `out`); when several boxes share the module input, the prompt does not say which source feeds
    which box, so one box lists them all ("M2, M3"). A boundary that no connection uses is not drawn."""
    from .parser import _norm_op
    ids = {n.id for n in fig.nodes}
    conns = list(enumerate(doc.connections))
    for port, incoming in (("in", True), ("out", False)):
        mine = [(k, e) for k, e in conns
                if _resolve_port(doc, e.dst if incoming else e.src)[0] == mod.id
                and _resolve_port(doc, e.dst if incoming else e.src)[1] in ("", port)]
        fe = [e for e in flow if (e.src if incoming else e.dst) == port]
        if not mine:                                   # nothing outside uses this boundary
            for e in fe:
                flow.remove(e)
            continue
        names: dict[tuple[str, str], list] = {}      # (arrow style, label) -> links
        for k, e in mine:
            names.setdefault((e.style if e.style != "solid" else "", e.label), []).append((k, e))

        def title_of(lst):
            return ", ".join(dict.fromkeys(_link_name(doc, c.src if incoming else c.dst, tags) for _, c in lst))
        if len(fe) != 1 or len(names) == 1:
            title = title_of(mine)
            fig.nodes.insert(0 if incoming else len(fig.nodes),
                             _port(port, title, [f"{mod.id}.{port}"] + [f"line {e.line}" for _, e in mine]))
            continue
        inner = fe[0]
        flow.remove(inner)
        for j, ((style, clab), lst) in enumerate(names.items()):
            pid = port if j == 0 else f"{port}-{j + 1}"
            k0, c0 = lst[0]
            fig.nodes.insert(0 if incoming else len(fig.nodes),
                             _port(pid, title_of(lst), [f"{mod.id}.{port}"] + [f"line {c.line}" for _, c in lst]))
            a, b = (pid, inner.dst) if incoming else (inner.src, pid)
            lab = inner.label or clab
            flow.append(EdgeIR(id=inner.id if j == 0 else f"x{k0}", src=a, dst=b, style=style or inner.style,
                               label=lab, source_ids=inner.source_ids + [f"line {c.line}" for _, c in lst]))
    # links that target / leave a specific component: one box per (inner box, arrow style, label), listing
    # every module linked that way ("M5, M8"); a module linked to two inner boxes gets two boxes
    merged: dict[tuple, Node] = {}
    for k, e in conns:
        for ref, other, incoming in ((e.dst, e.src, True), (e.src, e.dst, False)):
            mid, port = _resolve_port(doc, ref)
            if mid != mod.id or port in ("", "in", "out"):
                continue
            inner = _norm_op(port) if port.startswith("op:") else port
            if inner not in ids:
                continue
            nm = _link_name(doc, other, tags)
            key = (inner, incoming, e.style, e.label)
            if key in merged:
                pn = merged[key]
                pn.source_ids.append(f"line {e.line}")
                if nm not in pn.params["_names"]:
                    pn.params["_names"].append(nm)
                    pn.title = ", ".join(pn.params["_names"])
                continue
            pid = f"x{k}{'i' if incoming else 'o'}"
            pn = _port(pid, nm, [f"line {e.line}"])
            pn.params["_names"] = [nm]
            fig.nodes.insert(0 if incoming else len(fig.nodes), pn)
            a, b = (pid, inner) if incoming else (inner, pid)
            fig.edges.append(EdgeIR(id=f"x{k}", src=a, dst=b, style=e.style, label=e.label,
                                    source_ids=[f"line {e.line}"]))
            merged[key] = pn


def _name_of(doc: Doc, ref: str, tags: dict[str, str] | None = None) -> str:
    """Name of a module / input / output; a module's number (M3) replaces its name when tags are given."""
    mid, _ = _resolve_port(doc, ref)
    if tags and mid in tags:
        return tags[mid]
    if mid in doc.modules:
        return doc.modules[mid].name
    it = doc.inputs.get(mid) or doc.outputs.get(mid)
    return prettify(it.text) if it else mid


def build_overview(doc: Doc, s: Settings, hl: set[str], tags: dict[str, str] | None = None) -> Figure:
    d3mode = _style_d3(doc, s)
    fig = Figure(id="overview", title=f"{doc.title} — overview", kind="overview")
    for iid, it in doc.inputs.items():
        fig.nodes.append(_item_node(it, iid, "input", d3mode, s, 0, iid))
    mcol = module_colors(doc, s, hl)
    for mod in doc.modules.values():
        mi = mcol[mod.id]
        shape = "box-3d" if d3mode == "3d" else "rounded-rect"
        sub = ""
        n = Node(id=mod.id, shape=shape, title=mod.name, sub=sub, kind="module", cat="block",
                 color=_color("block", mi, s) if s.color_by != "type" else mi, d3=d3mode == "3d", repeat=mod.repeat,
                 tag=(tags or {}).get(mod.id, ""),
                 highlight=mod.id in hl, source_ids=[mod.id, f"line {mod.line}"])
        fig.nodes.append(n)
    for oid, it in doc.outputs.items():
        fig.nodes.append(_item_node(it, oid, "output", d3mode, s, 0, oid))
    seen = set()
    for k, e in enumerate(doc.connections):
        a, b = _resolve_port(doc, e.src)[0], _resolve_port(doc, e.dst)[0]
        if a == b or (a, b) in seen:
            continue
        seen.add((a, b))
        fig.edges.append(EdgeIR(id=f"c{k}", src=a, dst=b, style=e.style, label=e.label, source_ids=[f"line {e.line}"]))
    for n in fig.nodes:
        n.highlight = n.highlight or n.id in hl
        measure_node(n, s)
    width = s.width_in()
    if s.overview_double and s.preset == "ieee-1col":
        width = PRESETS["ieee-2col"]["w"]
        fig.preset = "ieee-2col"
    else:
        fig.preset = s.preset
    _finish(fig, doc, s, width)
    return fig


def _summary(mod: Module) -> list[str]:
    if mod.keep:
        keep = list(mod.keep)
    else:
        keep = []
        for cid, c in mod.components.items():
            shape = c.attrs.get("shape") if c.attrs.get("shape") in SHAPES else infer_shape(c.text)
            if SHAPES[shape].cat not in MINOR_CATS:
                keep.append(cid)
        keep = keep[:4]
    # keep an operator when two or more kept parts merge into it
    for oid in mod.ops:
        preds = {e.src for e in mod.edges if e.dst == oid}
        if len(preds & set(keep)) >= 2 and oid not in keep:
            keep.append(oid)
    return keep


def build_allinone(doc: Doc, s: Settings, hl: set[str]) -> Figure:
    d3mode = _style_d3(doc, s)
    fig = Figure(id="allinone", title=doc.title, kind="allinone", preset=s.preset)
    for iid, it in doc.inputs.items():
        fig.nodes.append(_item_node(it, iid, "input", d3mode, s, 0, iid))
    collapsed = {}
    mcol = module_colors(doc, s, hl)
    for mod in doc.modules.values():
        mi = mcol[mod.id]
        keep = _summary(mod)
        if not keep:
            n = Node(id=mod.id, shape="box-3d" if d3mode == "3d" else "rounded-rect", title=mod.name,
                     kind="module", cat="block", color=mi, d3=d3mode == "3d", repeat=mod.repeat, highlight=mod.id in hl,
                     source_ids=[mod.id])
            fig.nodes.append(n)
            collapsed[mod.id] = mod.id
            continue
        gid = f"g-{mod.id}"
        fig.groups.append(Group(id=gid, title=mod.name, repeat=mod.repeat, highlight=mod.id in hl, color=mi,
                                notes=list(mod.notes), source_ids=[mod.id, f"line {mod.line}"]))
        nodes, _ = _module_internals(doc, mod, mi, d3mode, s, f"{mod.id}.", gid, hl)
        kept_ids = {f"{mod.id}.{k}" for k in keep}
        fig.nodes += [n for n in nodes if n.id in kept_ids]
        # contract hidden nodes: kept u -> kept v if a path exists through hidden nodes
        succ: dict[str, list[tuple[str, str]]] = {}
        for e in mod.edges:
            succ.setdefault(e.src, []).append((e.dst, e.style))
        for u in keep:
            q, seen = deque([(u, "solid")]), {u}
            while q:
                x, st = q.popleft()
                for y, st2 in succ.get(x, []):
                    if y in seen:
                        continue
                    seen.add(y)
                    if y in keep:
                        fig.edges.append(EdgeIR(id=f"{mod.id}.{u}>{y}", src=f"{mod.id}.{u}", dst=f"{mod.id}.{y}",
                                                style=st2 if x == u else "solid",
                                                source_ids=[mod.id]))
                    elif y != "out":
                        q.append((y, st2))
        collapsed[mod.id] = gid
    for oid, it in doc.outputs.items():
        fig.nodes.append(_item_node(it, oid, "output", d3mode, s, 0, oid))
    node_ids = {n.id for n in fig.nodes}
    seen = set()
    for k, e in enumerate(doc.connections):
        ends = []
        for ref in (e.src, e.dst):
            mid, port = _resolve_port(doc, ref)
            if mid in collapsed:
                full = f"{mid}.{port}"
                ends.append(full if full in node_ids else collapsed[mid])
            else:
                ends.append(mid)
        a, b = ends
        if a == b or (a, b) in seen:
            continue
        seen.add((a, b))
        fig.edges.append(EdgeIR(id=f"c{k}", src=a, dst=b, style=e.style, label=e.label, source_ids=[f"line {e.line}"]))
    for n in fig.nodes:
        n.highlight = n.highlight or n.id in hl
        measure_node(n, s)
    _finish(fig, doc, s, s.width_in())
    return fig


def build(doc: Doc, s: Settings, prompt: str = "") -> DiagramIR:
    from .views import prepare
    doc = prepare(doc, s)            # tensors / equations display options (a copy; the prompt is unchanged)
    hl = _highlights(doc)
    figures: list[Figure] = []
    if s.mode == "allinone":
        figures.append(build_allinone(doc, s, hl))
    else:
        tags = module_tags(doc)
        figures.append(build_overview(doc, s, hl, tags))
        mcol = module_colors(doc, s, hl)
        for mod in doc.modules.values():
            figures.append(build_module_figure(doc, mod, mcol[mod.id], s, hl, tags))
    return DiagramIR(title=doc.title, prompt=prompt, settings=s.to_dict(), figures=figures,
                     issues=[i.to_dict() for i in doc.issues])
