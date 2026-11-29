"""v2 canvas editing.

Two kinds of edit:

1. Layout edits, kept as an overlay on the stored diagram (`DiagramIR.edits`) and applied on top of
   the automatic layout every time the diagram is loaded, exported or regenerated:
       {"move": {figure: {node id | "group:<id>": [dx, dy]}},     # pt, relative to the auto layout
        "edge": {figure: {edge id: {"points": [[x, y], ...]}      # a hand-drawn arrow (pinned)
                                 | {"sides": [source side, target side]}}},
        "fill": {source ref: "#RRGGBB"},                          # box / frame colour, every figure
        "size": {figure: {"group:<id>" | node id: [w, h]}}}       # a resized module frame / box (pt)
   A resized frame lays its content out again (it re-flows to the new width; extra height spreads
   the rows); a resized box grows (never below what its text needs). Moves apply after that.
   A pinned arrow whose ends no longer touch its boxes (one of them moved, or the prompt changed)
   is routed automatically again.

2. Text and shape edits, written into the prompt itself (`edit_prompt`), so Generate keeps them.
"""
from __future__ import annotations

import re

from .ir import DiagramIR, Figure, Node
from .parser import ATTR_RE, Doc, parse
from .render import place_node
from .router import SIDE_OUT, route_figure
from .shapes import SHAPES
from .styles import Settings

MARGIN = 6.0
HEX = re.compile(r"#[0-9A-Fa-f]{6}")


# ------------------------------------------------------------------ overlay --

def clean_edits(e: dict | None) -> dict:
    """Keeps only well-formed entries (the edits come from the browser)."""
    out: dict = {"move": {}, "edge": {}, "fill": {}, "size": {}}
    if not isinstance(e, dict):
        return out
    for fig, mv in (e.get("move") or {}).items():
        if isinstance(mv, dict):
            ok = {str(k): [float(v[0]), float(v[1])] for k, v in mv.items()
                  if isinstance(v, (list, tuple)) and len(v) == 2 and (abs(float(v[0])) + abs(float(v[1]))) > 0.01}
            if ok:
                out["move"][str(fig)] = ok
    for fig, ed in (e.get("edge") or {}).items():
        if not isinstance(ed, dict):
            continue
        ok = {}
        for eid, v in ed.items():
            if not isinstance(v, dict):
                continue
            if isinstance(v.get("points"), list) and len(v["points"]) >= 2:
                ok[str(eid)] = {"points": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in v["points"]]}
            elif isinstance(v.get("sides"), list) and len(v["sides"]) == 2 and all(x in SIDE_OUT for x in v["sides"]):
                ok[str(eid)] = {"sides": list(v["sides"])}
        if ok:
            out["edge"][str(fig)] = ok
    for fig, sz in (e.get("size") or {}).items():
        if isinstance(sz, dict):
            ok = {str(k): [round(max(8.0, float(v[0])), 2), round(max(8.0, float(v[1])), 2)] for k, v in sz.items()
                  if isinstance(v, (list, tuple)) and len(v) == 2}
            if ok:
                out["size"][str(fig)] = ok
    for ref, col in (e.get("fill") or {}).items():
        if isinstance(col, str) and HEX.fullmatch(col.strip()):
            out["fill"][str(ref)] = col.strip().upper()
    return {k: v for k, v in out.items() if v}


def _shift(n: Node, dx: float, dy: float):
    place_node(n, n.x + dx, n.y + dy)


def _touches(n: Node, p) -> bool:
    x, y = p
    t = 1.6
    inside_x = n.gx - t <= x <= n.gx + n.gw + t
    inside_y = n.gy - t <= y <= n.gy + n.gh + t
    on_v = (abs(x - n.gx) <= t or abs(x - (n.gx + n.gw)) <= t) and inside_y
    on_h = (abs(y - n.gy) <= t or abs(y - (n.gy + n.gh)) <= t or abs(y - (n.y + n.h)) <= t) and inside_x
    return on_v or on_h


def _orthogonal(pts) -> bool:
    return all(abs(a[0] - b[0]) < 0.05 or abs(a[1] - b[1]) < 0.05 for a, b in zip(pts, pts[1:]))


def apply_edits(d: DiagramIR) -> DiagramIR:
    """The diagram as the user arranged it (a copy; `d` stays the automatic layout)."""
    if not d.edits:
        return d
    d = d.model_copy(deep=True)
    s = Settings.from_dict(d.settings)
    fills = d.edits.get("fill", {})
    direction = "LR"
    if d.edits.get("size"):
        direction = parse(d.prompt).meta.get("direction", "LR").upper()
        direction = direction if direction in ("LR", "TB") else "LR"
    for f in d.figures:
        for n in f.nodes:
            if n.source_ids and n.source_ids[0] in fills and n.kind != "port":
                n.params["fill"] = fills[n.source_ids[0]]
        for g in f.groups:
            if g.source_ids and g.source_ids[0] in fills:
                g.fill = fills[g.source_ids[0]]
        mv = d.edits.get("move", {}).get(f.id, {})
        ed = d.edits.get("edge", {}).get(f.id, {})
        sz = d.edits.get("size", {}).get(f.id, {})
        if sz:
            _resize(f, s, sz, direction)
        if not mv and not ed:
            continue
        nodes = {n.id: n for n in f.nodes}
        for key, (dx, dy) in mv.items():
            if key.startswith("group:"):
                g = next((g for g in f.groups if g.id == key[6:]), None)
                if g is None:
                    continue
                g.x += dx
                g.y += dy
                for n in f.nodes:
                    if n.group == g.id:
                        _shift(n, dx, dy)
            elif key in nodes:
                _shift(nodes[key], dx, dy)
        _fit_canvas(f)
        pinned, forced = {}, {}
        for e in f.edges:
            v = ed.get(e.id)
            if not v:
                continue
            if "points" in v:
                pts = [tuple(p) for p in v["points"]]
                a, b = nodes.get(e.src), nodes.get(e.dst)
                if a and b and _orthogonal(pts) and _touches(a, pts[0]) and _touches(b, pts[-1]):
                    pinned[e.id] = pts
            elif "sides" in v:
                forced[e.id] = tuple(v["sides"])
        route_figure(f, s, forced=forced, pinned=pinned)
    return d


def _resize(f: Figure, s: Settings, sizes: dict, direction: str) -> None:
    """Lays the figure out again with the user's frame / box sizes (arrows routed afresh)."""
    from .builder import place_figure
    keep = [w for w in f.warnings if "moved boxes" in w]
    f.warnings = [w for w in f.warnings if "wide" not in w and "height" not in w]
    place_figure(f, s, s.width_in(f.preset), direction, sizes)
    f.warnings += keep


def _fit_canvas(f: Figure):
    """Moved boxes may leave the page: grow it (never shrink) and keep the legend below everything."""
    xs = [n.x + n.w for n in f.nodes] + [g.x + g.w for g in f.groups]
    ys = [n.y + n.h for n in f.nodes] + [g.y + g.h for g in f.groups]
    left = min([n.x for n in f.nodes] + [g.x for g in f.groups] + [MARGIN])
    top = min([n.y for n in f.nodes] + [g.y for g in f.groups] + [MARGIN])
    if left < MARGIN or top < MARGIN:          # dragged past the top / left edge: move everything back in
        dx, dy = max(0.0, MARGIN - left), max(0.0, MARGIN - top)
        for n in f.nodes:
            _shift(n, dx, dy)
        for g in f.groups:
            g.x += dx
            g.y += dy
        xs = [x + dx for x in xs]
        ys = [y + dy for y in ys]
    bottom = max(ys) if ys else 0
    if f.legend_box:
        x0, y0, w0, h0 = f.legend_box
        if bottom + 4 > y0:
            f.legend_box = (x0, bottom + 6, w0, h0)
        bottom = f.legend_box[1] + h0
    f.height = max(f.height, bottom + MARGIN)
    right = max(xs) if xs else 0
    if right + MARGIN > f.width + 0.5:
        f.warnings.append(f"moved boxes make the figure {(right + MARGIN) / 72:.2f} in wide")
        f.width = right + MARGIN


# ------------------------------------------------------------- prompt edits --

def element_ref(doc: Doc, f: Figure, kind: str, eid: str) -> dict:
    """What a canvas element is in the prompt: {type, ref, line, text, shape, editable...}."""
    if kind == "node":
        n = next((n for n in f.nodes if n.id == eid), None)
        if n is None:
            return {"type": "none"}
        ref = n.source_ids[0] if n.source_ids else ""
        base = {"ref": ref, "fill": n.params.get("fill", ""), "shape": n.shape}
        if n.kind == "port":
            return {"type": "port", **base, "note": "link boxes come from ## CONNECTIONS"}
        if n.kind == "op":
            return {"type": "op", **base, "note": "operators are written as op:NAME in the flow"}
        if n.kind == "module" or ref in doc.modules:
            m = doc.modules.get(ref)
            return {"type": "module", **base, "text": m.name if m else n.title, "line": m.line if m else 0}
        if ref in doc.inputs or ref in doc.outputs:
            it = doc.inputs.get(ref) or doc.outputs.get(ref)
            return {"type": "item", **base, "text": it.text, "line": it.line}
        mid, _, cid = ref.partition(".")
        m = doc.modules.get(mid)
        if m and cid in m.components:
            c = m.components[cid]
            return {"type": "item", **base, "text": c.text, "line": c.line}
        return {"type": "none", **base}
    if kind == "group":
        g = next((g for g in f.groups if g.id == eid), None)
        m = doc.modules.get(g.source_ids[0]) if g and g.source_ids else None
        if not m:
            return {"type": "none"}
        return {"type": "module", "ref": m.id, "text": m.name, "line": m.line, "fill": g.fill}
    if kind in ("edge", "label"):
        e = next((e for e in f.edges if e.id == eid), None)
        if e is None:
            return {"type": "none"}
        src = _doc_edge(doc, f, e.id)
        if src is None:
            return {"type": "none", "note": "edit this arrow in the prompt"}
        return {"type": "edge", "text": src.label, "line": src.line, "src": src.src, "dst": src.dst}
    return {"type": "none"}


def _doc_edge(doc: Doc, f: Figure, eid: str):
    m = re.fullmatch(r"([ecx])(\d+)", eid)
    if not m:
        return None
    k = int(m.group(2))
    if m.group(1) in ("c", "x"):
        return doc.connections[k] if k < len(doc.connections) else None
    mod = doc.modules.get(f.id.replace("module-", "", 1)) if f.kind == "module" else None
    return mod.edges[k] if mod and k < len(mod.edges) else None


def _split_comment(line: str) -> tuple[str, str]:
    q = False
    for i, ch in enumerate(line):
        if ch == '"':
            q = not q
        if (ch == "#" and not q and (i == 0 or line[i - 1].isspace())
                and (i + 1 == len(line) or line[i + 1] in " \t") and not line.lstrip().startswith("##")):
            return line[:i].rstrip(), " " + line[i:]
    return line.rstrip(), ""


def _quote(v: str) -> str:
    return '"' + v.replace('"', '\\"') + '"' if re.search(r'[\s,\]"]', v) else v


def _set_attr(body: str, key: str, value: str | None) -> str:
    """Sets / removes `[key=value]` in an item line body."""
    found = False

    def rep(m):
        nonlocal found
        if m.group(1).lower() != key:
            return m.group(0)
        found = True
        return "" if value is None else f"[{key}={_quote(value)}]"
    out = ATTR_RE.sub(rep, body)
    if not found and value is not None:
        out = out.rstrip() + f" [{key}={_quote(value)}]"
    return re.sub(r"\s{2,}\[", " [", out).rstrip()


def edit_prompt(prompt: str, info: dict, text: str | None = None, shape: str | None = None) -> str:
    """Writes a canvas text / shape edit into the prompt line the element came from."""
    lines = prompt.split("\n")
    ln = int(info.get("line") or 0)
    if not 1 <= ln <= len(lines):
        raise ValueError("this element has no line in the prompt to edit")
    raw = lines[ln - 1]
    code, comment = _split_comment(raw)
    t = info.get("type")
    if text is not None:
        text = " ".join(text.replace("[", "(").replace("]", ")").split())
    if t == "module":
        if text is None or not text:
            raise ValueError("a module needs a name")
        m = re.match(r"^(\s*##\s*MODULE\s+[A-Za-z_][\w-]*\s*:\s*)(.*)$", code)
        if not m:
            raise ValueError("cannot find the module heading")
        code = m.group(1) + text
    elif t == "item":
        m = re.match(r"^(\s*-\s*[A-Za-z_][\w-]*\s*:\s*)(.*)$", code)
        if not m:
            raise ValueError("cannot find the item line")
        head, body = m.group(1), m.group(2)
        attrs = "".join(" " + a.group(0) for a in ATTR_RE.finditer(body))
        rest = ATTR_RE.sub("", body).strip()
        if text is not None:
            if not text:
                raise ValueError("the text cannot be empty")
            rest = text
        body = rest + attrs
        if shape is not None:
            if shape and shape not in SHAPES:
                raise ValueError(f"unknown shape `{shape}`")
            body = _set_attr(body, "shape", shape or None)
        code = head + body
    elif t == "edge":
        if text is None:
            raise ValueError("nothing to change")
        code = _set_edge_label(code, info, text)
    else:
        raise ValueError(info.get("note") or "this element cannot be edited here")
    lines[ln - 1] = code + comment
    new = "\n".join(lines)
    if not parse(new, set(SHAPES)).ok and parse(prompt, set(SHAPES)).ok:
        raise ValueError("that change would break the prompt")
    return new


def _set_edge_label(code: str, info: dict, label: str) -> str:
    src, dst = info.get("src", ""), info.get("dst", "")
    arrows = re.findall(r"-\[[^\]]*\]->|<->|-->|\.\.>|==>|->", ATTR_RE.sub("", code))
    if len(arrows) == 1:                         # a single arrow: [label="..."] on the line
        if re.search(r"-\[[^\]]*\]->", code):
            return re.sub(r"-\[[^\]]*\]->", f"-[{label}]->" if label else "->", code, count=1)
        return _set_attr(code, "label", label or None)
    # a chain: the arrow between src and dst becomes -[label]->
    pat = re.compile(r"(?<![\w:#.])(" + re.escape(src) + r")\s*(-\[[^\]]*\]->|->)\s*(" + re.escape(dst) + r")(?![\w#])")
    if not src or not pat.search(code):
        raise ValueError("this arrow is part of a chain with a dashed / dotted style; label it in the prompt")
    return pat.sub(lambda m: f"{m.group(1)} " + (f"-[{label}]->" if label else "->") + f" {m.group(3)}", code, count=1)
