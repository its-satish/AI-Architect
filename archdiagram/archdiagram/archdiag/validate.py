"""Deterministic checks (early version of Validator layers A and B).

Layer A — structural fidelity: every module, component, operator and flow edge
from the prompt is drawn exactly once, and nothing is drawn that the prompt
didn't ask for (every element traces back via source_ids).
Layer B — geometry: no overlapping boxes, no arrow through a box, text >= 8 pt,
everything inside the canvas.
The full Validator agent (layers C-E + auto-fix) arrives in M3.
"""
from __future__ import annotations

from .ir import DiagramIR, Figure
from .parser import Doc
from .render import node_obstacles
from .styles import Settings

MIN_PT = 8.0


def _overlap(a, b, tol=0.3):
    return (a[0] < b[0] + b[2] - tol and a[0] + a[2] > b[0] + tol and
            a[1] < b[1] + b[3] - tol and a[1] + a[3] > b[1] + tol)


def _seg_rect(p, q, r, shrink=0.6):
    x, y, w, h = r[0] + shrink, r[1] + shrink, r[2] - 2 * shrink, r[3] - 2 * shrink
    lo_x, hi_x = min(p[0], q[0]), max(p[0], q[0])
    lo_y, hi_y = min(p[1], q[1]), max(p[1], q[1])
    return lo_x < x + w and hi_x > x and lo_y < y + h and hi_y > y


def geometry_issues(f: Figure) -> list[dict]:
    out = []
    ns = f.nodes
    for i in range(len(ns)):
        for j in range(i + 1, len(ns)):
            a, b = ns[i], ns[j]
            if _overlap((a.x, a.y, a.w, a.h), (b.x, b.y, b.w, b.h)):
                out.append({"rule": "overlap", "severity": "error", "figure": f.id, "element": a.id,
                            "message": f"`{a.id}` overlaps `{b.id}`"})
    for e in f.edges:
        for n in ns:
            for r in node_obstacles(n):
                for p, q in zip(e.points, e.points[1:]):
                    if _seg_rect(p, q, r):
                        own = n.id in (e.src, e.dst)
                        # an arrow may touch its own endpoints' boxes only at the port
                        if own and (p == e.points[0] or q == e.points[-1]):
                            continue
                        out.append({"rule": "edge-through-box", "severity": "error", "figure": f.id, "element": e.id,
                                    "message": f"arrow {e.src} → {e.dst} passes through `{n.id}`"})
                        break
    for n in ns:
        if n.x < -0.5 or n.y < -0.5 or n.x + n.w > f.width + 0.5 or n.y + n.h > f.height + 0.5:
            out.append({"rule": "out-of-canvas", "severity": "error", "figure": f.id, "element": n.id,
                        "message": f"`{n.id}` is outside the canvas"})
    seen, uniq = set(), []
    for i in out:
        k = (i["rule"], i["element"], i["message"])
        if k not in seen:
            seen.add(k)
            uniq.append(i)
    return uniq


def structural_check(doc: Doc, d: DiagramIR) -> dict:
    s = Settings.from_dict(d.settings)
    from .views import prepare
    doc = prepare(doc, s)            # same view as build(): a folded tensor is not "missing"
    expected, found, issues = 0, 0, []
    figs = {f.id: f for f in d.figures}
    if s.mode == "allinone":
        f = d.figures[0]
        for mid in doc.modules:
            expected += 1
            if any(g.id == f"g-{mid}" for g in f.groups) or any(n.id == mid for n in f.nodes):
                found += 1
            else:
                issues.append({"rule": "missing", "severity": "error", "element": mid, "message": f"module `{mid}` missing"})
        for n in f.nodes:
            if not n.source_ids:
                issues.append({"rule": "untraced", "severity": "error", "element": n.id,
                               "message": f"`{n.id}` does not trace back to the prompt"})
    else:
        ov = figs.get("overview")
        for ref in list(doc.inputs) + list(doc.modules) + list(doc.outputs):
            expected += 1
            if ov and any(n.id == ref for n in ov.nodes):
                found += 1
            else:
                issues.append({"rule": "missing", "severity": "error", "element": ref, "message": f"`{ref}` missing from overview"})
        for mid, mod in doc.modules.items():
            f = figs.get(f"module-{mid}")
            ids = {n.id for n in f.nodes} if f else set()
            for ref in list(mod.components) + list(mod.ops):
                expected += 1
                if ref in ids:
                    found += 1
                else:
                    issues.append({"rule": "missing", "severity": "error", "element": f"{mid}.{ref}",
                                   "message": f"`{ref}` missing from module `{mid}`"})
            # a boundary (in / out) no connection uses is not drawn; one that several modules use may be
            # drawn as one link box per module ("in", "in-2", ...) carrying the connection's arrow style
            from .builder import boundary_used
            unused = {p for p in ("in", "out") if not boundary_used(doc, mid, p)}

            def key(a, b, st):
                a, b = a.split("-")[0] if a.startswith("in") else a, b.split("-")[0] if b.startswith("out") else b
                return (a, b, "*" if "in" in (a, b) or "out" in (a, b) else st)
            want = {key(e.src, e.dst, e.style) for e in mod.edges if not ({e.src, e.dst} & unused)}
            got = {key(e.src, e.dst, e.style) for e in f.edges} if f else set()
            expected += len(want)
            found += len(want & got)
            for w in sorted(want - got):
                issues.append({"rule": "missing-edge", "severity": "error", "element": f"{mid}:{w[0]}->{w[1]}",
                               "message": f"arrow {w[0]} → {w[1]} missing in `{mid}`"})
    for f in d.figures:
        issues += geometry_issues(f)
        for w in f.warnings:
            issues.append({"rule": "layout", "severity": "warning", "figure": f.id, "element": "", "message": w})
    if s.small_pt < MIN_PT:
        issues.append({"rule": "font-size", "severity": "error", "element": "",
                       "message": f"smallest text is {s.small_pt} pt, below the {MIN_PT} pt minimum"})
    fidelity = 100.0 * found / expected if expected else 100.0
    return {"fidelity": round(fidelity, 2), "expected": expected, "found": found,
            "errors": sum(1 for i in issues if i["severity"] == "error"),
            "warnings": sum(1 for i in issues if i["severity"] == "warning"), "issues": issues}
