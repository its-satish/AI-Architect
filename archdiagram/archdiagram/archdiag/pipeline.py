"""Generation pipeline: prompt -> lint -> IR -> layout/route -> SVG, as a stream of events.

Events are plain dicts so the server can forward them over a WebSocket and the
CLI can just consume them.
"""
from __future__ import annotations

import time
from typing import Iterator

from .creator import Creator
from .parser import parse
from .render import figure_elements, svg_open
from .shapes import SHAPES
from .styles import Settings
from .validator import build_checked, review


def lint(prompt: str) -> list[dict]:
    return [i.to_dict() for i in parse(prompt, set(SHAPES)).issues]


def generate(prompt: str, settings: dict | None = None, creator: Creator | None = None,
             reviewer=None, edits: dict | None = None) -> Iterator[dict]:
    """`creator` overrides the default Creator (tests pass one with a fake LLM). `edits` are the
    diagram's canvas edits (edits.py): drawn on top of the new layout and stored with it."""
    t0 = time.perf_counter()
    s = Settings.from_dict(settings)
    yield {"type": "step", "step": "parse", "status": "running"}
    doc = parse(prompt, set(SHAPES))
    issues = [i.to_dict() for i in doc.issues]
    yield {"type": "lint", "issues": issues}
    if not doc.ok:
        yield {"type": "step", "step": "parse", "status": "failed"}
        yield {"type": "error", "message": f"{len(doc.errors)} error(s) in the prompt; fix them and generate again"}
        return
    yield {"type": "step", "step": "parse", "status": "done", "ms": _ms(t0)}

    creator_info: dict = {}
    if s.creator != "off":
        c = creator or Creator(model=s.model or None)
        for ev in c.run(doc):
            if ev["type"] == "step" and ev["status"] in ("done", "fallback"):
                ev["ms"] = _ms(t0)
            yield ev
        creator_info = c.summary()
    else:
        yield {"type": "step", "step": "plan", "label": "Plan", "status": "off", "note": "Creator off"}

    yield {"type": "step", "step": "layout", "status": "running"}
    yield {"type": "step", "step": "validate", "status": "running"}
    d, report = build_checked(doc, s, prompt)       # layers A-C + auto-fix (<= 3 rounds, logged)
    d.creator = creator_info
    s = Settings.from_dict(d.settings)
    yield {"type": "step", "step": "layout", "status": "done", "ms": _ms(t0)}
    applied = [f for f in report.get("fixes", []) if f["applied"]]
    yield {"type": "step", "step": "validate", "status": "done", "ms": _ms(t0),
           "note": "; ".join(f"auto-fix {f['change']}" for f in applied)}

    yield {"type": "step", "step": "render", "status": "running"}
    from .edits import apply_edits, clean_edits
    d.edits = clean_edits(edits)
    view = apply_edits(d)
    for f in view.figures:
        yield {"type": "figure_start", "figure": f.id, "title": f.title, "kind": f.kind,
               "width": f.width, "height": f.height, "open": svg_open(f)}
        for kind, eid, el in figure_elements(f, s):
            yield {"type": "element", "figure": f.id, "kind": kind, "id": eid, "svg": el}
        yield {"type": "figure_done", "figure": f.id, "warnings": f.warnings, "groups": group_members(f)}
    yield {"type": "step", "step": "render", "status": "done", "ms": _ms(t0)}
    yield {"type": "report", "report": report}
    yield {"type": "result", "ir": d}
    if s.validator != "off":                         # layers D (semantic) + E (vision): advisory, after drawing
        t1 = time.perf_counter()
        for ev in (reviewer or review)(doc, d, s):
            if ev["type"] == "step" and ev["status"] == "done":
                ev["ms"] = _ms(t1)
            yield ev


def group_members(f) -> dict[str, list[str]]:
    """Frame id -> ids of the boxes inside it (the canvas moves them together)."""
    return {g.id: [n.id for n in f.nodes if n.group == g.id] for g in f.groups}


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)
