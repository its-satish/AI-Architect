"""Link boxes that name only the module, arrow weights, the importer's exact loss links, and the
smarter router (crossing-aware A*, bundles, straight arrows between overlapping boxes) — user
requests 2026-11-20 (batch 3)."""
import itertools
from pathlib import Path

from archdiag.builder import build
from archdiag.importer import convert
from archdiag.parser import parse
from archdiag.render import figure_svg
from archdiag.shapes import SHAPES
from archdiag.styles import Settings
from archdiag.validate import structural_check

ROOT = Path(__file__).parent.parent
PISF = ROOT / "prompt" / "PISF_default.txt"


def _build(path, **kw):
    text = path.read_text(encoding="utf-8")
    doc = parse(text, set(SHAPES))
    return doc, build(doc, Settings.from_dict({"mode": "module", **kw}), text)


def _fig(d, fid):
    return next(f for f in d.figures if f.id == fid)


def _crossings(f):
    n = 0
    for e1, e2 in itertools.combinations(f.edges, 2):
        if {e1.src, e1.dst} & {e2.src, e2.dst} or (e1.src == e2.src and e1.style == e2.style):
            continue
        for (a, b), (c, d) in itertools.product(zip(e1.points, e1.points[1:]), zip(e2.points, e2.points[1:])):
            h1, h2 = abs(a[1] - b[1]) < .01, abs(c[1] - d[1]) < .01
            if h1 == h2:
                continue
            (a, b), (c, d) = ((a, b), (c, d)) if h1 else ((c, d), (a, b))
            if min(a[0], b[0]) + .5 < c[0] < max(a[0], b[0]) - .5 and min(c[1], d[1]) + .5 < a[1] < max(c[1], d[1]) - .5:
                n += 1
    return n


def test_importer_keeps_which_module_feeds_which_loss():
    text = convert((ROOT / "prompt" / "PISF.txt").read_text(encoding="utf-8"), levels=("default",))["default"]
    assert "- pisf4.lpres ..> losses.Lpres" in text and "- pisf2.lpres2 ..> losses.Lpres" in text
    assert "- stage_heads.a8 ..> losses.Lds" in text and "- segmentation.out ..> losses.Lseg" in text
    assert "..> losses.in" not in text


def test_link_boxes_name_only_the_module_and_sit_by_their_box():
    doc, d = _build(PISF)
    f = _fig(d, "module-losses")
    ports = {n.id: n for n in f.nodes if n.kind == "port"}
    into = {e.dst: ports[e.src].title for e in f.edges if e.src in ports}
    assert set(into["Lpres"].split(", ")) == {"M5", "M8"}
    assert set(into["Lds"].split(", ")) == {"M4", "M7"} and into["Lseg"] == "M10"
    assert not any(t.startswith(("from", "to")) for t in (p.title for p in ports.values()))
    assert "in" not in ports and "out" not in ports            # boundaries no link uses are not drawn
    for e in f.edges:                                          # each link box is level with its box: straight
        if e.src in ports:
            assert len(e.points) == 2, (e.id, e.points)
    for p in ports.values():
        assert abs(p.w - p.h) < 0.01                           # square
    assert structural_check(doc, d)["fidelity"] == 100.0


def test_arrow_weights_by_style():
    _, d = _build(PISF)
    svg = figure_svg(_fig(d, "overview"), Settings())
    assert 'stroke-width="1.6"' in svg                          # main flow bold
    assert 'stroke-width="1.1" stroke-linejoin="round" stroke-dasharray="3.2 2"' in svg   # skip dashed
    assert 'stroke-dasharray="0.2 2.1"' in svg                 # loss dotted
    assert any(it.key == "solid" and it.text == "Main flow" for it in _fig(d, "overview").legend)


def test_router_examples_are_clean():
    total = 0
    for p in sorted((ROOT / "examples").glob("*.txt")):
        doc, d = _build(p)
        for f in d.figures:
            assert not any("could not route" in w for w in f.warnings), (p.name, f.id)
            total += _crossings(f)
    assert total <= 2, total


def test_pisf_overview_crossings_and_loss_lane():
    _, d = _build(PISF)
    ov = _fig(d, "overview")
    assert _crossings(ov) <= 20                                 # 34 before the crossing-aware router
    losses = ov.node("losses")
    assert losses.y > max(n.y + n.h for n in ov.nodes if n.kind == "module" and n.id != "losses") - 0.5
