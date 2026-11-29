"""v2 canvas edits (edits.py), display options (views.py), link boxes, proposed colours."""
from pathlib import Path

import pytest

from archdiag.builder import build, module_colors, _highlights
from archdiag.edits import apply_edits, clean_edits, edit_prompt, element_ref
from archdiag.parser import parse
from archdiag.shapes import SHAPES
from archdiag.storage import Store
from archdiag.styles import Settings
from archdiag.validate import structural_check
from archdiag.views import is_formula, strip_formula

ROOT = Path(__file__).parent.parent
EX = ROOT / "examples" / "01_hybrid_vit.txt"
PISF = ROOT / "prompt" / "PISF_default.txt"


def _build(path, **kw):
    text = path.read_text(encoding="utf-8")
    doc = parse(text, set(SHAPES))
    return doc, build(doc, Settings.from_dict(kw), text), text


# ---------------------------------------------------------------- overlay --

def test_move_node_reroutes_and_keeps_base():
    doc, d, _ = _build(EX)
    f = next(f for f in d.figures if f.id == "module-cnn")
    n0 = f.node("c1")
    d.edits = clean_edits({"move": {"module-cnn": {"c1": [0, 30]}}})
    v = apply_edits(d)
    n1 = next(f for f in v.figures if f.id == "module-cnn").node("c1")
    assert abs(n1.y - n0.y - 30) < 0.01 and abs(n1.x - n0.x) < 0.01
    assert f.node("c1").y == n0.y                       # the automatic layout is untouched
    e = next(e for e in next(f for f in v.figures if f.id == "module-cnn").edges if e.dst == "c1")
    assert abs(e.points[-1][1] - n1.port("left")[1]) < 8 or e.points[-1][1] <= n1.gy + 0.5


def test_group_move_moves_members_and_canvas_grows():
    doc, d, _ = _build(EX)
    f = next(f for f in d.figures if f.id == "module-cnn")
    h0 = f.height
    d.edits = {"move": {"module-cnn": {"group:g-cnn": [0, 200]}}}
    v = next(x for x in apply_edits(d).figures if x.id == "module-cnn")
    assert v.groups[0].y - f.groups[0].y == pytest.approx(200)
    assert all(v.node(n.id).y - n.y == pytest.approx(200) for n in f.nodes if n.group == "g-cnn")
    assert v.height > h0 + 150


def test_pinned_arrow_kept_until_its_box_moves():
    doc, d, _ = _build(EX)
    f = next(f for f in d.figures if f.id == "module-cnn")
    e = f.edges[1]
    a, b = e.points[0], e.points[-1]
    pts = [list(a), [a[0], a[1] + 20], [b[0], a[1] + 20], list(b)] if abs(a[0] - b[0]) > 0.1 else [list(a), list(b)]
    if abs(a[1] - b[1]) > 0.05 and len(pts) == 4:
        pts = [list(a), [a[0] + 4, a[1]], [a[0] + 4, b[1]], list(b)]
    d.edits = {"edge": {"module-cnn": {e.id: {"points": pts}}}}
    v = next(x for x in apply_edits(d).figures if x.id == "module-cnn")
    assert [list(p) for p in next(x for x in v.edges if x.id == e.id).points] == pts
    d.edits["move"] = {"module-cnn": {e.src: [0, 40]}}       # its box moved: routed again
    v = next(x for x in apply_edits(d).figures if x.id == "module-cnn")
    assert [list(p) for p in next(x for x in v.edges if x.id == e.id).points] != pts


def test_forced_sides_and_fill():
    doc, d, _ = _build(EX)
    f = next(f for f in d.figures if f.id == "module-cnn")
    e = f.edges[0]
    d.edits = clean_edits({"edge": {"module-cnn": {e.id: {"sides": ["bottom", "bottom"]}}},
                           "fill": {"cnn.c1": "#ff0000", "bad": "red"}})
    assert d.edits["fill"] == {"cnn.c1": "#FF0000"}
    v = apply_edits(d)
    vf = next(x for x in v.figures if x.id == "module-cnn")
    ve = next(x for x in vf.edges if x.id == e.id)
    src = vf.node(e.src)
    assert abs(ve.points[0][1] - src.port("bottom")[1]) < 0.5
    assert vf.node("c1").params["fill"] == "#FF0000"
    from archdiag.render import figure_svg
    assert 'fill="#FF0000"' in figure_svg(vf, Settings())


def test_store_applies_edits_on_load(tmp_path):
    doc, d, _ = _build(EX)
    st = Store(tmp_path / "t.db")
    d.edits = {"move": {"module-cnn": {"c1": [0, 25]}}}
    did, _ = st.save(d, "<svg/>")
    y0 = next(f for f in d.figures if f.id == "module-cnn").node("c1").y
    assert next(f for f in st.get(did)["ir"].figures if f.id == "module-cnn").node("c1").y == pytest.approx(y0 + 25)
    assert next(f for f in st.get(did, raw=True)["ir"].figures if f.id == "module-cnn").node("c1").y == pytest.approx(y0)


# ------------------------------------------------------------ prompt edits --

def test_text_shape_module_and_label_edits_write_the_prompt():
    doc, d, text = _build(EX)
    f = next(f for f in d.figures if f.id == "module-cnn")
    info = element_ref(doc, f, "node", "c1")
    assert info["type"] == "item" and info["text"].startswith("Conv2D")
    new = edit_prompt(text, info, text="Conv2D 3->32 k3 s2")
    line = new.split("\n")[info["line"] - 1]
    assert "Conv2D 3->32 k3 s2" in line and "[dims=" in line          # attributes kept
    new2 = edit_prompt(new, info, shape="pool")
    assert "[shape=pool]" in new2.split("\n")[info["line"] - 1]
    g = element_ref(doc, f, "group", "g-cnn")
    assert "## MODULE cnn: Stem" in edit_prompt(text, g, text="Stem")
    e = next(e for e in f.edges if e.id.startswith("e"))
    info_e = element_ref(doc, f, "edge", e.id)
    new3 = edit_prompt(text, info_e, text="feat")
    assert parse(new3, set(SHAPES)).ok and "feat" in new3.split("\n")[info_e["line"] - 1]
    with pytest.raises(ValueError):
        edit_prompt(text, info, shape="no-such-shape")


# ------------------------------------------------------------ display opts --

def test_equations_off_keeps_symbols():
    assert strip_formula("(ii) P = softmax$_k$(a)") == "(ii) P"
    assert strip_formula("$\\hat{F}_l$ (l = ½, ¼)") == "$\\hat{F}_l$"
    assert strip_formula("Multi-Head Attention h=8") == "Multi-Head Attention h=8"
    assert is_formula("$F \\in \\mathbb{R}^{H}$") and not is_formula("×0.1")


@pytest.mark.parametrize("tensors,equations", [(True, False), (False, False), (True, True), (False, True)])
def test_display_options_keep_full_fidelity(tensors, equations):
    doc, d, text = _build(PISF, mode="module", tensors=tensors, equations=equations)
    rep = structural_check(doc, d)
    assert rep["fidelity"] == 100.0 and rep["errors"] == 0
    shapes = {n.shape for f in d.figures for n in f.nodes}
    assert ("tensor" in shapes) == tensors


def test_proposed_modules_share_one_colour():
    doc = parse(PISF.read_text(encoding="utf-8"))
    hl = _highlights(doc)
    col = module_colors(doc, Settings(), hl)
    assert col["pisf4"] == col["pisf2"]
    from archdiag.styles import palette_size
    n = palette_size(Settings().palette)
    assert all(v % n != col["pisf4"] % n for m, v in col.items() if m not in hl)


def test_link_boxes_touch_their_frame():
    doc, d, _ = _build(PISF, mode="module")
    for f in d.figures:
        if f.kind != "module":
            continue
        g = f.groups[0]
        for p in (n for n in f.nodes if n.kind == "port"):
            gap = min(abs(p.x + p.w - g.x), abs(p.x - (g.x + g.w)), abs(p.y + p.h - g.y), abs(p.y - (g.y + g.h)))
            assert gap < 8.5, (f.id, p.id, gap)
