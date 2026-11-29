"""User requests 2026-11-23: the CLASP spec converted faithfully (author's module numbers and order,
arrow labels stay labels, text as written, symbolic shapes), the conversion check, settings shown when
equations are hidden, module resize, longer palettes, more shapes, Module-by-module by default."""
from pathlib import Path

from archdiag.builder import build, module_tags
from archdiag.edits import apply_edits, clean_edits
from archdiag.importer import SUGGESTED, convert, parse_dims
from archdiag.parser import parse
from archdiag.render import figure_svg
from archdiag.shapes import SHAPES, infer_shape
from archdiag.shapes_more import ICONS, NEW_INFER
from archdiag.styles import PALETTES, Settings, palette_size
from archdiag.validate import structural_check
from archdiag.views import is_formula

ROOT = Path(__file__).parent.parent
CLASP = (ROOT / "prompt" / "CLASP.txt").read_text(encoding="utf-8")


def _modules(text):
    return {m.id: m for m in parse(text, set(SHAPES)).modules.values()}


def test_clasp_keeps_the_authors_modules_numbers_and_order():
    res = convert(CLASP, levels=("default",))
    text = res["default"]
    mods = _modules(text)
    order = [(m.id, m.number) for m in mods.values()]
    assert [n for _, n in order] == [2, 3, 4, 5, 6, 7, 8, 0]          # M2 … M8 as in the spec, losses last
    assert "idx" in mods["tabm_backbone"].components and "Z" in mods["tabm_backbone"].components
    assert "odot" in str(mods["prior_power"].ops) and "am" in mods["decision"].components
    assert "title: CLASP (Class-conditional Lasso-Anchored Subspace Pairing)" in text
    doc = parse(text, set(SHAPES))
    tags = module_tags(doc)
    assert tags["preprocessing"] == "M2" and tags["decision"] == "M8" and tags["losses"] == "M9"


def test_clasp_arrow_labels_text_and_shapes_are_kept():
    text = convert(CLASP, levels=("default",))["default"]
    assert "m20" not in text and "minority:" not in text                       # labels are not boxes
    assert 'dz --> Xsyn [label="20 retained cols (real)"]' in text
    assert '- preprocessing.Xtr -> synth.in [label="minority rows only (< 10,000)"]' in text
    assert "61-pt grid on [−1.5, 1.5]" in text                                 # brackets as written
    assert "[dims=N×45]" in text and "[dims=B×8×10]" in text and "[dims=n$_c$×41]" in text
    assert 'ie ..> ec [label="× per minority class' in text                    # a dashed loop is feedback


def test_conversion_check_is_complete_for_clasp_and_pisf():
    for name in ("CLASP.txt", "PISF.txt"):
        c = convert((ROOT / "prompt" / name).read_text(encoding="utf-8"), levels=("default",))["check"]
        assert not c["problems"], (name, c["problems"])
        assert c["elements"][0] == c["elements"][1] and c["arrows"][0] == c["arrows"][1]


def test_clasp_builds_with_full_fidelity():
    text = convert(CLASP, levels=("default",))["default"]
    doc = parse(text, set(SHAPES))
    d = build(doc, Settings.from_dict({"mode": "module"}), text)
    assert structural_check(doc, d)["fidelity"] == 100.0
    ov = next(f for f in d.figures if f.id == "overview")
    assert [n.tag for n in ov.nodes if n.kind == "module"][:3] == ["M2", "M3", "M4"]


def test_settings_are_not_formulas():
    assert not is_formula("d$_{block}$ 512 · k = 8")
    assert not is_formula("$\\lambda_{jac}$ = 0.01 · warmup 3 ep")
    assert not is_formula("61-pt grid on [−1.5, 1.5] · $\\tau_{test}$ = +0.35")
    assert is_formula("$z = \\Phi^{-1}$(rank/(n$_c$+1))")
    assert is_formula("L = Dice(p, y) + CE(p, y)")
    text = convert(CLASP, levels=("default",))["default"]
    from archdiag.views import _strip_equations
    d = parse(text, set(SHAPES))
    _strip_equations(d)
    assert "k = 8" in d.modules["tabm_backbone"].components["t1"].attrs["note"]


def test_parse_dims_symbols():
    assert parse_dims("16×64³") == "16x64x64x64"
    assert parse_dims("N×45") == "N×45" and parse_dims("n$_c$×41") == "n$_c$×41"
    assert parse_dims("max") == "" and parse_dims("Union") == ""


def test_resize_frame_reflows_and_box_grows():
    text = convert(CLASP, levels=("default",))["default"]
    d = build(parse(text, set(SHAPES)), Settings.from_dict({"mode": "module"}), text)
    syn = next(f for f in d.figures if f.id == "module-synth")
    g = syn.groups[0]
    ov = next(f for f in d.figures if f.id == "overview")
    m = ov.node("synth")
    d.edits = clean_edits({"size": {syn.id: {"group:" + g.id: [g.w * 1.7, g.h * 0.6]},
                                    "overview": {"synth": [m.gw + 30, m.gh + 20]}}})
    e = apply_edits(d)
    syn2 = next(f for f in e.figures if f.id == syn.id)
    g2 = syn2.groups[0]
    assert g2.w > g.w * 1.5 and g2.h < g.h * 0.8                    # wider frame: fewer rows
    m2 = next(f for f in e.figures if f.id == "overview").node("synth")
    assert abs(m2.gw - (m.gw + 30)) < 0.5 and abs(m2.gh - (m.gh + 20)) < 0.5
    assert 'data-box="' in figure_svg(syn2, Settings())
    # shrinking a box below its text is refused (it keeps its size)
    d.edits = clean_edits({"size": {"overview": {"synth": [10, 10]}}})
    m3 = next(f for f in apply_edits(d).figures if f.id == "overview").node("synth")
    assert m3.gw >= m.gw - 0.01 and m3.gh >= m.gh - 0.01


def test_palettes_have_more_colours():
    for pid in PALETTES:
        assert palette_size(pid) >= 8, pid
        assert len(set(PALETTES[pid]["fills"])) == len(PALETTES[pid]["fills"]), pid


def test_new_shapes_render_and_infer():
    assert len(SHAPES) >= 130 and len(ICONS) >= 35
    for sid in NEW_INFER:
        assert SHAPES[sid].keywords
    from archdiag.gallery import gallery_svg
    svg = gallery_svg(Settings(), d3=False)
    assert all(f'id="node-{sid}"' in svg for sid in NEW_INFER)
    assert infer_shape("GCN layer") == "gnn-layer" and infer_shape("Firewall rules") == "firewall"
    assert infer_shape("Union $\\cup_c$ F$_c$") == "set-union" and infer_shape("Top-k Retriever") != "top-k"
    assert infer_shape("Latent renormalisation") == "block" and infer_shape("ECDF → Gaussian latent") == "distribution"
    assert infer_shape("$\\mathcal{L}$ = CE($z_{b,m}$, y)") != "latent"


def test_imports_open_module_by_module():
    assert all(v["mode"] == "module" for v in SUGGESTED.values())
