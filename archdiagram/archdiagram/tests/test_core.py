"""Core tests: parser, every example in both modes, geometry checks, exports."""
import io
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from archdiag.builder import build
from archdiag.export import export_figure, export_zip
from archdiag.gallery import gallery_svg
from archdiag.parser import parse
from archdiag.shapes import SHAPES, infer_shape
from archdiag.styles import PALETTES, Settings
from archdiag.text import label_runs, prettify
from archdiag.validate import structural_check

EXAMPLES = sorted((Path(__file__).parent.parent / "examples").glob("*.txt"))


def load(p):
    return p.read_text(encoding="utf-8")


# ---------------------------------------------------------------- parser --

def test_examples_parse_clean():
    for p in EXAMPLES:
        doc = parse(load(p), set(SHAPES))
        assert doc.ok, (p.name, [i.message for i in doc.errors])


def test_linter_finds_typo_with_suggestion():
    text = load(EXAMPLES[0]).replace("-> ffn ->", "-> fnn ->")
    msgs = [i.message for i in parse(text).errors]
    assert any("`fnn` used in flow but not declared" in m and "did you mean `ffn`" in m for m in msgs)
    assert any("`ffn` is declared but never used" in m for m in msgs)


def test_linter_rejects_solid_cycle_but_allows_dotted_feedback():
    base = "## DIAGRAM\ntitle: t\n## MODULE m: M\ncomponents:\n  - a: Linear\n  - b: Linear\nflow:\n  in -> a -> b -> out\n"
    assert parse(base + "  b -> a\n").errors
    assert parse(base + "  b ..> a\n").ok


def test_comments_and_op_ids():
    text = "## DIAGRAM\ntitle: t   # comment\n## MODULE m: M\ncomponents:\n  - a: Linear\nflow:\n  in -> a -> op:add#r1 -> out\n  in --> op:add#r1  # residual\n"
    doc = parse(text)
    assert doc.ok and doc.meta["title"] == "t"
    assert "op:add#r1" in doc.modules["m"].ops
    assert {e.style for e in doc.modules["m"].edges} == {"solid", "skip"}


def test_type_param_split_and_prettify():
    doc = parse(load(EXAMPLES[0]))
    c1 = doc.modules["cnn"].components["c1"]
    assert (c1.type, c1.params) == ("Conv2D", "3->64 k3 s2")
    assert prettify("256->1024->256") == "256 → 1024 → 256"
    assert prettify("224x224x3") == "224×224×3"


def test_math_runs():
    runs = label_runs(r"$F \in \mathbb{R}^{28\times28}$", 8)
    text = "".join(r.text for r in runs)
    assert "∈" in text and "ℝ" in text and "28×28" in text
    assert any(r.shift == "super" for r in runs)
    assert all(not r.bold for r in runs)  # maths stays regular weight


# ------------------------------------------------------------- shapes --

def test_shape_library_size_and_inference():
    assert len(SHAPES) >= 80
    assert infer_shape("Conv2D 3->64") == "conv"
    assert infer_shape("Multi-Head Attention h=8") == "multi-head-attention"
    assert infer_shape("LayerNorm") == "norm"
    assert infer_shape("BiLSTM 64->128") == "lstm"
    assert infer_shape("Global Average Pool") == "pool"
    assert infer_shape("Something unknown") == "block"
    # M2 benchmark findings: "block" alone is not a transformer; PyTorch names
    assert infer_shape("Conv Block 1->32") == "conv"
    assert infer_shape("SE Block") == "block"
    assert infer_shape("Transformer Block") == "transformer-block"
    assert infer_shape("LeakyReLU 0.2") == "activation"
    assert infer_shape("Unflatten 64x7x7") == "flatten"
    assert infer_shape("Vector Store") == "database"


@pytest.mark.parametrize("d3", [False, True])
def test_gallery_renders(d3):
    svg = gallery_svg(Settings(), d3)
    assert svg.startswith("<svg") and svg.count('class="ad-node"') == len(SHAPES)


# ------------------------------------------------------------- builds --

@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
@pytest.mark.parametrize("mode", ["module", "allinone"])
def test_examples_build_without_errors(path, mode):
    text = load(path)
    doc = parse(text, set(SHAPES))
    d = build(doc, Settings(mode=mode), text)
    rep = structural_check(doc, d)
    assert rep["fidelity"] == 100.0, rep
    assert rep["errors"] == 0, [i["message"] for i in rep["issues"] if i["severity"] == "error"]
    for f in d.figures:
        assert f.width > 0 and f.height > 0
        for n in f.nodes:  # nothing outside the canvas
            assert n.x >= 0 and n.x + n.w <= f.width + 0.5


@pytest.mark.parametrize("palette", list(PALETTES))
def test_every_palette_and_flat_style(palette):
    text = load(EXAMPLES[0])
    doc = parse(text)
    d = build(doc, Settings(mode="allinone", palette=palette, style="flat", color_by="module"), text)
    assert structural_check(doc, d)["errors"] == 0


def test_module_mode_layout_fits_ieee_single_column():
    text = load(EXAMPLES[0])
    d = build(parse(text), Settings(mode="module"), text)
    for f in d.figures:
        if f.kind == "module":
            assert abs(f.width - 3.5 * 72) < 0.01, f.id
        else:
            assert abs(f.width - 7.16 * 72) < 0.01  # overview uses double column


def test_text_scale_and_minimum_font():
    s = Settings(text_scale=2)
    assert (s.module_pt, s.label_pt, s.small_pt) == (12, 11, 10)
    assert Settings().small_pt >= 8


# ------------------------------------------------------------ exports --

def test_png_at_1200_dpi_is_exact_size():
    text = load(EXAMPLES[1])
    d = build(parse(text), Settings(mode="allinone"), text)
    name, data, mime = export_figure(d, d.figures[0], "png", 1200)
    im = Image.open(io.BytesIO(data))
    assert im.size[0] == 4200                       # 3.5 in × 1200 DPI
    assert round(im.info["dpi"][0]) == 1200
    assert name.endswith("_1200dpi.png") and mime == "image/png"


def test_jpeg_and_svg_and_zip():
    text = load(EXAMPLES[0])
    d = build(parse(text), Settings(mode="module"), text)
    _, jpg, _ = export_figure(d, d.figures[1], "jpeg", 1000)
    assert Image.open(io.BytesIO(jpg)).format == "JPEG"
    _, svg, _ = export_figure(d, d.figures[1], "svg", 1000)
    assert b"<metadata>" in svg and b"Times New Roman" in svg
    name, z = export_zip(d, 300)
    names = zipfile.ZipFile(io.BytesIO(z)).namelist()
    assert "prompt.txt" in names and "diagram.json" in names
    assert sum(n.endswith(".png") for n in names) == len(d.figures)  # one per module + overview


def test_unknown_format_is_rejected():
    text = load(EXAMPLES[1])
    d = build(parse(text), Settings(), text)
    with pytest.raises(ValueError, match="unknown format"):
        export_figure(d, d.figures[0], "docx", 1200)
    assert export_figure(d, d.figures[0], "pptx", 1200)[0].endswith(".pptx")   # M4 formats are in
