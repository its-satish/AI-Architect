"""PDF / EPS / PPTX / TikZ exports (archdiag/vector.py)."""
import io
import zipfile
from pathlib import Path

from archdiag import vector
from archdiag.builder import build
from archdiag.export import FORMATS_NOW, export_figure, export_zip, pptx_deck
from archdiag.parser import parse
from archdiag.render import figure_svg
from archdiag.shapes import SHAPES
from archdiag.styles import Settings

ROOT = Path(__file__).resolve().parent.parent


def _ir(mode="module"):
    text = (ROOT / "examples" / "01_hybrid_vit.txt").read_text(encoding="utf-8")
    doc = parse(text, set(SHAPES))
    return build(doc, Settings.from_dict({"mode": mode, "validator": "off"}), text)


def test_parse_svg_primitives():
    ir = _ir()
    f = ir.figures[1]
    W, H, items = vector.parse_svg(figure_svg(f, Settings.from_dict(ir.settings)))
    assert (W, H) == (round(f.width, 2), round(f.height, 2))
    texts = [i for i in items if isinstance(i, vector.Text)]
    shapes = [i for i in items if isinstance(i, vector.Shape)]
    assert texts and shapes and all(s.segs for s in shapes)
    assert any(t.group.startswith("node-") for t in texts)


def test_path_parser_and_arcs():
    segs = vector.path_segs("M 0 0 L 10 0 Q 15 0 15 5 A 5 5 0 0 1 10 10 h -10 v -10 Z")
    kinds = [s[0] for s in segs]
    assert kinds[:3] == ["M", "L", "C"] and kinds[-1] == "Z" and "C" in kinds[3:]
    arc_end = [s for s in segs if s[0] == "C"][-1]
    assert abs(arc_end[5] - 10) < 1e-6 and abs(arc_end[6] - 10) < 1e-6          # arc lands on (10, 10)
    assert segs[-3][1:] == (0.0, 10.0) and segs[-2][1:] == (0.0, 0.0)           # h / v relative moves
    pts = vector.flatten(vector.ellipse_segs(0, 0, 10, 5))[0]
    assert all(abs((x / 10) ** 2 + (y / 5) ** 2 - 1) < 0.01 for x, y in pts)


def test_tex_escape():
    assert vector.tex_escape("50% & x_1") == r"50\% \& x\_1"
    assert vector.tex_escape("α̃ (5×3)") == r"$\tilde{\alpha}$ (5$\times$3)"
    assert vector.tex_escape("Label map ŷ") == r"Label map $\hat{y}$"
    assert vector.tex_math("j≠k") == r"j\neq k"
    assert vector.tex_math(r"\hat{y}") == r"\hat{y}"


def test_every_format_exports():
    ir = _ir()
    for f in ir.figures[:2]:
        for fmt in ("pdf", "eps", "pptx", "tikz"):
            name, data, mime = export_figure(ir, f, fmt, 300)
            assert data and name.endswith({"pdf": ".pdf", "eps": ".eps", "pptx": ".pptx", "tikz": ".tex"}[fmt])
    f = ir.figures[1]
    pdf = export_figure(ir, f, "pdf", 300)[1]
    assert pdf.startswith(b"%PDF") and (b"TimesNewRoman" in pdf or b"LiberationSerif" in pdf)
    assert b"/Helvetica" not in pdf                               # every font embedded
    eps = export_figure(ir, f, "eps", 300)[1].decode("ascii")
    assert eps.startswith("%!PS-Adobe-3.0 EPSF-3.0") and f"%%BoundingBox: 0 0 {int(-(-f.width // 1))}" in eps
    tex = export_figure(ir, f, "tikz", 300)[1].decode("utf-8")
    assert r"\begin{tikzpicture}" in tex and r"\end{document}" in tex


def test_pptx_is_editable_and_deck_has_one_slide_per_figure():
    from pptx import Presentation
    ir = _ir()
    prs = Presentation(io.BytesIO(export_figure(ir, ir.figures[1], "pptx", 300)[1]))
    shapes = list(prs.slides[0].shapes)
    assert len(shapes) > 5 and any(s.shape_type == 6 for s in shapes)             # groups (MSO_SHAPE_TYPE.GROUP)
    runs = [r for s in shapes if s.shape_type == 6 for t in s.shapes if t.has_text_frame
            for p in t.text_frame.paragraphs for r in p.runs]
    assert runs and all(r.font.name for r in runs)
    name, deck = pptx_deck(ir)
    assert name.endswith(".pptx") and len(Presentation(io.BytesIO(deck)).slides) == len(ir.figures)


def test_zip_has_all_formats():
    ir = _ir("allinone")
    name, data = export_zip(ir, 150)
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    for ext in (".svg", ".png", ".jpg", ".pdf", ".eps", ".pptx", ".tex"):
        assert any(n.endswith(ext) for n in names), ext
    assert set(FORMATS_NOW) >= {"pdf", "eps", "pptx", "tikz"}
