"""Import of positioned figure specs (archdiag.importer). No LLM involved."""
from pathlib import Path

import pytest

from archdiag import importer
from archdiag.builder import build
from archdiag.parser import parse
from archdiag.shapes import SHAPES
from archdiag.styles import Settings
from archdiag.text import label_runs

ROOT = Path(__file__).resolve().parent.parent

SPEC = r'''# TinyNet — test figure
# TASK: Lesion Segmentation
canvas width=200 height=100

# ======================
# ROW 1 — input, encoder
# ======================
fmap Xin "1×64²" at=5,5 colors=stage1 label="CT slice" label_pos=above
conv prep "normalise\nrandom crop" right_of=Xin color=stage2_l depth=1.8
fmap X "1×32²" right_of=prep colors=stage1 label="X"
fmap t1 "16×16²" right_of=X colors=stage3 label="t$_1$"
fmap t2 "32×8²" right_of=t1 colors=stage3 label="t$_2$"
arrow Xin -> prep
arrow prep -> X
arrow X -> t1 label="enc1 1→16\nMaxPool, ReLU"
arrow t1 -> t2 label="enc2 16→32"
bracket brE X t2 label="Conv encoder — two conv blocks"

# ======================
# M3 — proposed gate
# ======================
conv g1 "(i) gate\n$\nabla$ trick" at=5,60 color=opn
fmap g "32×8²" right_of=g1 colors=novel label="G"
conv g2 "(ii) fuse" right_of=g color=opn
panel pg members=g1,g,g2 label="Gate block (1,024 params)"
chain g1 -> g -> g2
arrow t2 -> g1
arrow t1 -> g2 color=skip dashed=true

# ======================
# M4 — decoder, output
# ======================
conv dec "decoder 32→1\ntrilinear ×4" at=100,60 color=stage4_l
fmap y "1×32²" right_of=dec colors=stage6 label="logits"
block out "Mask $\hat{y}$\nbg · lesion" right_of=y
chain g2 -> dec -> y -> out

# ======================
# LOSSES — two terms
# ======================
block L1 "Dice" at=10,90 edge=loss dashed=true
block L2 "CE" at=40,90 edge=loss dashed=true
op s "Σ" x=L1 y=95
block Lt "Total loss" right_of=s edge=loss
arrow out -> L1 color=loss dashed=true
arrow y -> L2 color=loss dashed=true
arrow L1 -> s color=loss dashed=true label="×1"
arrow L2 -> s color=loss dashed=true label="×0.5"
arrow s -> Lt color=loss dashed=true

legend key items="stage1:Input|stage2_l:Preprocessing|stage3:Encoder|stage4:Decoder|novel:Proposed gate|stage6:Output|box:loss:Loss|dash:skip:Skip"
'''


def _lint_ok(text):
    doc = parse(text, set(SHAPES))
    assert not doc.errors, [i.to_dict() for i in doc.errors]
    return doc


def test_parse_spec_basics():
    sp = importer.parse_spec(SPEC)
    assert sp.title == "TinyNet" and sp.task == "Lesion Segmentation"
    assert sp.three_d
    assert sp.nodes["g1"].text == "(i) gate\n$\\nabla$ trick"      # \n breaks, \nabla is kept
    assert sp.nodes["prep"].cat == "stage2" and sp.nodes["g1"].cat is None
    assert sp.nodes["L1"].loss and sp.nodes["s"].loss and not sp.nodes["out"].loss
    styles = {(e.src, e.dst): e.style for e in sp.edges}
    assert styles[("t1", "g2")] == "skip" and styles[("out", "L1")] == "dotted" and styles[("X", "t1")] == "solid"
    assert importer.parse_dims("16×64³") == "16x64x64x64" and importer.parse_dims("encoder") == ""


def test_grouping():
    sp = importer.parse_spec(SPEC)
    inputs, outputs, groups = importer.group_spec(sp)
    assert inputs == ["Xin"] and outputs == ["out"]
    by_title = {g.title: g for g in groups}
    assert by_title["Conv encoder"].nodes == ["X", "t1", "t2"]
    assert by_title["Conv encoder"].purpose == "two conv blocks"
    assert by_title["Gate block (1,024 params)"].highlight          # legend says "Proposed"
    assert set(by_title["Losses"].nodes) == {"L1", "L2", "s", "Lt"}
    assert [g.kind for g in groups][-1] == "loss"
    assert sum(g.highlight for g in groups) == 1


def test_three_levels_lint_clean_and_build():
    res = importer.convert(SPEC, source_name="tiny.txt")
    for lv in importer.LEVELS:
        assert not [i for i in res["lint"][lv] if i["severity"] == "error"], (lv, res["lint"][lv])
        doc = _lint_ok(res[lv])
        s = Settings.from_dict({**importer.SUGGESTED[lv], "validator": "off"})
        ir = build(doc, s, res[lv])
        assert ir.figures and all(f.width > 0 for f in ir.figures)
    full, med, small = res["default"], res["medium"], res["small"]
    # default: labelled tensor->tensor arrows become layers, extra label lines become caption notes
    assert "- enc1: enc1 1→16 [note=\"MaxPool, ReLU\"]" in full
    assert "[shape=tensor] [dims=16x16x16]" in full
    assert "op:sum#s" in full and '[label="×0.5"]' in full
    assert "highlight: pg" in full
    # medium: tensors folded into their producer, one line per label
    assert "  - t1:" not in med and "- enc1: enc1 1→16 [dims=16x16x16]" in med
    assert "note=" not in med and "keep_in_summary:" in med
    # small: one module, one box per module, no losses
    sdoc = parse(small)
    assert list(sdoc.modules) == ["net"] and "losses" not in sdoc.modules["net"].components
    assert "highlight: pg" in small


def test_no_highlight_option():
    res = importer.convert(SPEC, levels=("default",), highlight=False)
    assert "highlight:" not in res["default"]


def test_looks_like_spec():
    assert importer.looks_like_spec(SPEC)
    assert not importer.looks_like_spec((ROOT / "examples" / "01_hybrid_vit.txt").read_text(encoding="utf-8"))


def test_note_lines_and_math_spacing():
    doc = _lint_ok('## DIAGRAM\ntitle: t\n## MODULE m: M\ncomponents:\n  - a: Conv 3->8 [note="BN \\\\ ReLU"]\n'
                   'flow:\n  in -> a -> out\n')
    fig = build(doc, Settings.from_dict({"mode": "module"}), "").figures[1]
    node = next(n for n in fig.nodes if n.id == "a")
    assert node.caption == ["BN", "ReLU"]
    runs = label_runs("Label map $\\hat{y}$ here", 10)
    assert runs[0].text == "Label map " and runs[-1].text == " here"   # spaces around maths survive
    assert label_runs("$a$", 10)[0].text == "a"


@pytest.mark.skipif(not (ROOT / "prompt" / "PISF.txt").exists(), reason="sample spec not present")
def test_pisf_sample_converts_clean():
    res = importer.convert((ROOT / "prompt" / "PISF.txt").read_text(encoding="utf-8-sig"), source_name="PISF.txt")
    for lv in importer.LEVELS:
        assert not res["lint"][lv], (lv, res["lint"][lv])
    doc = parse(res["default"])
    assert {"pisf4", "pisf2", "losses"} <= set(doc.modules)
    n_comp = sum(len(m.components) for m in doc.modules.values())
    assert n_comp >= 70            # every fmap / conv / block of the spec plus the arrow-label layers
    assert "highlight: pisf4, pisf2" in res["default"]
