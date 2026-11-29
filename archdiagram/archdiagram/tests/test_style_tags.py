"""2D/3D by tensor dims and M1, M2, ... module numbers (user requests 2026-11-20)."""
from archdiag.builder import build
from archdiag.parser import parse
from archdiag.render import figure_svg
from archdiag.shapes import SHAPES
from archdiag.styles import Settings

PROMPT = """## DIAGRAM
title: Tags
## INPUTS
- vol: CT volume [shape=tensor] [dims=1x64x64x64]
- img: Slice [shape=image] [dims=3x64x64]
## MODULE enc: Volume encoder
components:
  - c1: Conv3D 1->16 [dims=16x32x32x32]
  - c2: Conv2D 3->16 [dims=16x32x32]
  - n1: BatchNorm
flow:
  in -> c1 -> n1 -> out
  in -> c2 -> n1
## MODULE dec: Decoder
components:
  - d1: Linear 16->2
flow:
  in -> d1 -> out
## CONNECTIONS
- vol -> enc.in
- img -> enc.c2
- enc.out -> dec.in
- enc.n1 -> dec.d1 [label="skip"]
- dec.out -> y
## OUTPUTS
- y: Label
"""


def _doc():
    doc = parse(PROMPT, set(SHAPES))
    assert not doc.errors, [i.to_dict() for i in doc.errors]
    return doc


def test_only_volumes_are_3d():
    ir = build(_doc(), Settings(mode="module"), PROMPT)
    d3 = {n.id: n.d3 for f in ir.figures for n in f.nodes if n.kind in ("component", "input")}
    assert d3["c1"] and not d3["c2"] and not d3["n1"] and not d3["d1"]     # C×D×H×W only
    ov = ir.figures[0]
    assert d3.get("vol", ov.node("vol").d3) and not ov.node("img").d3
    assert not any(n.d3 for n in ov.nodes if n.kind == "module")             # module boxes flat
    forced = build(_doc(), Settings(mode="module", style="3d"), PROMPT)
    assert all(n.d3 for f in forced.figures for n in f.nodes if n.kind == "component")


def test_module_numbers():
    s = Settings(mode="module")
    ir = build(_doc(), s, PROMPT)
    ov, enc, dec = ir.figures
    assert [ov.node(m).tag for m in ("enc", "dec")] == ["M1", "M2"]
    assert enc.groups[0].tag == "M1" and dec.title == "M2 · Decoder"
    titles = [n.title for n in dec.nodes if n.kind == "port"]
    assert sorted(titles) == ["Label", "M1", "M1"]     # only the number; one box per inner box (in, and d1)
    assert not any("Volume encoder" in t for t in titles)
    assert ">M1<" in figure_svg(ov, s) and ">M2<" in figure_svg(dec, s)
    g = dec.groups[0]
    assert g.w >= 40
    one = build(_doc(), Settings(mode="allinone"), PROMPT).figures[0]
    assert not any(n.tag for n in one.nodes) and not any(gp.tag for gp in one.groups)
