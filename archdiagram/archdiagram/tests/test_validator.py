"""Validator agent (M3): colour layer, abbreviation legend, auto-fix log, guarded LLM layers. No Ollama needed."""
from pathlib import Path

import pytest

from archdiag import validator as v
from archdiag.builder import build
from archdiag.parser import parse
from archdiag.pipeline import generate
from archdiag.shapes import SHAPES
from archdiag.styles import PALETTES, Settings

EX = Path(__file__).parent.parent / "examples"
VIT = (EX / "01_hybrid_vit.txt").read_text(encoding="utf-8")
UP = {"available": True, "models": ["qwen2.5-coder:7b", "qwen2.5vl:3b"], "version": "test"}


def built(text=VIT, **kw):
    doc = parse(text, set(SHAPES))
    return doc, build(doc, Settings(**kw), text)


# ----------------------------------------------------------------- colour --

def test_cvd_simulation_collapses_red_green_but_not_for_normal_vision():
    red, green = (0.8, 0.2, 0.2), (0.35, 0.55, 0.2)
    assert v.delta_e(red, green) > 30
    assert v.delta_e(v.simulate("#CC3333", "deutan"), v.simulate("#598C33", "deutan")) < 15
    assert v.delta_e(v.simulate("#FFFFFF", "protan"), (1, 1, 1)) < 1          # white stays white


def test_contrast_and_colour_checks_on_every_palette():
    for pal in PALETTES:
        doc, d = built(mode="allinone", palette=pal)
        issues = [i for f in d.figures for i in v.colour_issues(f, Settings(mode="allinone", palette=pal))]
        assert not [i for i in issues if i["rule"] == "contrast"], pal      # all palettes keep dark text readable
        assert all(i["severity"] in ("info", "error") for i in issues)


def test_bad_palette_contrast_is_an_error(monkeypatch):
    monkeypatch.setitem(PALETTES, "dark-test", {"name": "Dark", "kind": "multi", "fills": ["#202020", "#303030"],
                                                "stroke": None, "accent": "#B91C1C"})
    doc, d = built(mode="allinone", palette="dark-test")
    rep = v.full_report(doc, d)
    assert rep["errors"] > 0 and any(i["rule"] == "contrast" for i in rep["issues"])


# ---------------------------------------------------------- abbreviations --

def test_abbreviations_go_into_the_legend_or_are_flagged():
    text = VIT.replace("Multi-Head Attention", "MHA").replace("Feed-Forward", "FFN")
    _, d = built(text, mode="module", legend="yes")
    enc = next(f for f in d.figures if f.id == "module-enc")
    assert {(li.key, li.text) for li in enc.legend if li.kind == "abbr"} >= {("MHA", "Multi-Head Attention"),
                                                                            ("FFN", "Feed-Forward Network")}
    assert not v.abbreviation_issues(enc)
    _, d2 = built(text, mode="module", legend="no")
    enc2 = next(f for f in d2.figures if f.id == "module-enc")
    msg = v.abbreviation_issues(enc2)[0]["message"]
    assert "MHA" in msg and "FFN" in msg
    assert v.abbreviations_in("LSTM 64->128 ReLU") == []                  # common names need no legend


def test_abbreviation_legend_renders_inside_the_figure():
    text = VIT.replace("Multi-Head Attention", "MHA")
    doc, d = built(text, mode="module", legend="yes")
    rep = v.full_report(doc, d)
    assert rep["errors"] == 0 and rep["fidelity"] == 100.0
    enc = next(f for f in d.figures if f.id == "module-enc")
    lx, ly, lw, lh = enc.legend_box
    assert lx >= 0 and lx + lw <= enc.width + 0.5 and ly + lh <= enc.height + 0.5


# ---------------------------------------------------------------- auto-fix --

def test_autofix_is_bounded_and_logged(monkeypatch):
    doc = parse(VIT, set(SHAPES))
    calls = []
    real = v.full_report

    def fake_report(doc_, d_):
        rep = real(doc_, d_)
        s = Settings.from_dict(d_.settings)
        calls.append(s.wrap)
        if s.wrap == "snake":                      # pretend snake wrapping produced an overlap
            rep["issues"].append({"rule": "overlap", "severity": "error", "element": "x", "message": "fake"})
            rep["errors"] += 1
        return rep
    monkeypatch.setattr(v, "full_report", fake_report)
    d, rep = v.build_checked(doc, Settings(mode="module", wrap="snake"), VIT)
    assert Settings.from_dict(d.settings).wrap == "z"
    assert rep["fixes"][0]["applied"] and rep["fixes"][0]["change"] == "row wrapping: snake → z"
    assert len(rep["fixes"]) <= v.MAX_FIX_ROUNDS and rep["errors"] == 0


def test_no_fix_rounds_when_clean():
    doc = parse(VIT, set(SHAPES))
    _, rep = v.build_checked(doc, Settings(mode="module"), VIT)
    assert rep["fixes"] == []


# ----------------------------------------------------------- LLM layers --

def fake_json(semantic=(), vision=()):
    def chat_json(model, system, user, schema, **kw):
        if schema.__name__ == "Review":
            return schema.model_validate({"issues": list(semantic)}), {"ms": 1}
        assert kw.get("images")
        return schema.model_validate({"issues": list(vision)}), {"ms": 1}
    return chat_json


def test_semantic_guard_drops_same_category_suggestions():
    doc, d = built(mode="module")
    sem = [{"element": "cnn.c1", "better_shape": "conv", "problem": "should be a conv slab"},      # same → dropped
           {"element": "enc.ffn", "better_shape": "lstm", "problem": "this is recurrent"}]          # other cat → kept
    out = v.semantic_review(doc, d, "m", fake_json(semantic=sem))
    assert [i["element"] for i in out] == ["enc.ffn"] and "[shape=lstm]" in out[0]["message"]


def test_semantic_review_only_sees_drawn_components():
    doc, d = built(mode="allinone")
    user, ids = v.semantic_user(doc, d)
    assert "cnn.b1" not in ids and "cnn.c1" in ids                       # collapsed layers are not reviewed
    with pytest.raises(Exception):
        v.semantic_schema(ids, ["conv"]).model_validate({"issues": [{"element": "cnn.b1", "better_shape": "conv",
                                                                     "problem": "x"}]})


def test_vision_guard_needs_a_real_label():
    doc, d = built(mode="allinone")
    vis = [{"label": "Patch Tokenizer", "problem": "title touches the frame"},
           {"label": "Some text", "problem": "generic complaint"}]
    out = v.vision_review(d, "vl", fake_json(vision=vis))
    assert len(out) == 1 and "Patch Tokenizer" in out[0]["message"]


def test_review_events_and_vision_opt_in():
    doc, d = built(mode="module")
    evs = list(v.review(doc, d, Settings(), status=lambda: UP, chat_json=fake_json()))
    assert evs[-1]["type"] == "review" and evs[-1]["vision_model"] is None   # vision is off by default
    evs = list(v.review(doc, d, Settings(vision="on"), status=lambda: UP, chat_json=fake_json()))
    assert evs[-1]["vision_model"] == "qwen2.5vl:3b"
    down = {"available": False, "models": [], "error": "not running"}
    evs = list(v.review(doc, d, Settings(), status=lambda: down))
    assert evs[0]["status"] == "fallback" and evs[-1]["issues"] == []


def test_pipeline_streams_review_after_result():
    def reviewer(doc, d, s):
        yield {"type": "step", "step": "review", "status": "done"}
        yield {"type": "review", "issues": []}
    evs = list(generate(VIT, {"mode": "module", "creator": "off"}, reviewer=reviewer))
    kinds = [e["type"] for e in evs]
    assert kinds.index("result") < kinds.index("review")
    rep = next(e for e in evs if e["type"] == "report")["report"]
    assert rep["fidelity"] == 100.0 and "fixes" in rep
