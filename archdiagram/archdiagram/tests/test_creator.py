"""Creator agent (M2) with a fake LLM: schemas, guards, fallback, pipeline events.
No Ollama needed; the live models are measured by bench/creator_bench.py."""
from pathlib import Path

import pytest
from pydantic import ValidationError

from archdiag import creator as cr
from archdiag import llm
from archdiag.builder import build
from archdiag.parser import parse
from archdiag.pipeline import generate
from archdiag.shapes import SHAPES
from archdiag.styles import Settings
from archdiag.validate import structural_check

EX = Path(__file__).parent.parent / "examples"
VIT = (EX / "01_hybrid_vit.txt").read_text(encoding="utf-8")
UP = {"available": True, "models": ["fake:1"], "version": "test"}


def fake_chat(plan=None, enrich=None, fail=()):
    """enrich: {module_id: {component_id: {shape, label}}}; missing components echo the rule."""
    calls = []

    def chat(model, system, user, schema):
        calls.append(schema.__name__)
        if schema.__name__ == "Plan":
            if "plan" in fail:
                raise llm.LLMError("boom")
            mods = [f.alias for f in schema.model_fields["summary"].annotation.model_fields.values()]
            return schema.model_validate(plan or {"style": "3d", "summary": {m: [] for m in mods}}), {"ms": 1}
        mid = schema.__name__[len("Enrich_"):]
        if mid in fail:
            raise llm.LLMError("boom")
        data = {}
        for alias, f in schema.model_fields.items():
            cid = f.alias
            data[cid] = (enrich or {}).get(mid, {}).get(cid) or {"shape": "block", "label": ""}
        return schema.model_validate(data), {"ms": 1}
    chat.calls = calls
    return chat


def run(text, chat, status=UP):
    cr.clear_cache()
    doc = parse(text, set(SHAPES))
    c = cr.Creator(model="fake:1", chat=chat, status=lambda: status)
    events = list(c.run(doc))
    return doc, c, events


# --------------------------------------------------------------- schemas --

def test_enrich_schema_only_allows_real_ids_and_shortlisted_shapes():
    doc = parse(VIT, set(SHAPES))
    mod = doc.modules["enc"]
    shapes = cr.shortlist(doc, mod)
    assert len(shapes) <= cr.SHORTLIST_N and set(shapes) <= set(SHAPES)
    assert shapes[:2] == ["norm", "multi-head-attention"]          # rule / explicit guesses come first
    sch = cr.enrich_schema(mod, shapes)
    js = sch.model_json_schema()
    assert set(js["properties"]) == set(mod.components)              # every component, nothing else
    ok = {cid: {"shape": "norm", "label": "x"} for cid in mod.components}
    sch.model_validate(ok)
    with pytest.raises(ValidationError):
        sch.model_validate({**ok, "ln1": {"shape": "not-a-shape", "label": "x"}})
    with pytest.raises(ValidationError):
        sch.model_validate({k: v for k, v in ok.items() if k != "ffn"})


def test_plan_schema_uses_module_ids_and_component_ids():
    doc = parse(VIT, set(SHAPES))
    sch = cr.plan_schema(doc)
    sch.model_validate({"style": "flat", "summary": {"cnn": ["c1"], "tok": [], "enc": ["mha"], "head": ["fc"]}})
    with pytest.raises(ValidationError):
        sch.model_validate({"style": "flat", "summary": {"cnn": ["mha"], "tok": [], "enc": [], "head": []}})


# ---------------------------------------------------------------- guards --

@pytest.mark.parametrize("orig,new,ok", [
    ("Flatten + Linear", "Flatten", False),               # drops a layer
    ("Positional Encoding", "Pos. Encoding", True),
    ("Multi-Head Attention", "MHA", False),               # bare acronym
    ("Multi-Head Attention", "Multi-Head Attention Block", False),
    ("Global Average Pooling", "Global Avg Pooling", False),   # not a prefix
    ("Conv2D", "Convolutional", False),                   # already short / longer
    ("Linear Embedding Layer", "Linear Embed", False),    # drops "Layer"
    ("Patch Partition Window", "Patch Part. Window", True),
    ("Score Linear Projection", "Score Linear 2", False),  # adds a number
])
def test_accept_label(orig, new, ok):
    assert cr.accept_label(orig, new)[0] is ok


def test_accept_shape_rules():
    doc = parse(VIT, set(SHAPES))
    enc, tok = doc.modules["enc"], doc.modules["tok"]
    assert not cr.accept_shape(enc.components["mha"], "attention")[0]          # explicit [shape=] wins
    assert cr.accept_shape(enc.components["ffn"], "dense-neurons")[0]          # same category refines
    assert not cr.accept_shape(enc.components["ffn"], "conv")[0]               # category jump rejected
    blocky = parse("## DIAGRAM\ntitle: t\n## MODULE m: M\ncomponents:\n  - q: Quux Mixer\nflow:\n  in -> q -> out\n")
    assert cr.accept_shape(blocky.modules["m"].components["q"], "attention")[0]  # rule had no match


# ---------------------------------------------------------------- runner --

def test_fallback_when_ollama_is_down():
    chat = fake_chat()
    doc, c, events = run(VIT, chat, status={"available": False, "models": [], "error": "down"})
    assert events[-1]["status"] == "fallback" and chat.calls == []
    assert all(not x["applied"] for x in c.log)


def test_fallback_when_no_model_installed():
    doc, c, events = run(VIT, fake_chat(), status={"available": True, "models": []})
    assert events[-1]["status"] == "fallback" and "ollama pull" in events[-1]["note"]


def test_creator_applies_guarded_choices_and_logs_everything():
    chat = fake_chat(
        plan={"style": "flat", "summary": {"cnn": ["c1", "c2"], "tok": ["flat"], "enc": ["ln1"], "head": ["fc"]}},
        enrich={"enc": {"ffn": {"shape": "dense-neurons", "label": "Feed-Forward"},
                        "mha": {"shape": "attention", "label": "MHA"}},
                "tok": {"flat": {"shape": "conv", "label": "Flatten"},
                        "pos": {"shape": "positional-encoding", "label": "Pos. Encoding"}}})
    doc, c, events = run(VIT, chat)
    steps = [e["step"] for e in events if e["type"] == "step" and e["status"] == "done"]
    assert steps == ["plan", "module:cnn", "module:tok", "module:enc", "module:head"]
    assert chat.calls == ["Plan", "Enrich_cnn", "Enrich_tok", "Enrich_enc", "Enrich_head"]
    enc, tok = doc.modules["enc"], doc.modules["tok"]
    assert enc.components["ffn"].attrs["shape"] == "dense-neurons"           # refined, same category
    assert enc.components["mha"].attrs["shape"] == "multi-head-attention"    # explicit kept
    assert tok.components["flat"].attrs.get("shape") != "conv"               # category jump rejected
    assert tok.components["flat"].type == "Flatten + Linear"                 # label that drops a layer rejected
    assert enc.components["mha"].type == "Multi-Head Attention"              # acronym rejected
    assert doc.modules["enc"].keep == ["mha", "ffn"]                         # prompt's keep_in_summary wins
    assert doc.modules["cnn"].keep == ["c1", "c2"]
    assert any(x["field"] == "style" and not x["applied"] for x in c.log)    # prompt sets style_hint
    assert "_creator_style" not in doc.meta
    assert events[-1]["type"] == "creator" and events[-1]["applied"] == len([x for x in c.log if x["applied"]])


def test_creator_never_sets_emphasis():
    """User decision: highlights come only from the prompt's `highlight:` line."""
    text = VIT.replace("highlight: enc\n", "")
    doc, c, _ = run(text, fake_chat())
    choice = cr.enrich_schema(doc.modules["enc"], ["norm"]).model_fields["c0"].annotation
    assert set(choice.model_fields) == {"shape", "label"}
    assert not any(x["field"] == "emphasis" for x in c.log)
    d = build(doc, Settings(mode="module"), text)
    assert not any(n.highlight for f in d.figures for n in f.nodes)


def _component_d3(d):
    return {n.d3 for f in d.figures for n in f.nodes if n.kind == "component"}


@pytest.mark.parametrize("ui_style", ["prompt", "3d", "flat"])
def test_2d_3d_follows_tensor_dims_not_the_llm(ui_style):
    """User decision 2026-11-20: 3D only for C×D×H×W volumes; the Creator's style is logged, never applied."""
    text = VIT.replace("style_hint: auto\n", "")
    assert "style_hint" not in text
    plan = {"style": "3d", "summary": {"cnn": [], "tok": [], "enc": [], "head": []}}
    doc, c, _ = run(text, fake_chat(plan=plan))
    assert any(x["field"] == "style" and not x["applied"] for x in c.log)
    d = build(doc, Settings(mode="module", style=ui_style), text)
    if ui_style == "prompt":       # VIT has only 2D maps (H×W×C) -> everything flat
        assert _component_d3(d) == {False}
    else:                          # the UI setting still forces all
        assert _component_d3(d) == {ui_style == "3d"}
    forced = VIT.replace("style_hint: auto", "style_hint: 3d")
    assert _component_d3(build(parse(forced, set(SHAPES)), Settings(mode="module"), forced)) == {True}


def test_failed_module_call_falls_back_and_diagram_is_complete():
    doc, c, events = run(VIT, fake_chat(fail=("enc",)))
    st = {e["step"]: e["status"] for e in events if e["type"] == "step"}
    assert st["module:enc"] == "fallback" and st["module:head"] == "done"
    for mode in ("module", "allinone"):
        d = build(doc, Settings(mode=mode), VIT)
        assert structural_check(doc, d)["fidelity"] == 100.0


@pytest.mark.parametrize("path", sorted(EX.glob("*.txt")), ids=lambda p: p.stem)
def test_creator_never_changes_ids_or_fidelity(path):
    """Even a model that answers `block` + junk labels for everything keeps every element."""
    text = path.read_text(encoding="utf-8")
    doc, c, _ = run(text, fake_chat())
    base = build(parse(text, set(SHAPES)), Settings(mode="module"), text)
    d = build(doc, Settings(mode="module"), text)
    assert [[n.id for n in f.nodes] for f in d.figures] == [[n.id for n in f.nodes] for f in base.figures]
    assert structural_check(doc, d)["fidelity"] == 100.0


def test_pipeline_streams_creator_steps_and_off_switch():
    chat = fake_chat()
    cr.clear_cache()
    c = cr.Creator(model="fake:1", chat=chat, status=lambda: UP)
    evs = list(generate(VIT, {"mode": "module", "validator": "off"}, creator=c))
    order = [e["step"] for e in evs if e["type"] == "step" and e["status"] != "running"]
    assert order[:3] == ["parse", "plan", "module:cnn"] and order.index("layout") > order.index("module:head")
    result = next(e for e in evs if e["type"] == "result")
    assert result["ir"].creator["model"] == "fake:1"
    evs = list(generate(VIT, {"mode": "module", "creator": "off", "validator": "off"}))
    assert any(e["type"] == "step" and e["step"] == "plan" and e["status"] == "off" for e in evs)


def test_cache_makes_rerender_instant():
    chat = fake_chat()
    cr.clear_cache()
    for _ in range(2):
        c = cr.Creator(model="fake:1", chat=chat, status=lambda: UP)
        list(c.run(parse(VIT, set(SHAPES))))
    assert len(chat.calls) == 5


# ------------------------------------------------------------------- llm --

def test_host_and_model_pick(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11434")
    assert llm.host() == "http://127.0.0.1:11434"
    monkeypatch.setenv("OLLAMA_HOST", "")
    assert llm.host() == "http://127.0.0.1:11434"
    assert llm.pick_model("x:1", ["x:1", llm.DEFAULT_MODEL]) == "x:1"
    assert llm.pick_model("missing", [llm.DEFAULT_MODEL]) == llm.DEFAULT_MODEL
    assert llm.pick_model(None, ["llama3.1:8b"]) == "llama3.1:8b"
    assert llm.pick_model(None, ["other:1"]) is None
