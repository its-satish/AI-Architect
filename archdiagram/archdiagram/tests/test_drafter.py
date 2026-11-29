"""From code (M2): exact torch.fx drafts, LLM draft + lint retry, cross-check, naming. No Ollama needed."""
from pathlib import Path

import pytest

from archdiag import drafter
from archdiag.builder import build
from archdiag.fxdraft import _camel, draft_exact
from archdiag.parser import parse
from archdiag.shapes import SHAPES
from archdiag.styles import Settings
from archdiag.validate import structural_check

pytest.importorskip("torch")

SAMPLES = Path(__file__).parent / "code_samples"
UP = {"available": True, "models": ["fake:1"], "version": "test"}


def code(name):
    return (SAMPLES / f"{name}.py").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def exact():
    shapes = {"resnet_small": "1x3x32x32", "tiny_vit": "1x3x32x32", "lstm_tagger": ""}
    return {k: draft_exact(code(k), v) for k, v in shapes.items()}


@pytest.mark.parametrize("name", ["resnet_small", "tiny_vit", "lstm_tagger"])
def test_exact_draft_lints_clean_and_builds_at_full_fidelity(exact, name):
    r = exact[name]
    assert r["ok"], r.get("error")
    doc = parse(r["prompt"], set(SHAPES))
    assert doc.ok and not doc.issues, [i.message for i in doc.issues]
    for mode in ("module", "allinone"):
        d = build(doc, Settings(mode=mode), r["prompt"])
        rep = structural_check(doc, d)
        assert rep["fidelity"] == 100.0 and rep["errors"] == 0, rep["issues"]


def test_repeats_skips_and_dims(exact):
    doc = parse(exact["resnet_small"]["prompt"])
    blocks = doc.modules["blocks"]
    assert blocks.repeat == 3 and len(blocks.components) == 6           # 3 identical blocks folded into one
    assert any(e.style == "skip" and e.src == "in" and e.dst.startswith("op:add") for e in blocks.edges)
    assert doc.modules["stem"].components["stem"].text.startswith("Conv2D 3->32 k3 s2")
    assert doc.modules["stem"].components["stem"].attrs["dims"] == "16x16x32"
    vit = parse(exact["tiny_vit"]["prompt"])
    assert vit.modules["encoder"].repeat == 4
    assert sum(1 for e in vit.modules["encoder"].edges if e.style == "skip") == 2
    assert "Multi-Head Attention h=4" in [c.text for c in vit.modules["encoder"].components.values()]


def test_model_variable_and_bilstm(exact):
    doc = parse(exact["lstm_tagger"]["prompt"])
    texts = [c.text for m in doc.modules.values() for c in m.components.values()]
    assert "BiLSTM 128->256" in texts and "Dropout p=0.3" in texts


def test_bad_code_reports_error_instead_of_crashing():
    r = draft_exact("import torch.nn as nn\nclass A(nn.Module):\n    def __init__(self, n):\n        super().__init__()\n")
    assert not r["ok"] and "model = A(" in r["error"]
    assert not draft_exact("this is not python")["ok"]


def test_camel_names():
    assert _camel("SmallResNet") == "Small ResNet" and _camel("TinyViT") == "Tiny ViT"
    assert _camel("SEBlock") == "SE Block" and _camel("PatchEmbed") == "Patch Embed"


# ------------------------------------------------------------ orchestration --

def fake_text(replies):
    calls = []

    def chat(model, system, user, history=None):
        calls.append(history)
        return replies[min(len(calls) - 1, len(replies) - 1)], {"ms": 1}
    chat.calls = calls
    return chat


def fake_json(title="Tiny classifier", names=None):
    def chat_json(model, system, user, schema):
        mods = schema.model_fields["modules"].annotation.model_fields
        data = {"title": title, "modules": {f.alias: {"name": (names or {}).get(f.alias, f.alias.title()),
                                                      "purpose": "does a thing"} for f in mods.values()}}
        return schema.model_validate(data), {"ms": 1}
    return chat_json


def test_llm_draft_retry_crosscheck_and_naming(exact):
    good = exact["tiny_vit"]["prompt"]
    broken = "Here you go:\n```\n" + good.replace("-> ln1", "-> lnX") + "```"
    fewer = good.replace("  - ln2: LayerNorm [dims=16x64]\n", "").replace("op:add#add_1 -> ln2\n  ln2 -> mlp_0",
                                                                          "op:add#add_1 -> mlp_0")
    chat = fake_text([broken, fewer])
    evs = list(drafter.draft(code("tiny_vit"), "1x3x32x32", "fake:1", chat=chat, status=lambda: UP,
                             chat_json=fake_json(names={"encoder": "Transformer Block"})))
    out = evs[-1]
    assert out["llm_retry"] and len(chat.calls) == 2 and chat.calls[1]        # one lint-fix round
    assert not [i for i in out["llm_lint"] if i["severity"] == "error"]
    assert out["diffs"] == ["normalisation layers: code has 9, LLM draft has 5"]
    assert out["recommended"] == "exact"
    assert "## MODULE encoder: Transformer Block" in out["exact"] and "purpose: does a thing" in out["exact"]
    assert "title: Tiny classifier" in out["exact"]
    assert parse(out["exact"], set(SHAPES)).ok


def test_agreeing_llm_draft_is_recommended(exact):
    good = exact["tiny_vit"]["prompt"]
    out = list(drafter.draft(code("tiny_vit"), "1x3x32x32", "fake:1", chat=fake_text([good]), status=lambda: UP,
                             chat_json=fake_json()))[-1]
    assert out["diffs"] == [] and out["recommended"] == "llm"


def test_no_ollama_and_non_pytorch():
    down = {"available": False, "models": [], "error": "Ollama is not running"}
    out = list(drafter.draft(code("resnet_small"), "", status=lambda: down))[-1]
    assert out["exact"] and out["recommended"] == "exact" and "not running" in out["llm_error"]
    out = list(drafter.draft("def f(x):\n    return x\n", "", status=lambda: down))[-1]
    assert not out["exact"] and "not PyTorch" in out["exact_error"] and out["recommended"] == ""


def test_independent_draft_can_be_switched_off(exact):
    chat = fake_text(["never"])
    out = list(drafter.draft(code("resnet_small"), "", "fake:1", chat=chat, status=lambda: UP, chat_json=fake_json(),
                             independent=False))[-1]
    assert chat.calls == [] and out["recommended"] == "exact" and out["polish"]


def test_clean_reply_cuts_restart():
    assert drafter.clean_reply("blah\n## DIAGRAM\ntitle: a\n## DIAGRAM\ntitle: b") == "## DIAGRAM\ntitle: a\n"
