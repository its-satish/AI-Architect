"""Validator agent (M3).

Layers (A and B live in validate.py):
  C  colour (code, blocking for contrast): text contrast on every fill (WCAG
     >= 4.5:1), fills that collapse in black-and-white print, and fills that
     collapse for protan / deutan / tritan viewers (Machado et al. 2009
     simulation, CIE76 colour difference);
     abbreviations on boxes that the figure does not explain;
  D  semantic (local LLM, advisory): does the drawing say what the prompt says?
  E  vision (local vision model, advisory, OFF by default): a rendered preview
     is looked at for overlapping / cut-off / unreadable labels; notes must
     quote a label that exists in the figure. Measured 2026-11-18 with
     qwen2.5vl:3b: 6 of 6 notes on two clean figures were false, so it is
     opt-in (Settings.vision = "on"); layer B already checks overlaps exactly.
Auto-fix: geometry errors (overlaps, arrows through boxes, out of canvas,
layout warnings) are retried with other layout settings, at most 3 rounds;
every attempt is logged in the report (user decision: silent, <= 3, logged).
The LLM layers never change the figure; they only add advisory notes.
"""
from __future__ import annotations

import base64
import re
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from . import llm
from .builder import build
from .ir import DiagramIR, Figure
from .parser import Doc
from .styles import PALETTES, TEXT_COLOR, Settings, _hex_to_rgb, contrast, paint_for
from .validate import structural_check

MAX_FIX_ROUNDS = 3
MIN_CONTRAST = 4.5
CVD_SAME = 6.0        # ΔE below this = hard to tell apart
NORMAL_DIFFERENT = 10.0
GRAY_SAME = 4.0       # ΔL* below this = same grey in print
VISION_MODELS = ["qwen2.5vl:3b", "qwen2.5vl:7b", "llava:7b", "gemma3:4b"]

# Abbreviations explained in the legend (inside the figure; user decision)
ABBREVIATIONS = {
    "MHA": "Multi-Head Attention", "MSA": "Multi-Head Self-Attention", "W-MSA": "Window MSA",
    "SW-MSA": "Shifted-Window MSA", "FFN": "Feed-Forward Network", "MLP": "Multi-Layer Perceptron",
    "GAP": "Global Average Pooling", "GMP": "Global Max Pooling", "BN": "Batch Normalization",
    "LN": "Layer Normalization", "GN": "Group Normalization", "FC": "Fully Connected", "SE": "Squeeze-and-Excitation",
    "CBAM": "Conv. Block Attention Module", "ASPP": "Atrous Spatial Pyramid Pooling", "FPN": "Feature Pyramid Network",
    "RPN": "Region Proposal Network", "RoI": "Region of Interest", "GCN": "Graph Convolutional Network",
    "GAT": "Graph Attention Network", "GNN": "Graph Neural Network", "SSM": "State-Space Model",
    "STFT": "Short-Time Fourier Transform", "DWConv": "Depthwise Convolution", "PE": "Positional Encoding",
    "CLS": "Class token", "QKV": "Query / Key / Value", "ViT": "Vision Transformer", "CNN": "Convolutional Neural Network",
    "RNN": "Recurrent Neural Network", "GRU": "Gated Recurrent Unit", "VAE": "Variational Autoencoder",
    "GAN": "Generative Adversarial Network", "LLM": "Large Language Model", "RAG": "Retrieval-Augmented Generation",
    "BiLSTM": "Bidirectional LSTM", "MoE": "Mixture of Experts", "NMS": "Non-Maximum Suppression",
    "PatchMerge": "Patch Merging", "DCN": "Deformable Convolution", "TCN": "Temporal Convolutional Network",
}
# well-known enough to need no expansion in a deep-learning paper
COMMON = {"LSTM", "ReLU", "GELU", "SiLU", "Conv", "Conv1D", "Conv2D", "Conv3D", "MaxPool", "AvgPool", "Softmax",
          "Sigmoid", "Tanh", "LayerNorm", "BatchNorm", "Dropout", "Linear", "Embedding", "LLM"}
_ABBR_RE = re.compile(r"(?<![\w-])(" + "|".join(sorted(map(re.escape, ABBREVIATIONS), key=len, reverse=True)) + r")(?![\w-])")


def abbreviations_in(text: str) -> list[str]:
    return list(dict.fromkeys(_ABBR_RE.findall(text or "")))


# ------------------------------------------------------------ colour --

def _lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _unlin(c):
    c = max(0.0, min(1.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


CVD = {  # Machado, Oliveira & Fernandes 2009, severity 1.0, linear RGB
    "protan": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216), (-0.003882, -0.048116, 1.051998)),
    "deutan": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413), (-0.011820, 0.042940, 0.968881)),
    "tritan": ((1.255528, -0.076749, -0.178779), (-0.078411, 0.930809, 0.147602), (0.004733, 0.691367, 0.303900)),
}


CVD_NAMES = {"protan": "protanopia (red-blind)", "deutan": "deuteranopia (green-blind)",
             "tritan": "tritanopia (blue-blind)"}


def simulate(hex_color: str, kind: str) -> tuple[float, float, float]:
    r, g, b = (_lin(c) for c in _hex_to_rgb(hex_color))
    m = CVD[kind]
    return tuple(_unlin(m[i][0] * r + m[i][1] * g + m[i][2] * b) for i in range(3))  # type: ignore


def lab(rgb) -> tuple[float, float, float]:
    r, g, b = (_lin(c) for c in rgb)
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t):
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def delta_e(a, b) -> float:
    la, lb = lab(a), lab(b)
    return sum((p - q) ** 2 for p, q in zip(la, lb)) ** 0.5


def colour_issues(f: Figure, s: Settings) -> list[dict]:
    out = []
    used: dict[int, set] = {}
    for n in f.nodes:
        if n.kind not in ("component", "input", "output", "module"):
            continue
        fill = paint_for(s.palette, n.color).fill
        used.setdefault(n.color, set()).add(n.cat)
        ratio = contrast(fill, TEXT_COLOR)
        if ratio < MIN_CONTRAST:
            out.append({"rule": "contrast", "severity": "error", "figure": f.id, "element": n.id,
                        "message": f"text on `{n.id}` has contrast {ratio:.1f}:1 (needs {MIN_CONTRAST}:1)"})
    if s.color_by == "single" or len(used) < 2:
        return out
    idx = sorted(used)
    gray, cvd = [], {}
    for i, a in enumerate(idx):
        for b in idx[i + 1:]:
            fa, fb = paint_for(s.palette, a).fill, paint_for(s.palette, b).fill
            if fa == fb:
                continue
            ra, rb = _hex_to_rgb(fa), _hex_to_rgb(fb)
            if delta_e(ra, rb) < NORMAL_DIFFERENT:
                continue
            what = f"{'/'.join(sorted(used[a]))} vs {'/'.join(sorted(used[b]))}"
            if abs(lab(ra)[0] - lab(rb)[0]) < GRAY_SAME:
                gray.append(what)
            for kind in CVD:
                if delta_e(simulate(fa, kind), simulate(fb, kind)) < CVD_SAME:
                    cvd.setdefault(kind, []).append(what)
    pal = PALETTES.get(s.palette, {}).get("name", s.palette)
    if gray:
        out.append({"rule": "grayscale", "severity": "info", "figure": f.id, "element": "",
                    "message": f"in black-and-white print these colours look the same ({pal}): " + "; ".join(gray[:4])
                               + ". Shapes still differ; for B/W papers use colour by = single or a single-hue palette"})
    for kind, pairs in cvd.items():
        out.append({"rule": f"colour-blind-{kind}", "severity": "info", "figure": f.id, "element": "",
                    "message": f"{CVD_NAMES[kind]}: hard to tell apart ({pal}): " + "; ".join(pairs[:4])
                               + ". Okabe-Ito Soft or Tol palettes are safer"})
    return out


def abbreviation_issues(f: Figure) -> list[dict]:
    explained = {li.key for li in f.legend if li.kind == "abbr"}
    found = []
    for n in f.nodes:
        for a in abbreviations_in(f"{n.title} {n.sub}"):
            if a not in explained and a not in COMMON and a not in found:
                found.append(a)
    if not found:
        return []
    return [{"rule": "abbreviation", "severity": "warning", "figure": f.id, "element": "",
             "message": "abbreviations not explained in the figure: " + ", ".join(found) + " (turn the legend on)"}]


# ----------------------------------------------------------- full check --

FIXABLE = {"overlap", "edge-through-box", "out-of-canvas", "layout"}


def full_report(doc: Doc, d: DiagramIR) -> dict:
    s = Settings.from_dict(d.settings)
    rep = structural_check(doc, d)
    extra = []
    for f in d.figures:
        extra += colour_issues(f, s) + abbreviation_issues(f)
    rep["issues"] += extra
    rep["errors"] += sum(1 for i in extra if i["severity"] == "error")
    rep["warnings"] += sum(1 for i in extra if i["severity"] == "warning")
    return rep


def _score(rep: dict) -> tuple[int, int]:
    fix = [i for i in rep["issues"] if i["rule"] in FIXABLE]
    return (sum(1 for i in fix if i["severity"] == "error"), sum(1 for i in fix if i["severity"] == "warning"))


def _ladder(s: Settings) -> list[tuple[str, object, str]]:
    steps = [("wrap", "z" if s.wrap == "snake" else "snake", "row wrapping")]
    if s.preset in ("ieee-1col", "acm-1col", "cvpr-1col", "elsevier-1col", "nature-1col"):
        steps.append(("overview_double", True, "overview width"))
    return steps


def build_checked(doc: Doc, s: Settings, prompt: str) -> tuple[DiagramIR, dict]:
    """Build, check, and auto-fix geometry problems (<= 3 rounds, every round logged)."""
    d = build(doc, s, prompt)
    rep = full_report(doc, d)
    fixes = []
    score = _score(rep)
    tried = 0
    for key, value, what in _ladder(s):
        if score == (0, 0) or tried >= MAX_FIX_ROUNDS:
            break
        if getattr(s, key) == value:
            continue
        tried += 1
        cand = Settings.from_dict({**s.to_dict(), key: value})
        d2 = build(doc, cand, prompt)
        rep2 = full_report(doc, d2)
        s2 = _score(rep2)
        ok = s2 < score
        fixes.append({"round": tried, "change": f"{what}: {getattr(s, key)} → {value}", "applied": ok,
                      "before": f"{score[0]} error(s), {score[1]} warning(s)",
                      "after": f"{s2[0]} error(s), {s2[1]} warning(s)"})
        if ok:
            s, d, rep, score = cand, d2, rep2, s2
    rep["fixes"] = fixes
    return d, rep


# ---------------------------------------------------------- LLM layers --

SEMANTIC_SYSTEM = """You review an architecture figure for a research paper against its description.
You get, per module, every drawn component as `id: text from the prompt -> drawn as <shape> (<what that shape
looks like>)` and the arrows. Report only a component whose drawn shape clearly misrepresents what the layer is
(e.g. a recurrent layer drawn as an image-convolution slab, a graph convolution drawn as an image convolution),
and give the better shape id from the allowed list. If the drawn shape is a reasonable picture of the layer,
do not report it. An empty list is the normal answer. Reply with JSON only."""

VISION_PROMPT = """This is an architecture diagram for a research paper. Check readability only:
text that overlaps other text or lines, text cut off at an edge, labels too small to read.
For every problem quote the exact label text it concerns (as printed in the figure).
If the figure is clean, return an empty list. Reply with JSON only."""


class _S(BaseModel):
    model_config = ConfigDict(extra="ignore")


def semantic_schema(ids: list[str], shapes: list[str]) -> type[BaseModel]:
    issue = create_model("Issue", __base__=_S, element=(Literal[tuple(ids)], ...),  # type: ignore[valid-type]
                         better_shape=(Literal[tuple(shapes)], ...),  # type: ignore[valid-type]
                         problem=(str, Field(max_length=200)))
    return create_model("Review", __base__=_S, issues=(list[issue], Field(max_length=5)))


class VisionIssue(_S):
    label: str = Field(max_length=80)
    problem: str = Field(max_length=200)


class VisionReview(_S):
    issues: list[VisionIssue] = Field(max_length=4)


def drawn_components(doc: Doc, d: DiagramIR) -> dict[str, str]:
    """'module.component' -> drawn shape id, for components that are actually drawn as boxes."""
    out: dict[str, str] = {}
    for f in d.figures:
        for n in f.nodes:
            if n.kind != "component":
                continue
            if f.kind == "module" and f.id.startswith("module-"):
                out.setdefault(f"{f.id[7:]}.{n.id}", n.shape)
            elif "." in n.id:
                out.setdefault(n.id, n.shape)
    return out


def semantic_user(doc: Doc, d: DiagramIR) -> tuple[str, list[str]]:
    from .creator import SHAPE_HINTS
    drawn = drawn_components(doc, d)
    lines, ids = [f"Figure: {doc.title}"], []
    for mid, mod in doc.modules.items():
        comps = [(cid, it) for cid, it in mod.components.items() if f"{mid}.{cid}" in drawn]
        if not comps:
            continue
        lines.append(f"\nModule {mid}: {mod.name}" + (f" — {mod.purpose}" if mod.purpose else ""))
        for cid, it in comps:
            sh = drawn[f"{mid}.{cid}"]
            ids.append(f"{mid}.{cid}")
            lines.append(f"  {mid}.{cid}: {it.text} -> drawn as {sh} ({SHAPE_HINTS.get(sh, sh.replace('-', ' '))})")
        for e in mod.edges:
            lines.append(f"  arrow {e.src} {'--> (skip)' if e.style == 'skip' else '->'} {e.dst}")
    return "\n".join(lines), ids or ["none"]


def semantic_review(doc: Doc, d: DiagramIR, model: str, chat_json: Callable = llm.chat_json) -> list[dict]:
    """Advisory. Guard: a note survives only if the suggested shape is in another category than the drawn one
    (a model that 'corrects' conv to conv is dropped)."""
    from .shapes import SHAPES
    user, ids = semantic_user(doc, d)
    if ids == ["none"]:
        return []
    drawn = drawn_components(doc, d)
    shapes = sorted(k for k, v in SHAPES.items() if v.cat != "op")
    got, _ = chat_json(model, SEMANTIC_SYSTEM, user, semantic_schema(ids, shapes))
    out = []
    for i in got.issues:
        now = drawn.get(i.element)
        if not now or not i.problem.strip() or SHAPES[i.better_shape].cat == SHAPES[now].cat:
            continue
        out.append({"layer": "D", "rule": "semantic", "severity": "advisory", "element": i.element,
                    "message": f"{i.problem.strip()} (drawn as {now}; suggests {i.better_shape} — "
                               f"add [shape={i.better_shape}] to the prompt if you agree)"})
    return out


def pick_vision_model(models: list[str]) -> str | None:
    for m in VISION_MODELS:
        if llm.has_model(m, models):
            return m
    return None


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def vision_review(d: DiagramIR, model: str, chat_json: Callable = llm.chat_json) -> list[dict]:
    """Advisory. Guard: a note survives only if the label it quotes exists in the figure (small vision
    models otherwise report generic problems that are not there)."""
    from .export import export_figure
    f = d.figures[0]
    _, png, _ = export_figure(d, f, "png", 150)
    got, _ = chat_json(model, "You check figures for readability.", VISION_PROMPT, VisionReview,
                       images=[base64.b64encode(png).decode()], num_ctx=4096)
    texts = {_norm(t) for n in f.nodes for t in (n.title, n.sub, *n.caption) if t} | {_norm(g.title) for g in f.groups}
    texts.discard("")
    out = []
    for i in got.issues:
        q = _norm(i.label)
        if not q or not any(q == t or (len(q) >= 4 and q in t) for t in texts):
            continue
        out.append({"layer": "E", "rule": "vision", "severity": "advisory", "element": f.id,
                    "message": f"“{i.label.strip()}”: {i.problem.strip()}"})
    return out


def review(doc: Doc, d: DiagramIR, s: Settings, status: Callable = llm.status,
           chat_json: Callable = llm.chat_json):
    """Yields step events for the advisory LLM layers, then {"type": "review", "issues": [...]}."""
    st = status()
    issues: list[dict] = []
    if not st.get("available"):
        yield {"type": "step", "step": "review", "status": "fallback", "note": st.get("error") or "Ollama not running"}
        yield {"type": "review", "issues": [], "note": "LLM review skipped (Ollama not running)"}
        return
    yield {"type": "step", "step": "review", "status": "running"}
    notes = []
    model = llm.pick_model(s.model or None, st.get("models", []))
    if model:
        try:
            issues += semantic_review(doc, d, model, chat_json)
        except llm.LLMError as e:
            notes.append(f"semantic review failed: {e}")
    vmodel = pick_vision_model(st.get("models", [])) if s.vision == "on" else None
    if vmodel:
        try:
            issues += vision_review(d, vmodel, chat_json)
        except llm.LLMError as e:
            notes.append(f"vision check failed: {e}")
    elif s.vision == "on":
        notes.append("no vision model installed (ollama pull qwen2.5vl:3b)")
    yield {"type": "step", "step": "review", "status": "done", "note": "; ".join(notes)}
    yield {"type": "review", "issues": issues, "model": model, "vision_model": vmodel, "note": "; ".join(notes)}
