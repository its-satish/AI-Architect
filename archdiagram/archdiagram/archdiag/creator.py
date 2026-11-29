"""Creator agent (M2): a local LLM refines the keyword-rule choices.

  plan   : one short call — 2D/3D suggestion and the All-in-one summary
           (which components each module keeps when collapsed).
  enrich : one call per module — for every component a shape id from a
           shortlist of ~40 relevant shapes and a short label.

The LLM never produces coordinates and never adds or removes elements: the
JSON schemas only allow the prompt's own component ids and shortlisted shape
ids, and every reply is applied through deterministic guards (below). Every
decision — applied or rejected — is logged. If Ollama is unavailable or a call
fails, the keyword rules (`shapes.infer_shape`) stay in force.

Guards
  * an explicit `[shape=...]` in the prompt always wins;
  * an LLM shape replaces the keyword-rule shape only when the rule had no
    match ("block") or both shapes are in the same category (conv/attn/...);
  * a label may only shorten a long type name (>= 13 chars), may not add
    numbers and may not be a bare acronym (the abbreviation legend is M3);
  * no emphasis: highlights come only from the prompt's `highlight:` line
    (user decision);
  * the summary applies only to modules without `keep_in_summary:`;
  * the style suggestion applies only when the prompt has no `style_hint:`
    (an explicit style_hint or the UI style setting wins; 3D if the Creator
    is off) — user decision.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Callable, Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from . import llm
from .parser import Doc, Item, Module
from .shapes import SHAPES, infer_shape

SHORTLIST_N = 40
LABEL_MAX = 28
LABEL_MIN_ORIG = 13
MAX_SUMMARY = 4
MINOR_CATS = {"norm", "act", "drop"}

# short descriptions for shapes whose id/keywords don't say how they look
SHAPE_HINTS = {
    "conv": "3D slab sized by its feature map (conv layers)",
    "pool": "smaller slab (pooling / down-sampling)",
    "upsample": "growing slab (up-sampling)",
    "deconv": "growing slab (transposed conv)",
    "tensor": "plain feature volume",
    "feature-stack": "stack of feature maps",
    "dense": "box (linear / fully-connected / MLP / head)",
    "dense-neurons": "column of neuron circles (small MLP drawn as neurons)",
    "neuron": "single neuron circle",
    "embedding": "box widening to the right (embedding / lookup)",
    "token-row": "row of token cells",
    "patch-grid": "3x3 grid of image patches",
    "positional-encoding": "small sine-wave circle",
    "attention": "box (single attention)",
    "multi-head-attention": "stacked boxes (multi-head attention)",
    "transformer-block": "rounded box (whole transformer layer)",
    "residual-block": "box with skip arc (whole residual block)",
    "bottleneck": "pinched box",
    "norm": "small box (normalisation)",
    "dropout": "small dashed box",
    "activation": "small pill (activation function)",
    "softmax": "small pill (softmax)",
    "flatten": "box narrowing to the right (flatten / reshape)",
    "latent": "short column of cells (latent code / context vector)",
    "gaussian": "bell curve (sampling / noise)",
    "encoder": "trapezoid narrowing (encoder)",
    "decoder": "trapezoid widening (decoder)",
    "image": "picture icon",
    "vector": "column of cells (vector / logits)",
    "block": "generic box",
    "rect": "plain rectangle", "rounded-rect": "rounded rectangle", "hexagon": "hexagon (process)",
    "cylinder": "cylinder (storage)", "database": "database drum", "document": "document page",
    "text-input": "text page", "server": "server rack", "user": "person icon",
}

PLAN_SYSTEM = """You help lay out architecture diagrams for research papers.
You get a parsed model description. Decide:
- style: "3d" is the house style and the usual answer for neural networks (layers drawn as 3D slabs).
  Choose "flat" for systems and pipelines whose parts are services, documents, databases or whole
  models rather than layers. Choose "mixed" (3D only for conv feature maps) for sequence or recurrent
  models with no image feature maps.
- summary: for each module, the 1-4 component ids that best show what the module does when the module
  is collapsed into a single frame in a one-figure overview. Prefer the defining layers
  (attention, conv, LSTM, linear heads); skip normalisation, activation and dropout layers.
Only use ids that appear in the input. Reply with JSON only."""

ENRICH_SYSTEM = """You choose how each component of one module is drawn in a research-paper figure.
For every component return:
- shape: the one shape id from the allowed list that a reader would recognise for this layer.
  `rule` is what a keyword rule picked; keep it unless another allowed shape fits clearly better.
  When `rule` is none, work out what the layer is from its name or abbreviation (e.g. DWConv is a
  depthwise convolution, CBAM is an attention module, PixelShuffle is up-sampling) and pick the closest
  specific shape; use `block` only if nothing fits.
- label: the text on the box — the layer type in at most 3 words, without numbers or parameters
  (those are printed separately). Keep the author's wording; do not invent abbreviations.
Reply with JSON only."""


# ------------------------------------------------------------- schemas --

class _Strict(BaseModel):
    model_config = ConfigDict(extra="ignore")


def _lit(values: list[str]):
    return Literal[tuple(values)]  # type: ignore[valid-type]


def plan_schema(doc: Doc) -> type[BaseModel]:
    fields = {}
    for i, (mid, mod) in enumerate(doc.modules.items()):
        ids = list(mod.components)
        if ids:
            fields[f"m{i}"] = (list[_lit(ids)], Field(alias=mid, max_length=MAX_SUMMARY))
    summary = create_model("Summary", __base__=_Strict, **fields)
    return create_model("Plan", __base__=_Strict, style=(_lit(["3d", "flat", "mixed"]), ...),
                        summary=(summary, ...))


def enrich_schema(mod: Module, shapes: list[str]) -> type[BaseModel]:
    comp = create_model("Choice", __base__=_Strict, shape=(_lit(shapes), ...),
                        label=(str, Field(max_length=40)))
    fields = {f"c{i}": (comp, Field(alias=cid)) for i, cid in enumerate(mod.components)}
    return create_model(f"Enrich_{mod.id}", __base__=_Strict, **fields)


# ------------------------------------------------------------ shortlist --

def rule_shape(it: Item) -> str:
    return infer_shape(f"{it.type} {it.text}")


def shortlist(doc: Doc, mod: Module, n: int = SHORTLIST_N) -> list[str]:
    """~40 shapes relevant to this module: the rule guesses first, then the
    shapes of the diagram's domain."""
    kind = doc.meta.get("kind", "neural-network").lower()
    first = [c.attrs["shape"] if c.attrs.get("shape") in SHAPES else rule_shape(c) for c in mod.components.values()]
    nn = [s for s, d in SHAPES.items() if d.group == "nn"]
    if kind == "neural-network":
        pool = nn + ["cube", "cuboid", "slab", "rounded-rect", "database", "text-input"]
    else:
        pool = ([s for s, d in SHAPES.items() if d.group in ("io", "basic2d")]
                + ["dense", "embedding", "encoder", "decoder", "attention", "transformer-block", "image", "vector",
                   "token-row", "cube", "cuboid", "slab", "block"])
    out = list(dict.fromkeys(first + pool))
    return out[:max(n, len(dict.fromkeys(first)))]


def _shape_line(sid: str) -> str:
    d = SHAPES[sid]
    hint = SHAPE_HINTS.get(sid) or ", ".join(d.keywords[:4]) or sid
    return f"{sid}: {hint}"


# -------------------------------------------------------------- prompts --

def plan_user(doc: Doc) -> str:
    lines = [f"Diagram: {doc.title} (kind: {doc.meta.get('kind', 'neural-network')})"]
    for mid, mod in doc.modules.items():
        lines.append(f"\nModule {mid}: {mod.name}" + (f" — {mod.purpose}" if mod.purpose else ""))
        for cid, c in mod.components.items():
            lines.append(f"  {cid}: {c.text}")
    return "\n".join(lines)


def enrich_user(doc: Doc, mod: Module, shapes: list[str]) -> str:
    lines = [f"Diagram: {doc.title} (kind: {doc.meta.get('kind', 'neural-network')})",
             f"Module {mod.id}: {mod.name}" + (f" — {mod.purpose}" if mod.purpose else ""),
             "Components in forward order:"]
    for cid, c in mod.components.items():
        dims = f" dims={c.attrs['dims']}" if c.attrs.get("dims") else ""
        rule = c.attrs["shape"] if c.attrs.get("shape") in SHAPES else rule_shape(c)
        # "block" means the keyword rule found nothing; showing it anchors small models to "block"
        lines.append(f"- {cid}: \"{c.text}\"{dims}; rule: {'none' if rule == 'block' else rule}")
    flows = sorted({f"{e.src} {'-->' if e.style == 'skip' else '->'} {e.dst}" for e in mod.edges})
    if flows:
        lines.append("Flow: " + "; ".join(flows))
    lines.append("Allowed shapes:")
    lines += [f"  {_shape_line(s)}" for s in shapes]
    return "\n".join(lines)


# --------------------------------------------------------------- guards --

def accept_shape(it: Item, new: str) -> tuple[bool, str]:
    if it.attrs.get("shape") in SHAPES:
        return False, "prompt sets [shape=] explicitly"
    rule = rule_shape(it)
    if new == rule:
        return False, "same as keyword rule"
    if rule == "block" or SHAPES[new].cat == SHAPES[rule].cat:
        return True, f"refines keyword rule `{rule}`"
    return False, f"category {SHAPES[new].cat} differs from keyword rule `{rule}` ({SHAPES[rule].cat})"


_ACRONYM = re.compile(r"[A-Z0-9\-]{2,5}")


def accept_label(orig: str, new: str) -> tuple[bool, str]:
    new = " ".join(new.split())
    if not new or new.lower() == orig.lower():
        return False, "unchanged"
    if len(orig) < LABEL_MIN_ORIG:
        return False, "original already short"
    if len(new) > LABEL_MAX or len(new) >= len(orig):
        return False, "not shorter"
    if set(re.findall(r"\d", new)) - set(re.findall(r"\d", orig)):
        return False, "adds numbers"
    if _ACRONYM.fullmatch(new.replace(" ", "")) and not _ACRONYM.fullmatch(orig.replace(" ", "")):
        return False, "bare acronym (abbreviation legend comes in M3)"
    ow = [w.lower() for w in re.findall(r"[A-Za-z]+", orig)]
    nw = [w.lower() for w in re.findall(r"[A-Za-z]+", new)]
    # every original word kept whole or as a >= 3-letter prefix ("Average" -> "Avg" is not a prefix, "Avg." of
    # "Average" is not either, so only true prefixes like "Pos" / "Conv" / "Norm" pass); no new words
    covered = lambda w: any(w.startswith(n) and len(n) >= min(3, len(w)) for n in nw)  # noqa: E731
    if not all(covered(w) for w in ow):
        return False, "drops a word of the original"
    if not all(any(w.startswith(n) for w in ow) for n in nw):
        return False, "adds a word"
    return True, "shortened"


# --------------------------------------------------------------- runner --

_CACHE: dict[str, tuple[BaseModel, dict]] = {}

ChatFn = Callable[..., tuple[BaseModel, dict]]


def _cached_call(chat: ChatFn, model: str, system: str, user: str, schema: type[BaseModel]):
    key = hashlib.sha256(json.dumps([model, system, user, schema.model_json_schema()],
                                    sort_keys=True).encode()).hexdigest()
    if key in _CACHE:
        obj, stats = _CACHE[key]
        return obj, dict(stats, cached=True, ms=0)
    obj, stats = chat(model, system, user, schema)
    _CACHE[key] = (obj, stats)
    return obj, stats


class Creator:
    def __init__(self, model: str | None = None, chat: ChatFn | None = None,
                 status: Callable[[], dict] | None = None):
        self.requested = model or None
        self.chat = chat or llm.chat_json
        self.status = status or llm.status
        self.log: list[dict] = []
        self.stats: list[dict] = []
        self.model: str | None = None

    def _note(self, step, element, field, old, new, applied, reason):
        self.log.append({"step": step, "element": element, "field": field, "old": old, "new": new,
                         "applied": applied, "reason": reason})

    def summary(self) -> dict:
        return {"model": self.model, "log": self.log, "stats": self.stats,
                "applied": sum(1 for x in self.log if x["applied"]),
                "ms": sum(s.get("ms", 0) for s in self.stats)}

    # every yielded dict is a pipeline event; doc is modified in place
    def run(self, doc: Doc) -> Iterator[dict]:
        t0 = time.perf_counter()
        ms = lambda: int((time.perf_counter() - t0) * 1000)  # noqa: E731
        yield {"type": "step", "step": "plan", "label": "Plan", "status": "running"}
        st = self.status()
        if not st.get("available"):
            self._note("plan", "", "creator", "", "", False, "Ollama is not running — keyword rules used")
            yield {"type": "step", "step": "plan", "label": "Plan", "status": "fallback",
                   "note": "Ollama not running; keyword rules used"}
            return
        self.model = llm.pick_model(self.requested, st.get("models", []))
        if not self.model:
            self._note("plan", "", "creator", "", "", False,
                       f"no model installed (run: ollama pull {llm.DEFAULT_MODEL}) — keyword rules used")
            yield {"type": "step", "step": "plan", "label": "Plan", "status": "fallback",
                   "note": f"no model installed; run `ollama pull {llm.DEFAULT_MODEL}`"}
            return
        if self.requested and self.model != self.requested:
            self._note("plan", "", "model", self.requested, self.model, True, "requested model not installed")

        # ---- plan
        try:
            plan, stats = _cached_call(self.chat, self.model, PLAN_SYSTEM, plan_user(doc), plan_schema(doc))
            self.stats.append(dict(stats, call="plan"))
            self._apply_plan(doc, plan)
            yield {"type": "step", "step": "plan", "label": "Plan", "status": "done", "ms": ms(),
                   "note": self.model}
        except llm.LLMError as e:
            self._note("plan", "", "plan", "", "", False, f"failed: {e}")
            yield {"type": "step", "step": "plan", "label": "Plan", "status": "fallback", "note": str(e)[:200]}
            if "not reachable" in str(e):
                return

        # ---- enrich, one call per module
        from .builder import module_tags
        tags = module_tags(doc)
        for mid, mod in doc.modules.items():
            if not mod.components:
                continue
            step = f"module:{mid}"
            yield {"type": "step", "step": step, "label": mod.name, "tag": tags.get(mid, ""), "status": "running"}
            shapes = shortlist(doc, mod)
            try:
                got, stats = _cached_call(self.chat, self.model, ENRICH_SYSTEM, enrich_user(doc, mod, shapes),
                                          enrich_schema(mod, shapes))
                self.stats.append(dict(stats, call=step))
                self._apply_enrich(doc, mod, got, step)
                yield {"type": "step", "step": step, "label": mod.name, "status": "done", "ms": ms()}
            except llm.LLMError as e:
                self._note(step, mid, "module", "", "", False, f"failed: {e}")
                yield {"type": "step", "step": step, "label": mod.name, "status": "fallback", "note": str(e)[:200]}
        yield {"type": "creator", **self.summary()}

    # ---------------------------------------------------------- apply --
    @staticmethod
    def _cat(it: Item) -> str:
        return SHAPES[it.attrs["shape"] if it.attrs.get("shape") in SHAPES else rule_shape(it)].cat

    def _apply_plan(self, doc: Doc, plan: BaseModel):
        hint = doc.meta.get("style_hint", "").strip().lower()
        if hint:
            self._note("plan", "", "style", hint, plan.style, False, "prompt sets style_hint")
        else:   # user decision 2026-11-20: 2D/3D follows tensor dims, not the LLM (kept in the log as advice)
            doc.meta["_creator_style"] = plan.style
            self._note("plan", "", "style", "auto (3D for C×D×H×W volumes)", plan.style, False,
                       "2D/3D follows tensor dims")
        summ = plan.summary.model_dump(by_alias=True)
        for mid, mod in doc.modules.items():
            keep = list(dict.fromkeys(summ.get(mid) or []))
            major = [k for k in keep if self._cat(mod.components[k]) not in MINOR_CATS]
            if major and len(major) < len(keep):     # norm/activation/dropout never carry a summary
                self._note("plan", mid, "summary", ", ".join(keep), ", ".join(major), True,
                           "dropped normalisation/activation layers")
                keep = major
            keep = keep[:MAX_SUMMARY]
            if mod.keep:
                self._note("plan", mid, "summary", ", ".join(mod.keep), ", ".join(keep), False,
                           "prompt sets keep_in_summary")
            elif keep:
                mod.keep = keep
                self._note("plan", mid, "summary", "", ", ".join(keep), True, "All-in-one summary")

    def _apply_enrich(self, doc: Doc, mod: Module, got: BaseModel, step: str):
        data = got.model_dump(by_alias=True)
        for cid, c in mod.components.items():
            ch = data.get(cid)
            if not ch:
                continue
            el = f"{mod.id}.{cid}"
            old_shape = c.attrs["shape"] if c.attrs.get("shape") in SHAPES else rule_shape(c)
            ok, why = accept_shape(c, ch["shape"])
            if ch["shape"] != old_shape or ok:
                self._note(step, el, "shape", old_shape, ch["shape"], ok, why)
            if ok:
                c.attrs["shape"] = ch["shape"]
                c.attrs["_shape_by"] = "creator"
            ok, why = accept_label(c.type, ch["label"])
            if ch["label"].strip() and ch["label"].strip().lower() != c.type.lower():
                self._note(step, el, "label", c.type, ch["label"].strip(), ok, why)
            if ok:
                c.attrs.setdefault("shape", old_shape)   # the new text must not change the keyword rule
                c.attrs["_orig_type"] = c.type
                c.type = " ".join(ch["label"].split())


def clear_cache():
    _CACHE.clear()
