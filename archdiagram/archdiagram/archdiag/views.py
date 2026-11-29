"""Display options applied to the parsed prompt before building (Settings.tensors / .equations).

- tensors off: tensor / feature-map boxes are folded away; the arrows through them are joined
  (a -> t -> b becomes a -> b) and links that named the tensor attach to the box that makes it
  (as a source) or the box it feeds (as a target).
- equations off (default): a box keeps the symbol and drops the formula ("L_seg = Dice(p,y)+…" ->
  "L_seg"); caption lines and arrow labels that are formulas are hidden.

Pure functions on a deep copy: the prompt itself is never changed, and build() and the fidelity
check apply the same view, so a folded tensor is not reported as missing.
"""
from __future__ import annotations

import copy
import re

from .parser import Doc, Edge, Item

TENSOR_SHAPES = {"tensor", "feature-stack", "vector", "token-row"}
STYLE_RANK = {"solid": 0, "thick": 1, "both": 2, "skip": 3, "dashed": 3, "dotted": 4}
RELATIONS = "=≈≠≤≥∈∉∝≡"
TEX_RELATIONS = re.compile(r"\\(in|notin|leq|geq|neq|approx|equiv|propto|le|ge)(?![A-Za-z])")


def prepare(doc: Doc, s) -> Doc:
    tensors = getattr(s, "tensors", True)
    equations = getattr(s, "equations", False)
    if tensors and equations:
        return doc
    d = copy.deepcopy(doc)
    if not tensors:
        _fold_tensors(d)
    if not equations:
        _strip_equations(d)
    return d


# ------------------------------------------------------------------ tensors --

def is_tensor(c: Item) -> bool:
    from .shapes import SHAPES, infer_shape
    shape = c.attrs.get("shape")
    if shape not in SHAPES:
        shape = infer_shape(f"{c.type} {c.text}")
    return shape in TENSOR_SHAPES


def _fold_tensors(d: Doc) -> None:
    for mod in d.modules.values():
        for tid in [cid for cid, c in mod.components.items() if is_tensor(c)]:
            ins = [e for e in mod.edges if e.dst == tid]
            outs = [e for e in mod.edges if e.src == tid]
            preds = [e.src for e in ins if e.src != "in"]
            succs = [e.dst for e in outs if e.dst != "out"]
            if not ins or not outs:
                continue          # nothing to join through: keep it
            joined = []
            for a in ins:
                for b in outs:
                    if a.src == b.dst or (a.src == "in" and b.dst == "out" and len(mod.components) > 1):
                        continue
                    style = max(a.style, b.style, key=lambda x: STYLE_RANK.get(x, 0))
                    label = " ".join(x for x in (a.label, b.label) if x)
                    joined.append(Edge(a.src, b.dst, style, label, b.line))
            mod.edges = [e for e in mod.edges if tid not in (e.src, e.dst)]
            for e in joined:
                if not any((x.src, x.dst, x.style) == (e.src, e.dst, e.style) for x in mod.edges):
                    mod.edges.append(e)
            del mod.components[tid]
            mod.keep = [k for k in mod.keep if k != tid]
            # links that named the tensor: from its maker / into its consumer
            for e in d.connections:
                if e.src == f"{mod.id}.{tid}":
                    e.src = f"{mod.id}.{preds[0]}" if preds else f"{mod.id}.in"
                if e.dst == f"{mod.id}.{tid}":
                    e.dst = f"{mod.id}.{succs[0]}" if succs else f"{mod.id}.out"
        # a module left with nothing but in -> out keeps a direct arrow
        if not mod.components and not mod.ops and not mod.edges:
            mod.edges.append(Edge("in", "out", "solid", "", mod.line))


# ---------------------------------------------------------------- equations --

def _top_level(s: str, chars: str) -> list[int]:
    """Positions of `chars` outside (), [], {} and $...$."""
    depth, math, out = 0, False, []
    for k, ch in enumerate(s):
        if ch == "$":
            math = not math
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch in chars and depth == 0 and not math:
            out.append(k)
    return out


def is_formula(line: str) -> bool:
    """A line that states a relation: `a = b`, `F ∈ ℝ^…`, `$x \\leq y$` (not `h=8` parameters)."""
    t = line.strip()
    if not t:
        return False
    # parts joined by "·" / ";" are judged one by one; `k = 8`, `$\lambda_{jac}$ = 0.01`, `τ = +0.35`
    # are settings (a name equal to a number), not formulas, and stay visible
    cuts = [-1] + _top_level(t, "·;") + [len(t)]
    parts = [t[a + 1:b].strip() for a, b in zip(cuts, cuts[1:])]
    return any(_formula_part(p) for p in parts if p)


SETTING = re.compile(r"(?:[^=$]|\$[^$]*\$){1,40}?\s*=\s*[+\-−]?\d[\d.,]*(?:e[+\-−]?\d+)?\s*(?:%|[A-Za-z]{1,4})?")


# one name (a word, $maths$, or word$_{sub}$) set to a number: `p = 0.5`, `d$_h$ = 64`, `$\tau$ = 1`
NAME_VALUE = re.compile(r"(?<![^\s(,;:])(?:\$[^$]*\$|[^\s=$(),;:]+)(?:\$[^$]*\$)*\s*=\s*[+\-−]?\d[\d.,]*"
                        r"(?:e[+\-−]?\d+)?\s?[%KMGB]?(?=\s*$|\s*[,;|)]|\s+[A-Za-z(])")


def _formula_part(t: str) -> bool:
    if SETTING.fullmatch(t):
        return False
    t = NAME_VALUE.sub(" ", t)            # settings inside a longer line are not relations either
    if not t.strip(" ,;:|"):
        return False
    if re.search(r"\s[=≈≠≤≥∈∝≡]\s|\s[=≈≠≤≥∈∝≡]$|^[=≈≠≤≥∈∝≡]\s", t):
        return True
    for m in re.finditer(r"\$([^$]*)\$", t):
        if any(ch in m.group(1) for ch in RELATIONS) or TEX_RELATIONS.search(m.group(1)):
            return True
    return False


def strip_formula(text: str) -> str:
    """Box text: keep what is named, drop what it equals. '(ii) P = softmax(a)' -> '(ii) P'."""
    if not is_formula(text):
        return text
    # parenthetical definitions go first: '$\\hat{F}_l$ (l = ½, ¼)' -> '$\\hat{F}_l$'
    t = re.sub(r"\s*\((?:[^()$]|\$[^$]*\$)*\s[=≈≤≥∈]\s(?:[^()$]|\$[^$]*\$)*\)", "", text).strip()
    if not is_formula(t):
        return t
    cut = _top_level(t, RELATIONS)
    if cut and t[:cut[0]].strip():
        return t[:cut[0]].strip()
    return text


def _strip_equations(d: Doc) -> None:
    def fix_item(c: Item, component: bool):
        new = strip_formula(c.text)
        if new != c.text:
            c.text = new
            if component:
                from .parser import split_type_params
                c.type, c.params = split_type_params(new)
        note = c.attrs.get("note")
        if note:
            keep = [x for x in note.split("\\\\") if x.strip() and not is_formula(x)]
            if keep:
                c.attrs["note"] = " \\\\ ".join(x.strip() for x in keep)
            else:
                c.attrs.pop("note")
    for it in list(d.inputs.values()) + list(d.outputs.values()):
        fix_item(it, False)
    for mod in d.modules.values():
        mod.notes = [x for x in mod.notes if not is_formula(x)]
        for c in mod.components.values():
            fix_item(c, True)
        for e in mod.edges:
            if is_formula(e.label):
                e.label = ""
    for e in d.connections:
        if is_formula(e.label):
            e.label = ""
