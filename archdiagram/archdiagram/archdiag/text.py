"""Text measurement (Times New Roman metrics) and label formatting.

Widths come from Liberation Serif, which is metric-compatible with Times New
Roman, so measurements match what Word/LaTeX/PowerPoint will show.

Labels may contain inline math between $...$. Math is converted to Unicode
runs (italic letters, upright digits/symbols, super/subscripts) so it stays
real, editable text in SVG and, later, PPTX.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from xml.sax.saxutils import escape

FONT_FAMILY = "'Times New Roman', 'Liberation Serif', 'TeX Gyre Termes', Times, serif"
LINE_HEIGHT = 1.18


@lru_cache(maxsize=1)
def _metrics() -> dict:
    raw = json.loads((Path(__file__).parent / "data" / "font_metrics.json").read_text(encoding="utf-8"))
    return {k: {int(cp): w for cp, w in v.items()} for k, v in raw.items()}


def _face(bold: bool, italic: bool) -> str:
    return {(False, False): "regular", (True, False): "bold",
            (False, True): "italic", (True, True): "bolditalic"}[(bold, italic)]


def char_width(ch: str, size: float, bold: bool = True, italic: bool = False) -> float:
    table = _metrics()[_face(bold, italic)]
    w = table.get(ord(ch))
    if w is None:
        w = 0.6  # unknown glyph: a safe, slightly wide estimate
    return w * size


# ---------------------------------------------------------------- runs ----

@dataclass
class Run:
    text: str
    size: float
    bold: bool = True
    italic: bool = False
    shift: str = ""  # "", "super", "sub"

    @property
    def width(self) -> float:
        return sum(char_width(c, self.size, self.bold, self.italic) for c in self.text)


GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "iota": "ι", "kappa": "κ", "lambda": "λ",
    "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ",
    "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
SYMBOLS = {
    "in": "∈", "notin": "∉", "times": "×", "cdot": "·", "odot": "⊙", "oplus": "⊕",
    "otimes": "⊗", "top": "ᵀ", "sum": "Σ", "prod": "Π", "rightarrow": "→", "to": "→",
    "leftarrow": "←", "leftrightarrow": "↔", "Rightarrow": "⇒", "le": "≤", "leq": "≤",
    "ge": "≥", "geq": "≥", "neq": "≠", "approx": "≈", "sim": "∼", "infty": "∞",
    "partial": "∂", "nabla": "∇", "pm": "±", "mid": "|", "parallel": "‖", "ldots": "…",
    "cdots": "⋯", "langle": "⟨", "rangle": "⟩", "circ": "∘", "star": "⋆", "ast": "∗",
    "forall": "∀", "exists": "∃", "cup": "∪", "cap": "∩", "subset": "⊂", "emptyset": "∅",
    "quad": "  ", ",": " ", ";": " ", "!": "", " ": " ", "|": "‖", "dagger": "†",
}
BLACKBOARD = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ", "E": "𝔼", "P": "ℙ"}
COMBINING = {"hat": "̂", "tilde": "̃", "bar": "̄", "vec": "⃗", "dot": "̇"}


def _read_group(s: str, i: int) -> tuple[str, int]:
    """Read a {...} group or a single token starting at s[i]."""
    if i < len(s) and s[i] == "{":
        depth, j = 1, i + 1
        while j < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        return s[i + 1:j - 1], j
    if i < len(s) and s[i] == "\\":
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        return m.group(0), i + len(m.group(0))
    return (s[i], i + 1) if i < len(s) else ("", i)


def _math_runs(src: str, size: float, shift: str = "", force: str | None = None) -> list[Run]:
    """Convert a small LaTeX subset to runs. force: 'bold' | 'upright' | None."""
    runs: list[Run] = []

    def emit(text: str, italic: bool | None = None):
        if not text:
            return
        for ch in text:
            it = italic if italic is not None else (ch.isascii() and ch.isalpha())
            bold = force == "bold"
            if force in ("bold", "upright"):
                it = False
            sz = size * (0.72 if shift else 1.0)
            if runs and runs[-1].italic == it and runs[-1].shift == shift and runs[-1].bold == bold:
                runs[-1].text += ch
            else:
                runs.append(Run(ch, sz, bold=bold, italic=it, shift=shift))

    i = 0
    while i < len(src):
        c = src[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", src[i:])
            name = m.group(1)
            i += len(m.group(0))
            if name in GREEK:
                emit(GREEK[name], italic=name[0].islower())
            elif name in SYMBOLS:
                emit(SYMBOLS[name], italic=False)
            elif name in ("mathbb",):
                g, i = _read_group(src, i)
                emit("".join(BLACKBOARD.get(ch, ch) for ch in g), italic=False)
            elif name in ("mathbf", "boldsymbol", "bm"):
                g, i = _read_group(src, i)
                runs.extend(_math_runs(g, size, shift, "bold"))
            elif name in ("text", "mathrm", "operatorname", "textrm"):
                g, i = _read_group(src, i)
                runs.extend(_math_runs(g, size, shift, "upright"))
            elif name in ("mathcal", "mathit"):
                g, i = _read_group(src, i)
                runs.extend(_math_runs(g, size, shift, force))
            elif name == "sqrt":
                g, i = _read_group(src, i)
                emit("√", italic=False)
                runs.extend(_math_runs(g, size, shift, force))
            elif name == "frac":
                a, i = _read_group(src, i)
                b, i = _read_group(src, i)
                runs.extend(_math_runs(a, size, shift, force))
                emit("/", italic=False)
                runs.extend(_math_runs(b, size, shift, force))
            elif name in COMBINING:
                g, i = _read_group(src, i)
                sub = _math_runs(g, size, shift, force)
                if sub:
                    sub[-1].text += COMBINING[name]
                runs.extend(sub)
            elif name in ("left", "right", "big", "Big", "bigl", "bigr"):
                pass
            else:
                emit(name, italic=False)
        elif c in "^_":
            g, i = _read_group(src, i + 1)
            if g == "\\top":
                emit("ᵀ", italic=False)
                continue
            runs.extend(_math_runs(g, size, "super" if c == "^" else "sub", force))
        elif c in "{}":
            i += 1
        else:
            emit(c)
            i += 1
    return runs


def prettify(text: str) -> str:
    """Plain-text niceties: arrows and dimension crosses."""
    text = text.replace("<->", " ↔ ").replace("->", " → ")
    text = re.sub(r"\s*([→↔])\s*", r" \1 ", text).strip()
    text = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "×", text)
    return text


def label_runs(text: str, size: float, bold: bool = True) -> list[Run]:
    """Split a label into runs; $...$ segments become math (regular weight)."""
    runs: list[Run] = []
    parts = re.split(r"(?<!\\)\$", text)
    for k, part in enumerate(parts):
        if not part:
            continue
        if k % 2 == 1:
            runs.extend(_math_runs(part, size))
        else:
            # keep the space between text and maths: "Label map $\hat{y}$" must not become "Label mapŷ"
            lead = " " if k > 0 and part[0].isspace() else ""
            trail = " " if k < len(parts) - 1 and part[-1].isspace() else ""
            body = prettify(part)
            if body or lead or trail:
                runs.append(Run((lead + body + trail) if body else " ", size, bold=bold))
    return runs


def runs_width(runs: list[Run]) -> float:
    return sum(r.width for r in runs)


def text_width(text: str, size: float, bold: bool = True) -> float:
    return runs_width(label_runs(text, size, bold))


def wrap_label(text: str, size: float, max_w: float, bold: bool = True) -> list[str]:
    """Greedy word wrap that never splits inside $...$ math."""
    if text_width(text, size, bold) <= max_w or "$" in text:
        return [text]
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if cur and text_width(trial, size, bold) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def wrap_words(text: str, size: float, max_w: float, bold: bool = True) -> list[str]:
    """Greedy word wrap for long lines (notes): breaks at spaces outside $...$ maths."""
    words = re.findall(r"(?:\$[^$]*\$|[^\s$])+", text)
    lines, cur = [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if cur and text_width(trial, size, bold) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def svg_text(x: float, y: float, text: str, size: float, color: str, anchor: str = "middle",
             bold: bool = True, extra: str = "") -> str:
    """One line of text as an SVG <text> element (y = baseline)."""
    runs = label_runs(text, size, bold)
    if len(runs) == 1 and not runs[0].italic and not runs[0].shift:
        r = runs[0]
        weight = "bold" if r.bold else "normal"
        return (f'<text x="{x:.2f}" y="{y:.2f}" font-family="{FONT_FAMILY}" font-size="{size:g}" '
                f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{extra}>{escape(r.text)}</text>')
    parts = []
    for r in runs:
        attrs = [f'font-weight="{"bold" if r.bold else "normal"}"']
        if r.italic:
            attrs.append('font-style="italic"')
        if r.size != size:
            attrs.append(f'font-size="{r.size:.2f}"')
        if r.shift:
            attrs.append(f'baseline-shift="{r.shift}"')
        parts.append(f'<tspan {" ".join(attrs)}>{escape(r.text)}</tspan>')
    # the prompt's own LaTeX travels along for the TikZ export (vector.py)
    tex = f' data-tex="{escape(text, {chr(34): "&quot;"})}"' if "$" in text else ""
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-family="{FONT_FAMILY}" font-size="{size:g}" '
            f'fill="{color}" text-anchor="{anchor}"{tex}{extra}>{"".join(parts)}</text>')


def baseline_for_center(cy: float, size: float) -> float:
    """Baseline y that visually centres a line of cap-height text on cy."""
    return cy + size * 0.34
