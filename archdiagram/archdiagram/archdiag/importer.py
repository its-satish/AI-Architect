"""Import a positioned figure spec into the ArchDiagram prompt format.

The input is the line-based spec written by other figure scripts
(`templates/archdiagram.py`-style): every element is placed by hand, e.g.

    fmap t1 "16x64^3" right_of=X gap=14 colors=stage3 label="t$_1$"
    conv q1 "(i) proj\\nBN, ReLU" at=40,128 color=opn
    arrow X -> t1 label="encoder1 4->16"
    chain a -> b -> c
    panel p members=a,b label="Proposed block"
    bracket br X t3 label="Encoder - detail"
    legend key items="stage3:Encoder|novel:Proposed module|dash:skip:Skip"

Coordinates, sizes and colours are dropped (layout is ArchDiagram's job). The
content - every element, label, dimension, arrow and skip - is kept, and grouped
into modules. Three levels of detail:

  default  every element; tensors as their own boxes, all label lines   (module mode)
  medium   tensors folded into the layer that makes them (as dims), first label lines (All-in-one, 2-col)
  small    one box per module, no losses                              (All-in-one, 1-col)

Grouping (deterministic, in this order): `panel` members, `bracket` ranges,
then the `# ===` comment sections split by legend colour, neutral-coloured
nodes joining a neighbour; loss terms form one Losses module.

    python -m archdiag.importer prompt/PISF.txt [--level all|default|medium|small] [--out DIR]
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

LEVELS = ("default", "medium", "small")
SUGGESTED = {
    "default": {"mode": "module", "preset": "ieee-1col"},
    "medium": {"mode": "module", "preset": "ieee-2col"},      # Module-by-module is the default (user 2026-11-23)
    "small": {"mode": "module", "preset": "ieee-1col"},
}
STRUCT_KINDS = {"canvas", "arrow", "chain", "panel", "bracket", "legend"}
OP_SYMBOLS = {"Σ": "sum", "∑": "sum", "+": "add", "⊕": "add", "×": "mul", "⊗": "mul", "*": "mul",
              "⊙": "hadamard", "∘": "hadamard", "∥": "concat", "‖": "concat", "||": "concat", "c": "concat",
              "σ": "sigmoid", "@": "matmul", "·": "dot", "max": "max", "mean": "mean"}
LATEX_N = {"nabla", "neq", "ne", "nu", "notin", "not", "ni", "neg", "nleq", "ngeq", "newline", "nmid"}
TOKEN_RE = re.compile(r'[^\s"]*"(?:[^"\\]|\\.)*"[^\s"]*|\S+')
SUP = {"²": 2, "³": 3, "⁴": 4}


# ------------------------------------------------------------- source AST --

@dataclass
class SNode:
    id: str
    kind: str
    text: str
    attrs: dict
    order: int
    line: int
    section: int
    label: str = ""
    cat: str | None = None
    loss: bool = False
    mnum: int = 0        # number of the author's module heading above it ("# M3 — CC-Deep-Lasso")


@dataclass
class SEdge:
    src: str
    dst: str
    style: str  # solid | skip | dotted
    label: str
    loss: bool
    line: int


@dataclass
class SText:
    """A free `text` line (caption, settings, equation): becomes a note of the module it describes."""
    id: str
    text: str
    order: int          # element count before it (declaration position)
    line: int
    section: int
    prev: str = ""      # element declared just before it
    after_text: str = ""  # id of the text line right before it (no element in between)


@dataclass
class Spec:
    title: str = ""
    task: str = ""
    nodes: dict[str, SNode] = field(default_factory=dict)
    edges: list[SEdge] = field(default_factory=list)
    panels: list[tuple[str, list[str], str]] = field(default_factory=list)
    brackets: list[tuple[str, str, str, str]] = field(default_factory=list)
    legend: dict[str, str] = field(default_factory=dict)
    sections: list[str] = field(default_factory=list)
    mods: dict[int, str] = field(default_factory=dict)   # author's module headings: number -> name
    texts: list[SText] = field(default_factory=list)
    three_d: bool = False
    notes: list[str] = field(default_factory=list)


def _unquote(tok: str) -> str:
    if len(tok) >= 2 and tok[0] == '"' and tok[-1] == '"':
        tok = tok[1:-1]

    def nl(m):
        word = re.match(r"[A-Za-z]*", tok[m.end():]).group(0)
        return m.group(0) if "n" + word in LATEX_N else "\n"
    tok = re.sub(r"\\n", nl, tok)
    return tok.replace('\\"', '"')


def _ref(tok: str) -> str:
    """'t4.bottom@0.3' -> 't4'."""
    return re.split(r"[.@]", tok, maxsplit=1)[0]


def _cat_key(color: str) -> str:
    return re.sub(r"_(l|d|light|dark|lt|dk)$", "", color.strip().lower())


GENERIC_TITLE = re.compile(r"(architecture\s+)?(figure|diagram|overview)s?|architecture", re.I)


def _module_heading(c: str) -> tuple[int, str] | None:
    """'M3 — CC-Deep-Lasso (proposed; …)', 'ROW 2 — M3  CC-Deep-Lasso', 'Module 5: TabM' -> (3, name).
    A list such as 'MAIN PIPELINE (M1 input · M2 …)' is not a heading."""
    c2 = re.sub(r"^ROW\s*\d+\s*[—–:-]\s*", "", c.strip(), flags=re.I)
    m = re.match(r"(?:M|Module\s*)(\d{1,2})\b\s*(?:[—–:.-]\s*|\s+)(\S.*)$", c2)
    if not m or len(re.findall(r"\bM\d+\b", re.sub(r"\([^)]*\)", "", c2))) > 1:
        return None
    name = re.split(r"\s+\(|:\s|\.\s|\s+[—–]\s+|\s{2,}|;\s", m.group(2).strip())[0].strip(" .:;—–-")
    return (int(m.group(1)), name) if name else None


def looks_like_spec(text: str) -> bool:
    """True for the positioned spec format (not an ArchDiagram prompt)."""
    if re.search(r"^\s*##\s+DIAGRAM", text, re.M):
        return False
    return bool(re.search(r"^\s*(fmap|conv|block|arrow|chain)\s+\S", text, re.M))


def parse_spec(text: str) -> Spec:
    sp = Spec()
    lines = text.lstrip("﻿").splitlines()
    after_delim, seen_stmt, order = False, False, 0
    section = -1
    mcur = 0
    last_node, last_text = "", ""
    raw_edges: list[tuple[list[str], dict, int]] = []
    for ln, raw in enumerate(lines, start=1):
        s = raw.strip()
        if not s:
            after_delim = False
            continue
        if s.startswith("#"):
            c = s.lstrip("#").strip()
            if re.fullmatch(r"[=\-~*_#]{3,}", c):
                after_delim = True
                continue
            head = _module_heading(c)
            if after_delim and c:
                sp.sections.append(c)
                section = len(sp.sections) - 1
                mcur = 0                       # a new banner section ends the module above
            if head:
                mcur = head[0]
                sp.mods.setdefault(head[0], head[1])
            elif len(re.findall(r"\bM\d+\b", c)) > 1:
                mcur = 0                       # 'M8 — head8 · M3 — prior': several modules, no single heading
            elif after_delim and c:
                pass
            elif not seen_stmt:
                m = re.match(r"TASK\s*:\s*(.+)$", c, re.I)
                if m:
                    sp.task = m.group(1).strip()
                elif not sp.title and c and not re.match(r"[A-Z_]+\s*:", c):
                    parts = [x.strip() for x in re.split(r"\s+[—–-]\s+", c) if x.strip()]
                    # 'ARCHITECTURE FIGURE — CLASP (…)': the generic part is not the title
                    while len(parts) > 1 and GENERIC_TITLE.fullmatch(parts[0]):
                        parts.pop(0)
                    sp.title = parts[0] if parts else ""
            after_delim = False
            continue
        after_delim = False
        seen_stmt = True
        toks = TOKEN_RE.findall(s)
        kind, pos, attrs = toks[0].lower(), [], {}
        for t in toks[1:]:
            m = re.match(r"([A-Za-z_][\w-]*)=(.*)$", t, re.S)
            if m and not t.startswith('"'):
                attrs[m.group(1).lower()] = _unquote(m.group(2))
            else:
                pos.append(_unquote(t) if t.startswith('"') else t)
        if "depth" in attrs:
            sp.three_d = True
        if kind == "canvas":
            continue
        if kind == "legend":
            for item in attrs.get("items", "").split("|"):
                parts = item.split(":")
                if len(parts) == 2 and parts[0].strip():
                    sp.legend[_cat_key(parts[0])] = parts[1].strip()
            continue
        if kind in ("arrow", "chain"):
            ids = [p for p in pos if p not in ("->", "→", "<-", "--", "-->")]
            if len(ids) < 2 or "->" not in pos and "→" not in pos:
                sp.notes.append(f"line {ln}: `{kind}` without `->` ignored")
                continue
            raw_edges.append(([_ref(p) for p in ids], attrs, ln))
            continue
        if kind == "panel":
            if pos:
                members = [m.strip() for m in attrs.get("members", "").split(",") if m.strip()]
                sp.panels.append((pos[0], members, attrs.get("label", pos[0])))
            continue
        if kind == "bracket":
            if len(pos) >= 3:
                sp.brackets.append((pos[0], _ref(pos[1]), _ref(pos[2]), attrs.get("label", "")))
            continue
        if kind == "text":           # free caption / equation: a note of the module it describes
            body = pos[1] if len(pos) > 1 else (pos[0] if pos and not re.fullmatch(r"[A-Za-z_][\w-]*", pos[0]) else "")
            tid = pos[0] if len(pos) > 1 else f"text{len(sp.texts) + 1}"
            if body.strip():
                sp.texts.append(SText(tid, body, order, ln, section, last_node, last_text))
                last_text = tid
            continue
        if not pos or not re.fullmatch(r"[A-Za-z_][\w-]*", pos[0]):
            sp.notes.append(f"line {ln}: `{kind}` statement without an id ignored")
            continue
        nid = pos[0]
        last_node, last_text = nid, ""
        text_ = pos[1] if len(pos) > 1 else ""
        color = attrs.get("colors") or attrs.get("color") or ""
        n = SNode(id=nid, kind=kind, text=text_, attrs=attrs, order=order, line=ln, section=section,
                  label=attrs.get("label", ""), mnum=mcur)
        n.cat = _cat_key(color) if color and _cat_key(color) in sp.legend else (color and _cat_key(color)) or None
        n.loss = attrs.get("edge") == "loss" or color == "loss" or \
            (section >= 0 and re.search(r"\bloss", sp.sections[section], re.I) is not None)
        if nid in sp.nodes:
            sp.notes.append(f"line {ln}: `{nid}` declared twice; the later one is used")
        sp.nodes[nid] = n
        order += 1

    # legend is usually declared last: resolve colour categories now
    for n in sp.nodes.values():
        if n.cat and n.cat not in sp.legend:
            n.cat = None
    for ids, attrs, ln in raw_edges:
        color = attrs.get("color", "").lower()
        dashed = attrs.get("dashed", "").lower() in ("true", "yes", "1") or attrs.get("style", "") in ("dashed", "dotted")
        missing = [i for i in ids if i not in sp.nodes]
        if missing:
            sp.notes.append(f"line {ln}: arrow refers to unknown {', '.join(missing)}; ignored")
            continue
        for a, b in zip(ids, ids[1:]):
            loss = color == "loss" or sp.nodes[a].loss or sp.nodes[b].loss
            style = ("dotted" if loss else "skip") if dashed else "solid"
            sp.edges.append(SEdge(a, b, style, attrs.get("label", "") if len(ids) == 2 else "", loss, ln))
    # a dashed arrow that runs back (closes a loop, e.g. "× per minority class") is feedback: dotted
    def reaches(a, b):
        stack, seen = [a], set()
        while stack:
            x = stack.pop()
            if x == b:
                return True
            if x not in seen:
                seen.add(x)
                stack += [e.dst for e in sp.edges if e.src == x and e.style != "dotted"]
        return False
    for e in sp.edges:
        if e.style == "skip" and reaches(e.dst, e.src):
            e.style = "dotted"
    # an op whose neighbours are all losses is part of the loss sum
    for n in sp.nodes.values():
        nb = [sp.nodes[e.dst if e.src == n.id else e.src] for e in sp.edges if n.id in (e.src, e.dst)]
        if not n.loss and n.kind == "op" and nb and all(x.loss for x in nb):
            n.loss = True
    return sp


# --------------------------------------------------------------- grouping --

@dataclass
class Group:
    id: str
    title: str
    purpose: str
    kind: str  # panel | bracket | cat | loss | msec (author's module heading)
    nodes: list[str]
    cat: str | None = None
    highlight: bool = False
    number: int = 0


def _slug(text: str, n: int = 16) -> str:
    text = re.sub(r"\$[^$]*\$", "", text)
    words = re.findall(r"[A-Za-z0-9]+", text.lower())
    out = ""
    for w in words:
        if out and len(out) + 1 + len(w) > n:
            break
        out = f"{out}_{w}" if out else w
    out = out[:n] or "m"
    return out if out[0].isalpha() else "m" + out


def _uniq(base: str, used: set[str]) -> str:
    k, cand = 2, base
    while cand in used or cand in ("in", "out"):
        cand = f"{base}{k}"
        k += 1
    used.add(cand)
    return cand


def _first_line(s: str) -> str:
    return s.split("\n")[0].strip()


def _qualifier(sp: Spec, nodes: list[str]) -> str:
    for nid in nodes:
        n = sp.nodes[nid]
        if n.kind != "fmap":
            tok = re.split(r"\s+", _first_line(n.text or n.label) or nid)[0]
            if re.search(r"\d", tok):
                return tok.strip("()[],;:")
    return nodes[0]


def _components(nodes: list[str], edges: list[SEdge]) -> list[list[str]]:
    """Weakly connected parts of `nodes` using non-loss edges among them."""
    ns, parent = set(nodes), {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e in edges:
        if e.src in ns and e.dst in ns and not e.loss:
            parent[find(e.src)] = find(e.dst)
    parts: dict[str, list[str]] = {}
    for n in nodes:
        parts.setdefault(find(n), []).append(n)
    return list(parts.values())


def _has_cycle(groups: list[Group], edges: list[SEdge]) -> bool:
    where = {n: g.id for g in groups for n in g.nodes}
    succ: dict[str, set[str]] = {}
    for e in edges:
        a, b = where.get(e.src), where.get(e.dst)
        if a and b and a != b and not e.loss:
            succ.setdefault(a, set()).add(b)
    state: dict[str, int] = {}

    def dfs(x):
        state[x] = 1
        for y in succ.get(x, ()):
            if state.get(y) == 1 or (state.get(y) is None and dfs(y)):
                return True
        state[x] = 2
        return False
    return any(state.get(g.id) is None and dfs(g.id) for g in groups)


def _heading_groups(sp: Spec, nodes: list[SNode], taken: set[str], solid: list[SEdge]) -> list[Group]:
    """Modules from the author's own headings ('# M3 — CC-Deep-Lasso'): every element belongs to the
    heading above it; a panel / bracket over the same elements gives its id and purpose."""
    groups: list[Group] = []
    where: dict[str, Group] = {}
    for num in sorted(sp.mods):
        mem = [n.id for n in nodes if n.mnum == num and n.id not in taken and not n.loss]
        if not mem:
            continue
        g = Group(f"m{num}", sp.mods[num], "", "msec", mem, number=num)
        ms = set(mem)
        for pid, members, label in sp.panels:
            pm = set(members) & ms
            if pm and len(pm) * 2 >= len(ms):
                if re.fullmatch(r"[A-Za-z_][\w-]{0,15}", pid):
                    g.id, g.kind = pid, "panel"
                extra = re.findall(r"\(([^)]*)\)", label)
                if extra and not g.purpose:
                    g.purpose = re.sub(r"\s+", " ", extra[-1]).strip()
        for _bid, a, b, label in sp.brackets:
            parts = re.split(r"\s+[—–]\s+", label, maxsplit=1)
            if (a in ms or b in ms) and len(parts) > 1 and not g.purpose:
                g.purpose = re.sub(r"\s+", " ", parts[1]).strip()
        groups.append(g)
        where.update({m: g for m in mem})
    # elements declared outside any heading (a wiring section) join the module of a linked element
    rest = [n.id for n in nodes if n.id not in taken and n.id not in where and not n.loss]
    for _ in range(len(rest)):
        moved = False
        for nid in list(rest):
            nb = [e.src for e in solid if e.dst == nid] + [e.dst for e in solid if e.src == nid]
            g = next((where[m] for m in nb if m in where), None)
            if g:
                g.nodes.append(nid)
                where[nid] = g
                rest.remove(nid)
                moved = True
        if not moved:
            break
    for g in groups:
        g.nodes.sort(key=lambda i: sp.nodes[i].order)
    return groups


def group_spec(sp: Spec) -> tuple[list[str], list[str], list[Group]]:
    """-> (input ids, output ids, modules in flow order)."""
    nodes = sorted(sp.nodes.values(), key=lambda n: n.order)
    solid = [e for e in sp.edges if not e.loss]
    has_in = {e.dst for e in sp.edges}
    has_out = {e.src for e in solid}
    in_panel = {m for _, members, _ in sp.panels for m in members}

    inputs = [n.id for n in nodes if not n.loss and n.id not in in_panel and n.id not in has_in
              and n.id in has_out and n.kind != "op"]
    sinks = [n for n in nodes if not n.loss and n.id not in in_panel and n.id not in has_out
             and n.id not in inputs and n.kind != "op"]

    def outputish(n):
        lab = sp.legend.get(n.cat or "", "")
        return n.kind == "block" or re.search(r"output|prediction", lab, re.I) or \
            re.search(r"output|map|prediction|label", f"{n.text} {n.label}", re.I)
    outputs = [n.id for n in sinks if outputish(n)] or ([sinks[-1].id] if sinks else [])

    taken = set(inputs) | set(outputs)
    groups: list[Group] = []
    body = [n for n in nodes if not n.loss and n.id not in taken]
    # only when single-module headings cover most of the drawing (else the author's numbers are partial)
    by_heading = len({n.mnum for n in body if n.mnum}) >= 2 and         sum(1 for n in body if n.mnum) >= 0.8 * len(body)
    if by_heading:      # the author numbered the modules: keep their grouping and order
        groups = _heading_groups(sp, nodes, taken, solid)
        taken.update(n for g in groups for n in g.nodes)
    for pid, members, label in ([] if by_heading else sp.panels):
        mem = [m for m in members if m in sp.nodes and m not in taken and not sp.nodes[m].loss]
        if mem:
            groups.append(Group(pid, label.strip(), "", "panel", mem))
            taken.update(mem)
    order = {n.id: n.order for n in nodes}
    for bid, a, b, label in ([] if by_heading else sp.brackets):
        if a not in order or b not in order:
            sp.notes.append(f"bracket `{bid}` refers to an unknown node; ignored")
            continue
        lo, hi = sorted((order[a], order[b]))
        mem = [n.id for n in nodes if lo <= n.order <= hi and n.id not in taken and not n.loss]
        if mem:
            parts = re.split(r"\s+[—–]\s+", label, maxsplit=1)
            purpose = parts[1] if len(parts) > 1 else ""
            groups.append(Group(bid, parts[0].strip() or bid, purpose.strip(), "bracket", mem))
            taken.update(mem)

    # a neighbour drawn in the colour of a panel / bracket module belongs to it (GAP after the
    # backbone stages, the tangent maps after the C1 bracket), unless that makes a module loop
    if not by_heading:
        def main_cat(g):
            cats = [sp.nodes[n].cat for n in g.nodes if sp.nodes[n].cat]
            return max(set(cats), key=cats.count) if cats else None
        grown = True
        while grown:
            grown = False
            for n in nodes:
                if n.id in taken or n.loss or not n.cat:
                    continue
                for g in groups:
                    if main_cat(g) != n.cat or not any(
                            (e.src == n.id and e.dst in g.nodes) or (e.dst == n.id and e.src in g.nodes) for e in solid):
                        continue
                    g.nodes.append(n.id)
                    if _has_cycle(groups, sp.edges):
                        g.nodes.pop()
                        continue
                    g.nodes.sort(key=lambda i: sp.nodes[i].order)
                    taken.add(n.id)
                    grown = True
                    break

    # colour clusters inside each comment section; neutral nodes join a neighbour
    rest = [n for n in nodes if n.id not in taken and not n.loss]
    cluster: dict[str, tuple] = {}
    for n in rest:
        if n.cat:
            cluster[n.id] = (n.section, n.cat)
    for _ in range(len(rest)):
        changed = False
        for n in rest:
            if n.id in cluster:
                continue
            nb = [e.src for e in solid if e.dst == n.id] + [e.dst for e in solid if e.src == n.id]
            for m in nb:
                if m in cluster and sp.nodes[m].section == n.section:
                    cluster[n.id] = cluster[m]
                    changed = True
                    break
        if not changed:
            break
    for n in rest:
        cluster.setdefault(n.id, (n.section, None))
    by_key: dict[tuple, list[str]] = {}
    for n in rest:
        by_key.setdefault(cluster[n.id], []).append(n.id)
    for (sec, cat), mem in by_key.items():
        for part in _components(mem, sp.edges):
            title = sp.legend.get(cat or "", "") or (sp.sections[sec] if sec >= 0 else "") or "Stage"
            title = re.sub(r"^(ROW\s*\d+|M\d+)\s*[—–-]\s*", "", title).strip()
            groups.append(Group(f"c{len(groups)}", title, "", "cat", part, cat))

    # same colour, directly linked, no module-level cycle -> one module
    merged = True
    while merged:
        merged = False
        for g in [x for x in groups if x.kind == "cat"]:
            for h in [x for x in groups if x.kind == "cat" and x is not g and x.cat == g.cat]:
                if not any((e.src in g.nodes and e.dst in h.nodes) or (e.src in h.nodes and e.dst in g.nodes)
                           for e in solid + [e for e in sp.edges if e.style == "dotted"]):
                    continue
                trial = [x for x in groups if x is not h and x is not g] + \
                        [Group(g.id, g.title, "", "cat", g.nodes + h.nodes, g.cat)]
                if not _has_cycle(trial, sp.edges):
                    g.nodes = sorted(g.nodes + h.nodes, key=lambda i: order[i])
                    groups.remove(h)
                    merged = True
                    break
            if merged:
                break

    losses = [n.id for n in nodes if n.loss and n.id not in taken]
    if losses:
        sec = next((t for t in sp.sections if re.search(r"\bloss", t, re.I)), "Losses")
        title = re.split(r"\s+[—–-]\s+", sec)[0].strip().title() or "Losses"
        groups.append(Group("losses", title, "", "loss", losses))

    # titles: disambiguate repeats with the first numbered layer name ("head8", "decoder4")
    count: dict[str, int] = {}
    for g in groups:
        count[g.title] = count.get(g.title, 0) + 1
    for g in groups:
        if count[g.title] > 1:
            base = re.sub(r"\s*\([^)]*\)", "", g.title).strip()
            g.title = f"{base} — {_qualifier(sp, g.nodes)}"
    for g in groups:  # a long title does not fit a 3.5 in frame: its "(…)" part moves to purpose
        if len(g.title) > 40 and "(" in g.title:
            extra = "; ".join(re.findall(r"\(([^)]*)\)", g.title))
            g.title = re.sub(r"\s*\([^)]*\)", "", g.title).strip()
            g.purpose = "; ".join(x for x in (extra, g.purpose) if x)
    used: set[str] = set(inputs) | set(outputs)
    for g in groups:
        g.id = _uniq(g.id if g.kind == "panel" and re.fullmatch(r"[A-Za-z_][\w-]{0,15}", g.id) else _slug(g.title), used)
        novel = [k for k, v in sp.legend.items() if re.search(r"proposed|novel|\bours\b", v, re.I)]
        g.highlight = any(sp.nodes[n].cat in novel for n in g.nodes)

    # flow order: topological on module links, declaration order as tie-break
    where = {n: g.id for g in groups for n in g.nodes}
    first = {g.id: min(order[n] for n in g.nodes) for g in groups}
    preds: dict[str, set[str]] = {g.id: set() for g in groups}
    for e in solid:
        a, b = where.get(e.src), where.get(e.dst)
        if a and b and a != b:
            preds[b].add(a)
    done, out_order = set(), []
    if by_heading:
        out_order = sorted(groups, key=lambda g: (g.kind == "loss", g.number or 999, first[g.id]))
    while len(out_order) < len(groups):
        ready = [g for g in groups if g.id not in done and preds[g.id] <= done]
        if not ready:
            ready = [g for g in groups if g.id not in done]
        nxt = min(ready, key=lambda g: (g.kind == "loss", first[g.id]))
        out_order.append(nxt)
        done.add(nxt.id)
    return inputs, outputs, out_order


# ------------------------------------------------------- working graph ----

@dataclass
class WNode:
    id: str
    kind: str          # fmap | layer | vector | op | block
    lines: list[str]
    dims: str = ""
    module: str = ""
    op: str = ""


def parse_dims(text: str) -> str:
    """'16×64³' -> '16x64x64x64'; '' if it is not a shape."""
    t = text.strip().replace(" ", "")
    if not t or "\n" in t:
        return ""
    parts = re.split(r"[×X]|(?<=\d)x|x(?=\d)", t)
    out, symbolic = [], False
    for part in parts:
        m = re.fullmatch(r"(\d+)([²³⁴]?)", part)
        if m:
            out += [m.group(1)] * (SUP.get(m.group(2), 1) if m.group(2) else 1)
        elif re.fullmatch(r"[A-Za-z]{1,3}|[A-Za-z]?\$[^$]{1,12}\$|[A-Za-z]_\w{1,4}", part):
            out.append(part)           # a symbol: N, B, n$_c$, d_k
            symbolic = True
        else:
            return ""
    if len(out) < 2 and symbolic:
        return ""
    return ("×" if symbolic else "x").join(out)


def _lines(s: str) -> list[str]:
    return [x.strip() for x in s.split("\n") if x.strip()]


def _layer_like(label: str) -> bool:
    """'patch_embed3 3³ s2 / 128→160, LN' reads as a layer; 'minority rows only (< 10,000)' as a note."""
    from .shapes import infer_shape
    return "\n" in label.strip() or "→" in label or infer_shape(_first_line(label)) != "block"


def _working(sp: Spec, inputs, outputs, groups, level: str):
    where = {n: g.id for g in groups for n in g.nodes}
    W: dict[str, WNode] = {}
    for n in sp.nodes.values():
        if n.kind == "fmap":
            dims = parse_dims(n.text)
            if not n.label.strip() and not re.fullmatch(r"[\dx]+", dims or "-"):
                dims = ""                      # 'B×37' with no name: the shape is the name
            lines = _lines(n.label) or ([] if dims else _lines(n.text)) or ["Feature map"]
            W[n.id] = WNode(n.id, "fmap", lines, dims)
        elif n.kind == "vector":
            W[n.id] = WNode(n.id, "vector", _lines(n.label or n.text) or [n.id])
        elif n.kind == "op" and OP_SYMBOLS.get(n.text.strip()):
            W[n.id] = WNode(n.id, "op", [], op=OP_SYMBOLS[n.text.strip()])
        else:
            W[n.id] = WNode(n.id, "block" if n.kind == "block" else "layer", _lines(n.text or n.label) or [n.id])
        W[n.id].module = where.get(n.id, "")
    E = [SEdge(e.src, e.dst, e.style, e.label, e.loss, e.line) for e in sp.edges]
    used = set(W) | {g.id for g in groups}

    # a labelled arrow between two tensors is a layer: give it its own box
    out_e = []
    for e in E:
        a, b = W[e.src], W[e.dst]
        if e.label.strip() and a.kind == "fmap" and b.kind == "fmap" and not e.loss and e.dst not in outputs                 and e.style == "solid" and (where.get(e.src) == where.get(e.dst) or _layer_like(e.label)):
            lid = _uniq(_slug(_first_line(e.label).split(" ")[0], 12), used)
            W[lid] = WNode(lid, "layer", _lines(e.label), module=b.module or a.module)
            out_e += [SEdge(e.src, lid, e.style, "", False, e.line), SEdge(lid, e.dst, "solid", "", False, e.line)]
        else:
            out_e.append(e)
    E = out_e

    if level in ("medium", "small"):
        # fold each tensor into the one layer that produces it (its shape becomes the layer's dims)
        for nid in [k for k, v in W.items() if v.kind == "fmap" and k not in inputs and k not in outputs]:
            prod = [e for e in E if e.dst == nid and not e.loss]
            if len(prod) != 1 or W[prod[0].src].kind not in ("layer", "block")                     or W[prod[0].src].module != W[nid].module:       # never fold across modules
                continue
            p = W[prod[0].src]
            if not p.dims:
                p.dims = W[nid].dims
            E = [e for e in E if e is not prod[0]]
            for e in E:
                if e.src == nid:
                    e.src = p.id
                if e.dst == nid:
                    e.dst = p.id
            del W[nid]
        for v in W.values():
            v.lines = v.lines[:1]
    # drop self loops / exact duplicates created by folding
    seen, E2 = set(), []
    for e in E:
        k = (e.src, e.dst, e.style)
        if e.src != e.dst and k not in seen:
            seen.add(k)
            E2.append(e)
    return W, E2


# -------------------------------------------------------------- emitting --

def _clean(s: str) -> str:
    """Text that is safe as a component/label in the prompt format."""
    parts = re.split(r"(\$[^$]*\$)", s)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"\[(\s*[A-Za-z_][\w-]*\s*=)", r"(\1", parts[i]).replace('"', "'").replace(" # ", " ")
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _q(s: str) -> str:
    return _clean(s).replace('"', "'")


ARROW = {"solid": "->", "skip": "-->", "dotted": "..>"}


def _ref_local(W, nid):
    return f"op:{W[nid].op}#{nid}" if W[nid].kind == "op" else nid


def _component_line(v: WNode, level: str) -> str:
    text = _clean(v.lines[0]) if v.lines else v.id
    attrs = []
    if v.kind == "fmap":
        attrs.append("[shape=tensor]")
    elif v.kind == "vector":
        attrs.append("[shape=vector]")
    if v.dims:
        attrs.append(f"[dims={v.dims}]")
    if level == "default" and len(v.lines) > 1:
        attrs.append('[note="' + " \\\\ ".join(_q(x) for x in v.lines[1:]) + '"]')
    return f"  - {v.id}: {text}" + ("".join(" " + a for a in attrs))


def _edge_label(e: SEdge, level: str) -> str:
    lab = " ".join(_lines(e.label))
    if not lab or (level != "default" and (len(lab) > 16 or "\n" in e.label)):
        return ""
    return f' [label="{_q(lab)}"]'


def _flow(mid: str, members: list[str], W, E, level) -> tuple[list[str], set[str], set[str]]:
    ms = set(members)
    inner = [e for e in E if e.src in ms and e.dst in ms]
    has_pred = {e.dst for e in inner}
    # a dotted side branch does not hide an exit -- unless the module is all dotted (losses):
    # there the dotted links ARE the flow, and only the last term (total loss) leaves the module
    solid = any(e.style != "dotted" for e in inner)
    has_succ = {e.src for e in inner if e.style != "dotted" or not solid}
    sources = [m for m in members if m not in has_pred]
    if not sources and solid:       # a dotted loop back to the start (repeat per class) hides the entry
        fwd = {e.dst for e in inner if e.style != "dotted"}
        sources = [m for m in members if m not in fwd]
    sinks = [m for m in members if m not in has_succ]
    edges = [("in", s, "solid", "") for s in sources]
    edges += [(_ref_local(W, e.src), _ref_local(W, e.dst), e.style, _edge_label(e, level)) for e in inner]
    edges += [(_ref_local(W, t), "out", "solid", "") for t in sinks]
    # chain unlabelled solid runs: a -> b -> c
    outs: dict[str, list] = {}
    ins: dict[str, list] = {}
    for ed in edges:
        outs.setdefault(ed[0], []).append(ed)
        ins.setdefault(ed[1], []).append(ed)

    def interior(x):
        return len(ins.get(x, [])) == 1 and len(outs.get(x, [])) == 1 and not ins[x][0][3] and not outs[x][0][3]
    lines, used = [], set()
    for ed in edges:
        if id(ed) in used or (interior(ed[0]) and not ed[3]):
            continue
        if ed[3]:
            used.add(id(ed))
            lines.append(f"  {ed[0]} {ARROW[ed[2]]} {ed[1]}{ed[3]}")
            continue
        chain, cur = f"  {ed[0]} {ARROW[ed[2]]} {ed[1]}", ed
        used.add(id(ed))
        while interior(cur[1]):
            nxt = outs[cur[1]][0]
            if id(nxt) in used:
                break
            used.add(id(nxt))
            chain += f" {ARROW[nxt[2]]} {nxt[1]}"
            cur = nxt
        lines.append(chain)
    for ed in edges:  # anything left (cycles of interior nodes)
        if id(ed) not in used:
            lines.append(f"  {ed[0]} {ARROW[ed[2]]} {ed[1]}{ed[3]}")
    return lines, set(sources), set(sinks)


MEDIUM_KEEP = 5


def _keep(members: list[str], W, E, srcs: set, snks: set, cap: int = MEDIUM_KEEP) -> list[str]:
    """What All-in-one shows of a module at the medium level: where data enters,
    leaves or crosses to another module first, then the remaining layers in order."""
    ms = set(members)
    comps = [m for m in members if W[m].kind != "op"]
    crossing = {e.src for e in E if e.src in ms and e.dst not in ms} | \
               {e.dst for e in E if e.dst in ms and e.src not in ms}
    pick: list[str] = []
    for tier in ([m for m in comps if m in srcs], [m for m in comps if m in snks],
                 [m for m in comps if m in crossing], [m for m in comps if W[m].kind != "fmap"], comps):
        for m in tier:
            if len(pick) < cap and m not in pick:
                pick.append(m)
    return [m for m in members if m in pick]


def _reduce(edges: list[SEdge]) -> list[SEdge]:
    """Drop a solid link a -> c when a longer solid path a -> ... -> c exists
    (transitive reduction); skip and dotted links are kept as drawn."""
    succ: dict[str, set[str]] = {}
    for e in edges:
        if e.style == "solid":
            succ.setdefault(e.src, set()).add(e.dst)

    def reach(a, c):
        stack, seen = [x for x in succ.get(a, ()) if x != c], set()
        while stack:
            x = stack.pop()
            if x == c:
                return True
            if x in seen:
                continue
            seen.add(x)
            stack.extend(succ.get(x, ()))
        return False
    return [e for e in edges if e.style != "solid" or not reach(e.src, e.dst)]


def _short(title: str) -> str:
    return re.sub(r"\s*\([^)]*\)", "", title).strip()


def emit(sp: Spec, level: str, source_name: str = "", highlight: bool = True) -> str:
    if level not in LEVELS:
        raise ValueError(f"level must be one of {', '.join(LEVELS)}")
    inputs, outputs, groups = group_spec(sp)
    W, E = _working(sp, inputs, outputs, groups, level)
    title = sp.title or "Architecture"
    if sp.task and sp.task.lower() not in title.lower():
        title = f"{title} for {sp.task}"

    if level == "small":
        groups = [g for g in groups if g.kind != "loss"]
        mod_of = {n: g.id for g in groups for n in g.nodes}
        for v in W.values():
            if v.module and v.module not in {g.id for g in groups}:
                v.module = ""
        for v in W.values():  # layers created from arrow labels follow their module
            if v.id not in mod_of and v.module in {g.id for g in groups}:
                mod_of[v.id] = v.module
        NW = {i: W[i] for i in inputs + outputs}
        for g in groups:
            NW[g.id] = WNode(g.id, "block", [_short(g.title)], module="net")
        NE, seen = [], set()
        for e in E:
            if e.loss:
                continue
            a = e.src if e.src in inputs else mod_of.get(e.src)
            b = e.dst if e.dst in outputs else mod_of.get(e.dst)
            if not a or not b or a == b:
                continue
            k = (a, b)
            if k in seen:
                if e.style == "solid":  # a solid link wins over a skip between the same modules
                    for x in NE:
                        if (x.src, x.dst) == k:
                            x.style = "solid"
                continue
            seen.add(k)
            NE.append(SEdge(a, b, e.style, "", False, e.line))
        NE = _reduce(NE)
        hl = [g.id for g in groups if g.highlight]
        net = Group("net", _short(sp.title or "Network"), sp.task, "cat", [g.id for g in groups])
        W, E, groups = NW, NE, [net]
        for g in [net]:
            g.highlight = False
    else:
        hl = [g.id for g in groups if g.highlight]
        for v in W.values():
            if not v.module and v.id not in inputs and v.id not in outputs:
                v.module = next((g.id for g in groups if v.id in g.nodes), "")
        for g in groups:  # layers created from arrow labels join their module
            g.nodes = [n for n in g.nodes if n in W] + [v.id for v in W.values()
                                                         if v.module == g.id and v.id not in g.nodes]

    out = [f"# Converted from {source_name or 'a positioned spec'} by archdiag.importer — level: {level}",
           f"# Suggested settings: mode {SUGGESTED[level]['mode']}, size {SUGGESTED[level]['preset']}",
           "", "## DIAGRAM", f"title: {_clean(title)}", "kind: neural-network", "direction: LR"]
    out.append("style_hint: auto")   # 3D only for C×D×H×W volumes (user decision 2026-11-20)
    out += ["", "## INPUTS"]
    for i in inputs:
        v = W[i]
        attrs = (f" [dims={v.dims}]" if v.dims else "")
        if level == "default" and len(v.lines) > 1:
            attrs += ' [note="' + " \\\\ ".join(_q(x) for x in v.lines[1:]) + '"]'
        out.append(f"- {i}: {_clean(v.lines[0])}{attrs}")

    ports: dict[str, tuple[set, set]] = {}
    mod_order = [g for g in groups if g.nodes]
    owner = _text_owner(sp, mod_order, E) if level == "default" else {}
    for g in mod_order:
        members = [n for n in g.nodes if n in W]
        lines, srcs, snks = _flow(g.id, members, W, E, level)
        ports[g.id] = (srcs, snks)
        out += ["", f"## MODULE {g.id}: {_clean(g.title)}"]
        if g.number and level != "small":
            out.append(f"number: {g.number}")
        if g.purpose:
            out.append(f"purpose: {_clean(g.purpose)}")
        if level == "default":          # medium / small are compact: no free text
            for t in sp.texts:
                if owner.get(t.id) == g.id:
                    out += [f"note: {_clean(x)}" for x in _text_parts(t.text)]
        if level == "small":
            out.append("keep_in_summary: " + ", ".join(_ref_local(W, m) for m in members))
        elif level == "medium":
            out.append("keep_in_summary: " + ", ".join(_keep(members, W, E, srcs, snks)))
        out.append("components:")
        for m in members:
            if W[m].kind != "op":
                out.append(_component_line(W[m], level))
        out.append("flow:")
        out += lines

    where = {n: g.id for g in mod_order for n in g.nodes}
    out += ["", "## CONNECTIONS"]
    seen = set()

    def src_ref(x, depth=0):
        # `mod.out` only when the module has one exit; otherwise the exact layer, so a module figure
        # shows which layer each link comes from (and a loss term which module feeds it)
        if x in where:
            m = where[x]
            return f"{m}.out" if x in ports[m][1] and len(ports[m][1]) == 1 else f"{m}.{_ref_local(W, x)}"
        if x in inputs:
            return x
        if x in outputs and depth < 3:     # an arrow drawn from an output starts where that output is made
            prod = [e2.src for e2 in E if e2.dst == x and e2.src != x]
            return src_ref(prod[0], depth + 1) if prod else None
        return None
    for e in E:
        if e.src in where and e.dst in where and where[e.src] == where[e.dst]:
            continue
        a = src_ref(e.src)
        if a is None:
            continue
        if e.dst in where:
            b_mod = where[e.dst]
            b = f"{b_mod}.in" if e.dst in ports[b_mod][0] and len(ports[b_mod][0]) == 1                 else f"{b_mod}.{_ref_local(W, e.dst)}"
        elif e.dst in outputs:
            b = e.dst
        else:
            continue
        lab = _edge_label(e, level)
        k = (a, b, e.style, lab)
        if k in seen:
            continue
        seen.add(k)
        out.append(f"- {a} {ARROW[e.style]} {b}{lab}")

    out += ["", "## OUTPUTS"]
    for o in outputs:
        v = W[o]
        attrs = " [shape=image]" if re.search(r"\b(map|mask|segment\w*|image)\b", " ".join(v.lines), re.I) else ""
        attrs += f" [dims={v.dims}]" if v.dims else ""
        if level == "default" and len(v.lines) > 1:
            attrs += ' [note="' + " \\\\ ".join(_q(x) for x in v.lines[1:]) + '"]'
        out.append(f"- {o}: {_clean(' — '.join(v.lines[:1]) or o)}{attrs}")

    out += ["", "## EMPHASIS"]
    if highlight and hl:
        out.append("highlight: " + ", ".join(hl))
    out.append("legend: yes")
    return "\n".join(out) + "\n"


def _doc_graph(doc) -> tuple[set[str], set[tuple[str, str]]]:
    """The prompt as a graph of element ids (ops by their #id), module in/out resolved."""
    def local(r):
        return r.split("#", 1)[1] if r.startswith("op:") and "#" in r else r
    nodes, pairs = set(doc.inputs) | set(doc.outputs), set()
    entry: dict[str, set] = {}
    exit_: dict[str, set] = {}
    for mid, m in doc.modules.items():
        nodes |= set(m.components) | {local(o) for o in m.ops}
        entry[mid] = {local(e.dst) for e in m.edges if e.src == "in"}
        exit_[mid] = {local(e.src) for e in m.edges if e.dst == "out"}
        for e in m.edges:
            if "in" not in (e.src, e.dst) and "out" not in (e.src, e.dst):
                pairs.add((local(e.src), local(e.dst)))

    def ends(ref, out_side):
        mid, _, port = ref.partition(".")
        if mid in doc.modules:
            if port in ("", "out" if out_side else "in"):
                return (exit_ if out_side else entry)[mid]
            return {local(port)}
        return {ref}
    for e in doc.connections:
        for a in ends(e.src, True):
            for b in ends(e.dst, False):
                pairs.add((a, b))
    return nodes, pairs


def _text_parts(s: str) -> list[str]:
    """A spec `text` line spaced into parts ('a   |   b', 'eq1      eq2') -> one note line per part."""
    out = []
    for ln in _lines(s):
        out += [x.strip() for x in re.split(r"\s{2,}\|\s{2,}|\s{3,}", ln) if x.strip()]
    return out


TEXT_STOP = {"the", "and", "for", "per", "in", "of", "to", "an", "with", "no", "on", "at", "by", "is", "or",
             "frac", "bar", "mathcal", "hat", "tilde", "sqrt", "mathrm", "text", "cdot", "left", "right"}


def _words(s: str) -> set[str]:
    s = re.sub(r"\\([A-Za-z]+)", r" \1 ", s)                        # \sigma -> sigma
    return {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9]+|\d{2,}(?:\.\d+)?", s)
            if w.lower() not in TEXT_STOP}


def _text_owner(sp: Spec, groups: list, edges: list) -> dict[str, str]:
    """Which module each `text` line describes: the module sharing its rarest words (names, symbols,
    numbers); a text right after another text goes with it unless its own words say otherwise; with no
    shared words, the module of the element declared just before it."""
    vocab = {}
    for g in groups:
        w = _words(g.title) | _words(g.purpose)
        for nid in g.nodes:
            n = sp.nodes.get(nid)
            if n:
                w |= _words(n.text) | _words(n.label) | _words(sp.legend.get(n.cat or "", ""))
        for e in edges:
            if e.src in g.nodes and e.dst in g.nodes or e.dst in g.nodes and e.label:
                w |= _words(e.label)
        vocab[g.id] = w
    df: dict[str, int] = {}
    for w in vocab.values():
        for x in w:
            df[x] = df.get(x, 0) + 1
    where = {n: g.id for g in groups for n in g.nodes}
    owner: dict[str, str] = {}
    for t in sp.texts:
        words = _words(t.text)
        score = {g.id: sum(1.0 / df[x] for x in words & vocab[g.id]) for g in groups}
        if t.after_text and t.after_text in owner:
            score[owner[t.after_text]] = score.get(owner[t.after_text], 0) + 1.0
        best = max(score.values(), default=0)
        if best >= 1.0:
            owner[t.id] = max(score, key=score.get)
        else:
            owner[t.id] = where.get(t.prev) or (groups[0].id if groups else "")
    return owner


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", _clean(s)).strip()


def check_conversion(sp: Spec, prompt: str) -> dict:
    """Is everything the spec draws in the converted prompt? Every element (by id), every arrow
    (directly, or through a layer made from its label) and every text line, written the same."""
    from .parser import parse
    doc = parse(prompt)
    nodes, pairs = _doc_graph(doc)
    via = {}
    for a, b in pairs:
        via.setdefault(a, set()).add(b)
    body = re.sub(r"\s+", " ", prompt)
    problems = []
    n_ok = [n for n in sp.nodes if n in nodes]
    for n in sp.nodes:
        if n not in nodes:
            problems.append(f"`{n}` (line {sp.nodes[n].line}) is missing")
    e_ok = 0
    for e in sp.edges:
        direct = (e.src, e.dst) in pairs
        through = any(m not in sp.nodes and e.dst in via.get(m, ()) for m in via.get(e.src, ()))
        # an arrow drawn from an output starts at the element that makes the output
        from_maker = e.src in doc.outputs and any((p, e.src) in pairs and (p, e.dst) in pairs for p in via)
        if direct or through or from_maker:
            e_ok += 1
        else:
            problems.append(f"arrow {e.src} → {e.dst} (line {e.line}) is missing")
    texts = []
    for n in sp.nodes.values():
        if n.kind == "op":
            continue
        for t in _lines(n.text) + _lines(n.label):
            if not parse_dims(t):
                texts.append((n, t))
    for e in sp.edges:
        for t in _lines(e.label):
            texts.append((SNode(f"{e.src} → {e.dst}", "arrow", "", {}, 0, e.line, -1), t))
    for t in sp.texts:
        for x in _text_parts(t.text):
            texts.append((SNode(t.id, "text", "", {}, 0, t.line, -1), x))
    t_ok = 0
    for n, t in texts:
        if _norm_text(t) in body:
            t_ok += 1
        else:
            problems.append(f"text “{t}” of `{n.id}` (line {n.line}) is not in the prompt as written")
    for i in doc.issues:              # e.g. a module with no links: the grouping went wrong
        problems.append(f"prompt line {i.line}: {i.message}")
    return {"elements": [len(n_ok), len(sp.nodes)], "arrows": [e_ok, len(sp.edges)],
            "texts": [t_ok, len(texts)], "problems": problems}


def convert(text: str, levels=LEVELS, source_name: str = "", highlight: bool = True) -> dict:
    """-> {level: prompt text, ..., 'notes': [...], 'lint': {level: issues}}"""
    from .parser import parse
    from .shapes import SHAPES
    sp = parse_spec(text)
    if not sp.nodes:
        raise ValueError("no elements found (expected lines like `fmap id \"…\"`, `conv id \"…\"`, `arrow a -> b`)")
    res: dict = {"notes": list(sp.notes), "lint": {}, "suggested": {k: SUGGESTED[k] for k in levels}}
    for lv in levels:
        p = emit(sp, lv, source_name, highlight)
        res[lv] = p
        res["lint"][lv] = [i.to_dict() for i in parse(p, set(SHAPES)).issues]
    if "default" in levels:     # medium / small fold and drop parts by design
        res["check"] = check_conversion(sp, res["default"])
    return res


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="Convert a positioned figure spec into ArchDiagram prompts")
    ap.add_argument("spec", help="spec file, e.g. prompt/PISF.txt")
    ap.add_argument("--level", default="all", choices=("all",) + LEVELS)
    ap.add_argument("--out", help="output folder (default: next to the spec)")
    ap.add_argument("--no-highlight", action="store_true", help="do not carry the 'proposed' colour over as highlight")
    a = ap.parse_args(argv)
    src = Path(a.spec)
    levels = LEVELS if a.level == "all" else (a.level,)
    res = convert(src.read_text(encoding="utf-8-sig"), levels, src.name, not a.no_highlight)
    out_dir = Path(a.out) if a.out else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for note in res["notes"]:
        print("note:", note)
    if "check" in res:
        c = res["check"]
        print(f"check (default): elements {c['elements'][0]}/{c['elements'][1]}, arrows {c['arrows'][0]}/{c['arrows'][1]}, "
              f"text lines {c['texts'][0]}/{c['texts'][1]}")
        for pr in c["problems"]:
            print("   ", pr)
    for lv in levels:
        p = out_dir / f"{src.stem}_{lv}.txt"
        p.write_text(res[lv], encoding="utf-8")
        errs = [i for i in res["lint"][lv] if i["severity"] == "error"]
        warns = [i for i in res["lint"][lv] if i["severity"] == "warning"]
        print(f"{p}: {res[lv].count(chr(10))} lines, {len(errs)} error(s), {len(warns)} warning(s)")
        for i in errs + warns:
            print(f"   line {i['line']}: {i['severity']}: {i['message']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
