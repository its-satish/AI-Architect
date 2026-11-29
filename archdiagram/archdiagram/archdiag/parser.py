"""Parser + linter for the ArchDiagram prompt template (plan section 4).

parse(text) -> Doc with .issues (line-numbered errors/warnings). No LLM involved.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

SUPPORTED_KINDS = {"neural-network", "pipeline", "system", "dataflow"}
LATER_KINDS = {"cloud": "M6", "wsn": "M6", "quantum-circuit": "M6", "crypto": "M6"}
LATER_SECTIONS = {"QUBITS", "CLASSICAL", "CIRCUIT", "GROUP", "PARTIES", "SEQUENCE", "FIELD", "NODES", "LINKS"}

ARROW_RE = re.compile(r"(-\[[^\]]*\]->|<->|-->|\.\.>|==>|->)")
ATTR_RE = re.compile(r'\[\s*([A-Za-z_][\w-]*)\s*=\s*("(?:[^"\\]|\\.)*"|[^\]]*)\]')
ARROW_STYLE = {"->": "solid", "-->": "skip", "..>": "dotted", "==>": "thick", "<->": "both"}
EDGE_STYLES = {"solid", "skip", "dotted", "thick", "both", "dashed"}

OP_NAMES = {
    "add", "mul", "hadamard", "dot", "matmul", "concat", "softmax", "sigmoid", "tanh", "scale",
    "transpose", "split", "sum", "mean", "max", "xor", "mask", "stopgrad", "argmax", "relu",
}


@dataclass
class Issue:
    line: int
    severity: str  # error | warning
    message: str

    def to_dict(self):
        return {"line": self.line, "severity": self.severity, "message": self.message}


@dataclass
class Item:  # input / output / component
    id: str
    text: str
    attrs: dict
    line: int
    type: str = ""
    params: str = ""


@dataclass
class Edge:
    src: str
    dst: str
    style: str
    label: str
    line: int


@dataclass
class Module:
    id: str
    name: str
    line: int
    purpose: str = ""
    repeat: int = 1
    keep: list[str] = field(default_factory=list)
    container: str = ""
    number: int = 0          # `number: 3` -> badge M3 (the author's own module numbering)
    notes: list[str] = field(default_factory=list)      # `note: ...` lines: text at the bottom of the frame
    components: dict[str, Item] = field(default_factory=dict)
    ops: dict[str, Item] = field(default_factory=dict)  # op instances, id like "op:add#r1"
    edges: list[Edge] = field(default_factory=list)


@dataclass
class Doc:
    meta: dict = field(default_factory=dict)
    inputs: dict[str, Item] = field(default_factory=dict)
    outputs: dict[str, Item] = field(default_factory=dict)
    modules: dict[str, Module] = field(default_factory=dict)
    connections: list[Edge] = field(default_factory=list)
    emphasis: dict = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self):
        return [i for i in self.issues if i.severity == "error"]

    @property
    def ok(self):
        return not self.errors

    @property
    def title(self):
        return self.meta.get("title") or "Untitled diagram"

    def err(self, line, msg):
        self.issues.append(Issue(line, "error", msg))

    def warn(self, line, msg):
        self.issues.append(Issue(line, "warning", msg))


# ------------------------------------------------------------------ utils --

def _strip_comment(line: str) -> str:
    """`# text` is a comment (start of line or after a space); `##` headings and
    `op:add#r1` ids are not."""
    if line.lstrip().startswith("##"):
        return line.rstrip()
    out, q = [], False
    for i, ch in enumerate(line):
        if ch == '"':
            q = not q
        if (ch == "#" and not q and (i == 0 or line[i - 1].isspace())
                and (i + 1 == len(line) or line[i + 1] in " \t")):
            break
        out.append(ch)
    return "".join(out).rstrip()


def _attrs(text: str) -> tuple[str, dict]:
    attrs = {}
    for m in ATTR_RE.finditer(text):
        v = m.group(2).strip()
        if v.startswith('"') and v.endswith('"'):
            v = v[1:-1].replace('\\"', '"')
        attrs[m.group(1).lower()] = v
    return ATTR_RE.sub("", text).strip(), attrs


_PARAM_TOKEN = re.compile(r"^(\d|[a-zA-Z]\d+$|.*=|.*->|.*→|\(|\d+x\d+)")


def split_type_params(text: str) -> tuple[str, str]:
    toks = text.split()
    for i, t in enumerate(toks):
        if i > 0 and _PARAM_TOKEN.match(t):
            return " ".join(toks[:i]), " ".join(toks[i:])
    return text.strip(), ""


def _norm_op(token: str) -> str:
    """'op:add' / 'op:add#r1' -> canonical id; name lower-cased."""
    name, _, inst = token[3:].partition("#")
    return f"op:{name.strip().lower()}" + (f"#{inst.strip()}" if inst else "")


def op_name(op_id: str) -> str:
    return op_id[3:].split("#")[0]


# ------------------------------------------------------------------ parse --

def parse(text: str, shape_ids: set[str] | None = None) -> Doc:
    doc = Doc()
    section, module, sub = None, None, None
    flow_lines: list[tuple[Module, str, int]] = []
    op_lines: dict[tuple[str, str], set[int]] = {}

    for ln, raw in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw)
        if not line.strip():
            continue
        s = line.strip()

        if s.startswith("## "):
            head = s[3:].strip()
            sub = None
            m = re.match(r"MODULE\s+([A-Za-z_][\w-]*)\s*(?::\s*(.*))?$", head, re.I)
            if m:
                mid = m.group(1)
                if mid in doc.modules:
                    doc.err(ln, f"module `{mid}` is declared twice")
                module = Module(id=mid, name=(m.group(2) or mid).strip(), line=ln)
                doc.modules[mid] = module
                section = "MODULE"
                continue
            module = None
            key = head.split()[0].upper() if head else ""
            if key in {"DIAGRAM", "INPUTS", "OUTPUTS", "CONNECTIONS", "EMPHASIS"}:
                section = key
            elif key in LATER_SECTIONS:
                section = "SKIP"
                doc.warn(ln, f"section `{key}` belongs to the domain packs (milestone M6); it is ignored for now")
            else:
                section = "SKIP"
                doc.warn(ln, f"unknown section `## {head}` is ignored")
            continue

        if section in (None, "SKIP"):
            if section is None:
                doc.warn(ln, "text before the first `## DIAGRAM` section is ignored")
                section = "SKIP"
            continue

        if section in ("DIAGRAM", "EMPHASIS"):
            m = re.match(r"([A-Za-z_]+)\s*:\s*(.*)$", s)
            if not m:
                doc.warn(ln, f"expected `key: value`, got `{s}`")
                continue
            target = doc.meta if section == "DIAGRAM" else doc.emphasis
            target[m.group(1).lower()] = m.group(2).strip()
            continue

        if section in ("INPUTS", "OUTPUTS"):
            m = re.match(r"-\s*([A-Za-z_][\w-]*)\s*:\s*(.*)$", s)
            if not m:
                doc.err(ln, f"expected `- id: label`, got `{s}`")
                continue
            body, attrs = _attrs(m.group(2))
            item = Item(m.group(1), body, attrs, ln)
            target = doc.inputs if section == "INPUTS" else doc.outputs
            if item.id in doc.inputs or item.id in doc.outputs or item.id in doc.modules:
                doc.err(ln, f"id `{item.id}` is already used")
            target[item.id] = item
            continue

        if section == "CONNECTIONS":
            body = s[1:].strip() if s.startswith("-") else s
            _parse_chain(doc, None, body, ln)
            continue

        if section == "MODULE" and module is not None:
            if re.match(r"components\s*:\s*$", s, re.I):
                sub = "components"
                continue
            if re.match(r"flow\s*:\s*$", s, re.I):
                sub = "flow"
                continue
            m = re.match(r"(purpose|repeat|keep_in_summary|container|number|note)\s*:\s*(.*)$", s, re.I)
            if m and not s.startswith("-"):
                k, v = m.group(1).lower(), m.group(2).strip()
                sub = None
                if k == "purpose":
                    module.purpose = v
                elif k == "note":
                    if v:
                        module.notes.append(v)
                elif k == "repeat":
                    v2 = v.lstrip("x×")
                    if v2.isdigit() and int(v2) >= 1:
                        module.repeat = int(v2)
                    else:
                        doc.err(ln, f"`repeat` must be a whole number, got `{v}`")
                elif k == "keep_in_summary":
                    module.keep = [x.strip() for x in v.split(",") if x.strip()]
                elif k == "number":
                    v2 = v.upper().lstrip("M")
                    if v2.isdigit() and int(v2) >= 1:
                        module.number = int(v2)
                    else:
                        doc.err(ln, f"`number` must be a whole number such as 3 or M3, got `{v}`")
                else:
                    module.container = v
                continue
            if sub == "components":
                m = re.match(r"-\s*([A-Za-z_][\w-]*)\s*:\s*(.+)$", s)
                if not m:
                    doc.err(ln, f"expected `- id: Type params`, got `{s}`")
                    continue
                cid = m.group(1)
                if cid in ("in", "out"):
                    doc.err(ln, "`in` and `out` are reserved port names")
                    continue
                if cid in module.components:
                    doc.err(ln, f"`{cid}` is declared twice in module `{module.id}`")
                body, attrs = _attrs(m.group(2))
                typ, params = split_type_params(body)
                module.components[cid] = Item(cid, body, attrs, ln, typ, params)
                continue
            if sub == "flow":
                flow_lines.append((module, s, ln))
                continue
            doc.err(ln, f"unexpected line in module `{module.id}`: `{s}` (missing `components:` or `flow:`?)")

    # flows after all components are known
    for mod, s, ln in flow_lines:
        for tok in re.findall(r"op:[A-Za-z_]+(?:#[\w-]+)?", s):
            op_lines.setdefault((mod.id, _norm_op(tok)), set()).add(ln)
        _parse_chain(doc, mod, s, ln)

    for (mid, oid), lines in op_lines.items():
        if "#" not in oid and len(lines) > 1:
            doc.warn(min(lines), f"`{oid}` is used on several flow lines in `{mid}` and is treated as ONE node; "
                                 f"give each use an id like `{oid}#a` if you meant separate operators")

    _lint(doc, shape_ids)
    return doc


def _parse_chain(doc: Doc, mod: Module | None, s: str, ln: int):
    body, attrs = _attrs(s)
    parts = ARROW_RE.split(body)
    if len(parts) < 3:
        doc.err(ln, f"no arrow found in `{s}` (use ->, -->, ..>, ==>, <-> or -[text]->)")
        return
    label_all = attrs.get("label", "")
    style_all = attrs.get("style", "")
    if style_all and style_all not in EDGE_STYLES:
        doc.warn(ln, f"unknown style `{style_all}`; use one of {', '.join(sorted(EDGE_STYLES))}")
        style_all = ""
    groups = []
    for i in range(0, len(parts), 2):
        g = parts[i].strip()
        if g.startswith("(") and g.endswith(")"):
            members = [x.strip() for x in g[1:-1].split(",") if x.strip()]
        else:
            members = [g] if g else []
        if not members:
            doc.err(ln, f"missing element next to an arrow in `{s}`")
            return
        members = [_norm_op(m) if m.startswith("op:") else m for m in members]
        groups.append(members)
    for i in range(len(groups) - 1):
        arrow = parts[2 * i + 1]
        if arrow.startswith("-["):
            style, label = "solid", arrow[2:-3].strip()
        else:
            style, label = ARROW_STYLE[arrow], ""
        if style_all:
            style = style_all
        if label_all and i == len(groups) - 2:
            label = label_all
        for a in groups[i]:
            for b in groups[i + 1]:
                e = Edge(a, b, style, label, ln)
                if mod is None:
                    doc.connections.append(e)
                else:
                    if a.startswith("op:") and a not in mod.ops:
                        mod.ops[a] = Item(a, op_name(a), {}, ln, op_name(a))
                    if b.startswith("op:") and b not in mod.ops:
                        mod.ops[b] = Item(b, op_name(b), {}, ln, op_name(b))
                    mod.edges.append(e)


def _lint(doc: Doc, shape_ids: set[str] | None):
    kind = doc.meta.get("kind", "neural-network").lower()
    if "title" not in doc.meta:
        doc.warn(1, "no `title:` in `## DIAGRAM`; using “Untitled diagram”")
    if kind in LATER_KINDS:
        doc.warn(1, f"kind `{kind}` gets its own layout in milestone {LATER_KINDS[kind]}; drawing it as a block diagram for now")
    elif kind not in SUPPORTED_KINDS:
        doc.warn(1, f"unknown kind `{kind}`; expected neural-network, system, pipeline or dataflow")
    d = doc.meta.get("direction", "LR").upper()
    if d not in ("LR", "TB"):
        doc.warn(1, f"direction must be LR or TB, got `{d}`")
    sh = doc.meta.get("style_hint", "auto").lower()
    if sh not in ("auto", "3d", "flat", "2d", "mixed"):
        doc.warn(1, f"style_hint must be auto, 3d or flat, got `{sh}`")

    def check_shape(item: Item):
        shp = item.attrs.get("shape")
        if shp and shape_ids is not None and shp not in shape_ids:
            near = difflib.get_close_matches(shp, list(shape_ids), n=3)
            hint = f" — did you mean {', '.join('`'+n+'`' for n in near)}?" if near else ""
            doc.warn(item.line, f"unknown shape `{shp}`; the shape will be chosen automatically{hint}")
        dims = item.attrs.get("dims")
        # numbers or symbols (N×45, B×8×10, n$_c$×41); a space inside a part is a typo
        if dims and not re.fullmatch(r"\s*[^\s×,]+(\s*[×,]\s*[^\s×,]+)*\s*", dims):
            doc.warn(item.line, f"dims `{dims}` should look like 224x224x3 or N×45")

    for it in list(doc.inputs.values()) + list(doc.outputs.values()):
        check_shape(it)

    if not doc.modules:
        doc.err(1, "no `## MODULE` found; add at least one module")

    for mod in doc.modules.values():
        for c in mod.components.values():
            check_shape(c)
        if not mod.components:
            doc.err(mod.line, f"module `{mod.id}` has no components")
        if not mod.edges:
            doc.err(mod.line, f"module `{mod.id}` has no `flow:`")
            continue
        known = set(mod.components) | set(mod.ops) | {"in", "out"}
        used = set()
        for e in mod.edges:
            for ref in (e.src, e.dst):
                used.add(ref)
                if ref not in known:
                    near = difflib.get_close_matches(ref, list(known), n=1)
                    hint = f" — did you mean `{near[0]}`?" if near else ""
                    doc.err(e.line, f"`{ref}` used in flow but not declared in module `{mod.id}`{hint}")
                elif ref.startswith("op:") and op_name(ref) not in OP_NAMES:
                    doc.warn(e.line, f"unknown operator `{op_name(ref)}`; it will be drawn as a labelled circle")
            if e.dst == "in":
                doc.err(e.line, "`in` can only start a flow (nothing flows into it)")
            if e.src == "out":
                doc.err(e.line, "`out` can only end a flow (nothing flows out of it)")
        for cid, c in mod.components.items():
            if cid not in used:
                doc.err(c.line, f"`{cid}` is declared but never used in the flow of `{mod.id}`")
        if "in" not in used:
            doc.err(mod.line, f"the flow of `{mod.id}` never starts at `in`")
        if "out" not in used:
            doc.err(mod.line, f"the flow of `{mod.id}` never reaches `out`")
        for k in mod.keep:
            if k not in mod.components and k not in mod.ops:
                doc.err(mod.line, f"keep_in_summary lists `{k}`, which is not a component of `{mod.id}`")
        # reachability + cycles (dotted edges may form loops)
        succ: dict[str, list[str]] = {}
        for e in mod.edges:
            succ.setdefault(e.src, []).append(e.dst)
        seen, stack = set(), ["in"]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            stack.extend(succ.get(n, []))
        # nodes that never lead to `out` are dangling branches
        pred: dict[str, list[str]] = {}
        for e in mod.edges:
            pred.setdefault(e.dst, []).append(e.src)
        back, stack = set(), ["out"]
        while stack:
            n = stack.pop()
            if n in back:
                continue
            back.add(n)
            stack.extend(pred.get(n, []))
        for n in sorted((used & known) - back - {"out"}):
            line = mod.components[n].line if n in mod.components else mod.line
            doc.warn(line, f"`{n}` in `{mod.id}` does not lead to `out` (dangling branch)")
        if "out" in used and "out" not in seen:
            doc.err(mod.line, f"`out` of `{mod.id}` cannot be reached from `in`")
        solid = {}
        for e in mod.edges:
            if e.style != "dotted":
                solid.setdefault(e.src, []).append((e.dst, e.line))
        cyc = _find_cycle(solid)
        if cyc:
            doc.err(cyc[1], f"cycle through `{cyc[0]}` in `{mod.id}`; use a dotted arrow `..>` for recurrent/feedback links")

    nums: dict[int, str] = {}
    for mod in doc.modules.values():
        if mod.number and mod.number in nums:
            doc.warn(mod.line, f"modules `{nums[mod.number]}` and `{mod.id}` both have number {mod.number}")
        nums.setdefault(mod.number, mod.id)

    # connections
    for e in doc.connections:
        for ref, is_src in ((e.src, True), (e.dst, False)):
            if ref in doc.inputs or ref in doc.outputs:
                if is_src and ref in doc.outputs:
                    doc.err(e.line, f"output `{ref}` cannot be the start of a connection")
                if not is_src and ref in doc.inputs:
                    doc.err(e.line, f"input `{ref}` cannot be the end of a connection")
                continue
            if ref in doc.modules:
                continue  # whole-module reference
            mid, _, port = ref.partition(".")
            if mid in doc.modules and port:
                mod = doc.modules[mid]
                if port in ("in", "out") or port in mod.components or _norm_op(f"op:{port[3:]}" if port.startswith("op:") else port) in mod.ops:
                    continue
                doc.err(e.line, f"`{port}` is not a port or component of module `{mid}`")
                continue
            names = list(doc.inputs) + list(doc.outputs) + list(doc.modules)
            near = difflib.get_close_matches(mid, names, n=1)
            hint = f" — did you mean `{near[0]}`?" if near else ""
            doc.err(e.line, f"`{ref}` is not an input, output or module{hint}")
    linked = {r.split(".")[0] for e in doc.connections for r in (e.src, e.dst)}
    for it in list(doc.inputs.values()) + list(doc.outputs.values()):
        if it.id not in linked:
            doc.warn(it.line, f"`{it.id}` is not used in `## CONNECTIONS`")
    if len(doc.modules) > 1:
        for mod in doc.modules.values():
            if mod.id not in linked:
                doc.warn(mod.line, f"module `{mod.id}` is not used in `## CONNECTIONS`")

    for h in [x.strip() for x in doc.emphasis.get("highlight", "").split(",") if x.strip()]:
        if h not in doc.modules and h not in doc.inputs and h not in doc.outputs and \
                not any(h in m.components for m in doc.modules.values()):
            doc.warn(1, f"highlight `{h}` does not match any id")

    uniq, seen_i = [], set()
    for i in doc.issues:
        k = (i.line, i.severity, i.message)
        if k not in seen_i:
            seen_i.add(k)
            uniq.append(i)
    doc.issues = sorted(uniq, key=lambda i: (i.line, i.severity != "error"))


def _find_cycle(succ: dict[str, list[tuple[str, int]]]):
    color: dict[str, int] = {}

    def dfs(n):
        color[n] = 1
        for m, line in succ.get(n, []):
            if color.get(m) == 1:
                return (m, line)
            if color.get(m, 0) == 0:
                r = dfs(m)
                if r:
                    return r
        color[n] = 2
        return None

    for n in list(succ):
        if color.get(n, 0) == 0:
            r = dfs(n)
            if r:
                return r
    return None
