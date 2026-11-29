"""The prompt template and the code->prompt helper prompt (plan sections 4.1 and 4.5)."""

TEMPLATE = """## DIAGRAM
title: <figure title>
kind: neural-network              # neural-network | system | pipeline | dataflow
direction: LR                     # LR (left-to-right) or TB (top-to-bottom)
style_hint: auto                  # auto (3D only for C×D×H×W volumes, all else 2D) | 3d | flat

## INPUTS
- img: Input Image [shape=image] [dims=224x224x3]

## MODULE enc: Encoder
purpose: <one line; used in All-in-one summary>
repeat: 1                         # >1 draws a ×N badge
keep_in_summary: c1, c2           # optional: what All-in-one must still show
components:
  - c1: Conv2D 3->64 k3 s1 [dims=224x224x64]
  - b1: BatchNorm
  - r1: ReLU
  - c2: Conv2D 64->64 k3 s1 [dims=224x224x64]
flow:
  in -> c1 -> b1 -> r1 -> c2 -> op:add#r -> out
  in --> op:add#r                 # dashed = skip / residual

## CONNECTIONS
- img -> enc.in
- enc.out -> pred [label="$F \\in \\mathbb{R}^{H\\times W\\times C}$"]

## OUTPUTS
- pred: Prediction [shape=vector]

## EMPHASIS
highlight: enc
legend: yes
"""

CONVERT_PROMPT = """You convert a description of a neural-network / system architecture (any format: another
tool's prompt, a figure script, a paper's text, a table of layers) into the ArchDiagram AI prompt
format specified below. Output ONLY the converted prompt as plain text, no explanations, no code fences.

# FORMAT SPECIFICATION (follow exactly)

Sections, in this order, each starting with a line `## NAME`:
  ## DIAGRAM        key: value lines
      title: <figure title>                               (required)
      kind: neural-network | system | pipeline | dataflow
      direction: LR | TB                                  (left-to-right or top-to-bottom)
      style_hint: auto | 3d | flat                        (auto = 3D only for C×D×H×W volumes; use auto)
  ## INPUTS         one line per input:   - id: Label [attr=value] ...
  ## MODULE id: Title        one section per module (stage / block / sub-network), repeat as needed
      purpose: <one line, at most 12 words>               (optional)
      repeat: N                                           (optional; block repeated N times, drawn ×N)
      number: N                                           (optional; the paper's own module number, badge MN)
      note: <text>                                        (optional, repeatable; a line at the bottom of the
                                                           frame: settings, training recipe; formulas hidden
                                                           when equations are off)
      keep_in_summary: id1, id2                           (optional; parts the one-figure summary keeps, ≤ 5)
      components:
        - id: Type params [attr=value] ...                (one per layer / operation box)
      flow:
        in -> id1 -> id2 -> out                           (one or more lines of arrows)
  ## CONNECTIONS    links between inputs, modules and outputs:   - a -> b [label="..."]
  ## OUTPUTS        one line per output:  - id: Label [attr=value] ...
  ## EMPHASIS       (optional)
      highlight: id1, id2       ONLY if the source explicitly marks something as proposed / novel / ours
      legend: yes | no

Ids: letters, digits, _ (start with a letter), unique in their scope, short (e.g. c1, enc, attn2).
`in` and `out` are reserved port names of every module.

Component text: `Type params`. The type is the layer name (Conv3D, Linear, Multi-Head Attention,
BatchNorm, ReLU, Upsample, ...). Params start at the first token that looks like a parameter
(a number, k3, s2, 64->128, h=8, (…)), e.g. `- c1: Conv3D 4->32 k3 s1 [dims=32x64x64x64]`.

Attributes (square brackets, after the text; values with spaces or commas in double quotes):
  [dims=AxBxC...]   tensor shape, numbers separated by x, batch dimension left out:
                    3 numbers = 2D feature map (e.g. 64x56x56), 4 numbers = 3D volume (e.g. 32x64x64x64, drawn 3D);
                    symbolic sizes are kept as written with × (e.g. [dims=N×45], [dims=B×8×10])
  [shape=ID]        force a shape (list below); omit to let the app choose from the type name
  [note="..."]      extra caption line(s) under the box; separate several lines with \\\\
  [color=#RRGGBB]   fixed fill colour for this box (optional; normally the palette decides)
  [label="..."]     on a CONNECTIONS line: text written on that arrow (inside a flow use -[text]->)
  [style=dashed]    on a CONNECTIONS line: solid | skip | dotted | thick | both | dashed

Arrows (in flow and CONNECTIONS):
  ->  solid (main data path)          -->  dashed (skip / residual)
  ..> dotted (feedback / optional / loss; also the ONLY way to draw a loop back)
  ==> thick                           <->  both directions          -[text]->  labelled arrow

Operators inside a flow (drawn as small circles): op:NAME or op:NAME#instance when used more than once
  NAME = add, mul, hadamard, dot, matmul, concat, softmax, sigmoid, tanh, scale, transpose, split,
         sum, mean, max, xor, mask, stopgrad, argmax, relu
  e.g.  in -> c1 -> op:add#r1 -> out      in --> op:add#r1

Ports in CONNECTIONS: `mod.in`, `mod.out`, or `mod.componentId` (to connect to a specific part),
plus input / output ids. Examples:  - img -> enc.in    - enc.out -> dec.in    - enc.c2 -> dec.cat1 [label="skip"]

Maths: write LaTeX between $...$ (Greek, \\mathbb{{R}}, ^{{}}, _{{}}, \\times, \\in, \\hat{{}}, \\tilde{{}}, \\frac, \\sqrt).
Outside $...$ plain text; Unicode such as ×, →, ³, α is fine.

Shape ids for [shape=...]:
{shapes}

# RULES (the app's linter rejects a prompt that breaks them)
1. Every module flow starts at `in` and reaches `out`; every declared component appears in the flow.
2. A component id is declared once; if it appears on several flow lines it is the SAME node.
3. No cycles with -> or -->; use ..> for recurrent / feedback / loss links.
4. Inputs never appear on the right of a connection; outputs never on the left.
5. Every input, module and output is used in ## CONNECTIONS.
6. Never invent layers, numbers or labels that are not in the source; never drop one that is.
   Keep every dimension (as [dims=...]) and every formula (as $...$ in a label or [note=...]).
7. Positions, coordinates, sizes and colours from the source are dropped: the app lays out the figure.
8. Group the source's elements into modules the way the source groups them (panels, brackets,
   sections, colour groups). Loss terms go in their own module, linked with ..> arrows.
9. One line per element; no blank component lines; ids never contain spaces.
10. When the source shows which layer an arrow leaves or enters (e.g. which head feeds which loss
    term), connect that exact component (`heads.a8 ..> losses.Lds`), not `mod.in` / `mod.out`.

# EXAMPLE (structure to copy)
{template}
# SOURCE TO CONVERT
...paste the other prompt / description here...
"""


def convert_prompt() -> str:
    """CONVERT_PROMPT with the live shape list (UI: Copy template)."""
    from .shapes import SHAPES
    groups: dict[str, list[str]] = {}
    for sid, sd in SHAPES.items():
        if sid != "port":
            groups.setdefault(sd.group, []).append(sid)
    shapes = "\n".join(f"  {g}: {', '.join(v)}" for g, v in groups.items())
    return CONVERT_PROMPT.format(shapes=shapes, template=TEMPLATE)


HELPER_PROMPT = """You convert research code into an architecture-diagram prompt.
Fill the template below exactly. Rules:
- One MODULE per major nn.Module / logical stage; components in forward() order.
- flow follows forward(): use --> for residual/skip, op:concat for torch.cat,
  op:add for +, op:mul for element-wise *, op:matmul for @ / torch.matmul.
- Give operators an instance id when they appear more than once: op:add#r1, op:add#r2.
- Every flow starts at `in` and ends at `out`.
- Add [dims=HxWxC] wherever the tensor shape can be worked out from the code.
- If a block is repeated N times (loop / nn.ModuleList), write `repeat: N` once.
- purpose: at most 12 words. Never invent layers that are not in the code.
- Output only the filled template, nothing else.

<TEMPLATE>
{template}
</TEMPLATE>
<CODE>
...paste your model code here...
</CODE>
"""
