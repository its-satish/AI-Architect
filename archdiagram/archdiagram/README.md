# ArchDiagram AI — Milestone 3

Turns a structured text prompt (written from your research code) into a
publication-quality architecture diagram, sized for IEEE single column, in
Times New Roman bold, exported at 1200 DPI. Runs on your own machine, offline.

The prompt is parsed and checked by code; layout, routing, rendering, checks
and exports are all deterministic. Since **M2** a local LLM (the *Creator*,
running in Ollama on your GPU) refines the shape and label choices of the
keyword rules. It never places anything, never adds or removes elements, and
every decision it makes is logged. Without Ollama the keyword rules are used.
The Validator agent follows in M3.

## Quick start (Windows)

1. Install Python 3.10+ from python.org (tick **Add python.exe to PATH**).
2. Double-click **`setup.bat`**. This needs internet once: it creates `.venv`,
   installs the packages, installs Ollama (via winget) if it is missing,
   downloads the Creator model (about 5 GB) and runs the self-test.
   `setup.ps1 -SkipOllama` skips the LLM part.
3. Double-click **`start.bat`**. Your browser opens at http://127.0.0.1:8765
   (if Windows has reserved that port, the next free one is used and shown in
   the console). Ollama is started in the background if it is not running.

Close the black console window to stop the app. After setup, no internet is
needed. The server only listens on 127.0.0.1, so nothing leaves your computer.

**Use it from other computers on your network:** double-click **`start_lan.bat`**
(or `.venv\Scripts\python -m archdiag.server --lan`). The console prints the
addresses to open, e.g. `http://192.168.1.20:8765`. If Windows Firewall asks,
allow Python on *Private* networks; if it never asked, run once in an admin
PowerShell: `New-NetFirewallRule -DisplayName "ArchDiagram AI" -Direction Inbound -Protocol TCP -LocalPort 8765-8815 -Action Allow -Profile Private`.
There is no login: anyone on that network can use the app, its history and your GPU.

Linux/macOS: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && ./start.sh`

## Using it

- **Left:** *+ New diagram*, the example gallery (5 examples), and history.
  Every Generate is saved; click a thumbnail to reopen it. You can also
  duplicate or delete.
- **Editor buttons** (line icons; hover for the name): insert the blank template · **copy template** — copies the complete
  format guide (sections, attributes, arrows, operators, shape ids, linter rules) plus the template,
  ready to paste into any other LLM (ChatGPT, Claude, …) together with text in some other format;
  it answers in this format · Generate.
- **Prompt tab:** write or paste the prompt. The linter checks it as you type:
  errors appear in red in the gutter, and clicking a message jumps to its
  line. Generate (Ctrl+Enter) is disabled while there are errors.
- **From code tab:** copy the helper prompt into any LLM together with your
  model code, then paste the LLM's answer into the Prompt tab. Automatic
  drafting with the local LLM and `torch.fx` comes in M2.
- **Canvas:** before the first Generate it shows the page you will get (size preset × height,
  at print size). The diagram then builds live, step by step. There is one tab per
  figure (Overview + one per module, or All-in-one). Use Fit / 100% (actual
  print size) / zoom. Click any box to jump to its line in the prompt.
- **Editing on the canvas (v2):**
  - click selects (and jumps to the prompt line); a small toolbar offers edit text, shape, fill colour, reset
  - drag a box or a whole module frame to move it; its arrows re-route
  - select a module frame (or a module box in the overview) and drag its handles (right edge,
    bottom edge, corner) to resize it: a frame's content re-flows to the new width (narrower = more
    rows) and spreads over extra height; a box grows (never below its text). Wider than the page
    makes the figure wider, with a warning
  - drag an arrow to move that segment (the arrow is then pinned); select an arrow and drag its end
    onto another side of its box to make it leave / enter there; *Auto-route* routes it again
  - double-click a box, frame title or arrow label to edit the text; text and shape changes are
    written into the prompt (so Generate keeps them) and the diagram regenerates
  - Ctrl+Z / Ctrl+Y undo / redo, arrow keys nudge (Shift = 5 pt), *Reset layout* next to the zoom buttons resets the figure
  - moves, sizes, arrows and colours are saved with the diagram and used by every export; after Generate
    they are applied to the new layout (a pinned arrow whose box moved is routed again)
- **Right panel:**
  - *Settings* (next to the zoom buttons) hides / shows this panel for a wider canvas
  - mode, 2D/3D, size preset, height, 12 palettes, colour-by, text scale (+1/+2 pt), legend, row wrapping
  - **Show tensors** (on): off folds tensor / feature-map boxes into the arrows (links that named a
    tensor attach to the box that makes or uses it). **Show equations** (off): off keeps a box's
    symbol and drops its formula (`L_seg = Dice(p,y)+CE` → `L_seg`) and hides formula captions / labels
  - modules marked as proposed (`highlight:`) all share one colour, which no other module reuses
  - **2D / 3D — Auto** (default): only volumes, i.e. `[dims=]` with 4 numbers (C×D×H×W, e.g.
    `32x64x64x64`), are drawn 3D; 2D maps (C×H×W), vectors, layers, operators and module boxes are
    flat. `3D everywhere` / `2D everywhere` (or `style_hint: 3d | flat` in the prompt) force one style
  - **Module-by-module numbering:** modules are numbered M1, M2, … in prompt order. The number is on
    each module box in the overview and at the top right of each module figure; a module figure's
    links to other modules are square dashed **link boxes** that say only the module number (`M2`),
    just outside the frame, level with the box they connect to (at the side where its row starts / ends,
    or above / below the first / last row). There is one link box per inner box and arrow style, listing
    every module linked that way (`M5, M8` → L_pres), so it is always clear which module feeds which box;
    a module linked to two inner boxes gets two link boxes. A module boundary (`in` / `out`) that no
    connection uses is not drawn. For this to be exact, connections should name the component
    (`pisf4.lpres ..> losses.Lpres`) rather than `mod.in` / `mod.out` when the source says which one
  - **From code** tab: paste PyTorch (or any) model code, optional example input shape → *Draft prompt*;
    shows the exact torch.fx draft, the LLM draft and the cross-check; *Use this draft* generates it
  - **Validator**: LLM review on/off, vision check (off by default); the Validation tab lists every check,
    auto-fix round and advisory note
  - **Creator (local LLM)**: on/off and the model; the step bar then shows *Plan* and one step per module,
    and the Log tab lists every Creator decision (✓ applied, · rejected and why).
    If the prompt has no `style_hint:`, the Creator also picks 2D / 3D / mixed (3D when it is off).
    It never highlights anything — emphasis comes only from your `highlight:` line.
  - exports: SVG / PNG / JPEG at 150 (preview), 1000, 1200 (default), 1500, 2000 or 2400 DPI,
    **PDF** (vector, Times New Roman embedded), **EPS** (vector, text as outlines — no font needed),
    **PPTX** (native, editable PowerPoint shapes and text boxes, each element a group; *All figures*
    gives one deck with a slide per figure), **TikZ** (`.tex`, compiles with pdflatex, Times via `newtx`; prompt maths
    stay LaTeX), plus **Download all (ZIP)** with every format
  - changing a setting re-renders immediately
- **Bottom:** the validation report (fidelity %, overlaps, arrows through
  boxes, minimum text size) and a log.

## Prompt format (short reference)

```text
## DIAGRAM
title: My Model
kind: neural-network          # neural-network | system | pipeline | dataflow
direction: LR                 # LR | TB
style_hint: auto              # auto (3D only for C×D×H×W volumes) | 3d | flat

## INPUTS
- img: Input Image [shape=image] [dims=224x224x3]

## MODULE enc: Encoder
purpose: one line
repeat: 6                     # draws ×6
keep_in_summary: mha, ffn     # what All-in-one keeps
components:
  - ln1: LayerNorm
  - mha: Multi-Head Attention h=8
flow:
  in -> ln1 -> mha -> op:add#r1 -> out
  in --> op:add#r1            # dashed skip / residual

## CONNECTIONS
- img -> enc.in [label="$F \in \mathbb{R}^{H\times W}$"]
- enc.out -> pred

## OUTPUTS
- pred: Class scores [shape=vector]

## EMPHASIS
highlight: enc
legend: yes
```

**Arrows** (drawn: main flow bold 1.6 pt, skip dashed 1.1 pt, loss dotted 1.1 pt):
- `->` solid (main flow)
- `-->` dashed (skip / residual)
- `..>` dotted (loss / feedback / optional)
- `==>` thick (2.4 pt)
- `<->` both directions
- `-[text]->` labelled

**Operators:**
- `op:add` ⊕
- `op:mul` ⊗
- `op:hadamard` ⊙
- `op:dot`
- `op:matmul`
- `op:concat` ‖
- `op:softmax`, `op:sigmoid`, `op:tanh`, `op:sum`, `op:scale`, `op:transpose`, `op:split`, `op:xor`, …

**Maths:** `$...$` (subset of LaTeX: Greek, `\mathbb`, `^{}`, `_{}`, `\times`, `\in`, `\sqrt`, `\frac`, …).

**Shapes:** 130 shapes. Open *Shape library* in the right panel to see every one
in 2D and 3D, with the id to put in `[shape=...]`. Besides the basic, 3D, layer and operator shapes:

| Family | Shapes |
| --- | --- |
| tabular / statistics | `table` `matrix` `heatmap` `correlation-matrix` `histogram` `distribution` `funnel` `top-k` `set-union` `set-intersection` `dice` `ensemble` `calibration` `gradient` |
| security / network | `packet` `network-flow` `firewall` `shield` `lock` `key` `router` `switch` `attacker` `alarm` `log-file` |
| graph / vision / signal | `graph` `gnn-layer` `bounding-box` `segmentation-mask` `point-cloud` `waveform` `spectrogram` `noise` |
| training / RL / LLM | `loss` `optimizer` `checkpoint` `agent` `environment` `reward` `replay-buffer` `llm` `tokenizer` |

Shapes are also picked from the words (`Union ∪ F` → set-union, `Inverse-ECDF` → distribution,
`GCN layer` → gnn-layer); the last word wins (`Top-k Retriever` stays a box) and `$…$` maths is ignored.

## Import a positioned figure spec

Figure scripts that place every element by hand (lines like `fmap`, `conv`, `block`,
`vector`, `op`, `arrow a -> b`, `chain`, `panel`, `bracket`, `legend`) can be converted
into this prompt format. It is done by code, not by the LLM: positions, sizes and colours are
dropped; every element, label, dimension, arrow and skip is kept. Use the **Import spec** tab,
or the command line:

```bat
.venv\Scripts\python -m archdiag.importer prompt\PISF.txt            :: writes PISF_default / _medium / _small.txt
.venv\Scripts\python -m archdiag.importer prompt\PISF.txt --level small --out out
```

| Level | Contents | Opens as |
| --- | --- | --- |
| default | every element; tensors as boxes, every label line (extra lines become captions) | Module-by-module, IEEE 1-col |
| medium | tensors folded into the layer that makes them (as dims), first label line; All-in-one shows ≤ 5 parts per module | Module-by-module, IEEE 2-col |
| small | one box per module, no losses, implied links removed | Module-by-module, IEEE 1-col |

How modules are formed: when the spec numbers its modules in comments (`# M3 — CC-Deep-Lasso`,
`# ROW 2 — M4  Synthesis`) and those headings cover most elements, every element joins the heading
above it, modules keep the author's order and number (`number: 3` → badge M3; unnumbered modules
such as Losses take the next free numbers). Otherwise: `panel` members → one module; `bracket a b` →
the elements declared from `a` to `b`; the rest by `# ====` comment section and legend colour
(neutral colours join a neighbour); an element in the colour of a panel / bracket module and linked to
it joins that module; loss terms → one Losses module. Free `text` lines (captions, settings, equations)
become `note:` lines of the module they describe (the one sharing their rarest words; a text right after
another goes with it), shown at the bottom of its frame — default level only, split where the spec
spaces parts apart (`a   |   b`). A labelled solid arrow between two
tensors becomes a layer box when it stays in one module or reads like a layer (`encoder1 4→16`);
otherwise (and for dashed arrows) the label stays an arrow label. A dashed arrow is a skip (`-->`),
dotted (`..>`) when it is a loss path or runs back (a loop). Text is kept as written (`[−1.5, 1.5]`),
symbolic shapes too (`[dims=N×45]`).

**Check:** after converting, every element, arrow and text line of the spec is looked up in the
default prompt, and the prompt's own warnings (e.g. a module with no links) are listed; the Import tab
(and the command line) shows the count and lists anything missing.
Legend entries named *proposed / novel / ours* are carried over as `highlight:` (untick the box or
pass `--no-highlight` to drop it). Notes can hold several caption lines separated by `\\`
(`[note="BN, ReLU \\ MaxPool 2³"]`).

## Command line

```bat
.venv\Scripts\python -m archdiag.cli examples\01_hybrid_vit.txt --mode module --dpi 1200 --out out
.venv\Scripts\python -m archdiag.cli examples\03_unet_small.txt --mode allinone --zip --out out
.venv\Scripts\python -m archdiag.cli examples\03_unet_small.txt --formats pdf,eps,pptx,tikz --out out
.venv\Scripts\python -m archdiag.cli examples\01_hybrid_vit.txt --creator off      # keyword rules only
.venv\Scripts\python -m archdiag.cli examples\01_hybrid_vit.txt --model llama3.1:8b -v
.venv\Scripts\python bench\creator_bench.py                                       # model benchmark -> bench\RESULTS.md
```

## Milestones

| Milestone | Status | Contents |
| --- | --- | --- |
| M1 Core | **done** | parser + linter, 88 shapes (130 since 2026-11-23) (2D + 3D), layered layout with row wrapping, obstacle-avoiding arrows, 12 palettes, 16 size presets, Times bold typography, live UI, history, SVG/PNG/JPEG/ZIP, structural + geometry checks |
| M2 Creator agent | **done** | Ollama client, Creator (plan + per-module enrich, guarded, logged, cached), UI steps + model picker, benchmark, setup, **From code** tab (exact `torch.fx` trace + LLM naming + optional LLM draft with cross-check) |
| M3 Validator agent | **done** | contrast (blocking), grayscale + colour-blind checks, abbreviation legend, layout auto-fix (≤ 3 rounds, logged), semantic LLM review (advisory), vision check (opt-in) |
| M4 Exports | **partly done** | PDF, EPS, PPTX (editable shapes), TikZ done (`vector.py`); captions, paper profiles open |
| M5 Modes & UI | | Overview + insets, version diff/rollback in the UI |
| M6 Domain packs | | cloud, WSN, quantum circuits, cryptography + their layouts |
| M7 Evaluation | | 60-prompt test set, ≥ 99% fidelity, offline test |

## Project layout

```
archdiag/        Python package
  parser.py      prompt -> AST + line-numbered lint issues
  llm.py         Ollama client (stdlib only; schema-constrained JSON, temperature 0)
  creator.py     Creator agent: plan + per-module enrich, guards, decision log
  fxdraft.py     From code: torch.fx trace -> exact prompt (isolated subprocess)
  drafter.py     From code: exact draft + LLM naming/draft + cross-check
  validator.py   Validator agent: colour/abbreviation checks, auto-fix, LLM + vision review
  shapes.py      88 parametric shapes (2D + oblique 3D extrusion); shapes_more.py 42 more (data,
                 security, vision, training)
  builder.py     AST -> IR figures per mode (module-by-module / all-in-one)
  layout.py      layered layout, row wrapping, module frames; rows shift so linked boxes line up
                 (U-Nets fold into a U: encoder row over decoder row, skips straight down); loss
                 modules sit below the flow; gaps between rows grow with the arrows they carry
  web/icons.js   inline line icons (offline)
  router.py      orthogonal arrow routing: multi-start/multi-goal A* with costs for length, bends,
                 crossings and crowding; bundles (same source / same module target); straight
                 arrows between overlapping boxes; rip-up-and-reroute; label placement
  render.py      IR -> SVG (pt units, Times New Roman)
  validate.py    fidelity + geometry checks
  export.py      SVG / PNG / JPEG / ZIP
  vector.py      PDF / EPS / PPTX / TikZ from the figure's SVG
  views.py       display options: fold tensors, strip equations
  edits.py       canvas edits: overlay (moves, pinned arrows, colours) + writing text / shape into the prompt
  server.py      FastAPI + WebSocket live stream, history (SQLite in userdata/)
web/             browser UI (plain HTML/CSS/JS, no build step; editor.js = canvas editing)
examples/        5 example prompts
fonts/           Liberation Serif (OFL), metric-compatible fallback for Times New Roman
tests/           pytest suite
```

## Troubleshooting

- **`setup.bat` closes at once / scripts blocked:** right-click
  `setup.ps1` → *Run with PowerShell*, or run `setup.bat` from a terminal to
  see the message.
- **Port 8765 busy:** run
  `.venv\Scripts\python -m archdiag.server --port 8780 --open` instead.
- **PNG too large:** above 150 megapixels the export stops with a message.
  Use SVG, or a lower DPI for page-sized figures.
