# CLAUDE.md — ArchDiagram AI

Local app that turns a structured text prompt (written from research code) into
publication-quality architecture diagrams for research papers. Owner: Janani.
Full plan, critique and decisions: https://claude.ai/artifact/ATQFy8DRxryooEmHgWyYxk

## Status
- **M1 done** (core without LLM): parser + linter, 88 shapes (2D + 3D), layered
  layout with row wrapping, A* orthogonal arrow routing, 12 palettes, 16 size
  presets, live browser UI, SQLite history, SVG/PNG/JPEG/ZIP export, fidelity +
  geometry checks, 36 tests.
- **M2 done** (2026-11-18). `llm.py` (stdlib Ollama client),
  `creator.py` (plan + per-module enrich with guards, decision log, cache),
  pipeline/WS step events, UI model picker + Log entries, `bench/` (8 prompts,
  gold shapes, `creator_bench.py` → `bench/RESULTS.md`), setup installs Ollama +
  model. Default model **qwen2.5-coder:7b** (benchmark: 94% final shapes vs
  95% qwen3.5:9b / 94% llama3.1:8b, fastest 8.0 s/prompt, 4.4 GB VRAM; style
  suggestion matches the author's style_hint 4/5). From code: `fxdraft.py`
  (torch.fx trace in an isolated subprocess → exact prompt: repeats folded to
  `repeat: N`, residuals as `-->`, dims via ShapeProp) + `drafter.py` (LLM
  naming via JSON schema; optional independent LLM draft with one lint-fix
  round; layer-count cross-check; recommends exact unless the LLM agrees).
  qwen2.5-coder:7b's independent drafts are weak (copies the template's single
  module) → exact + LLM naming is the recommended path.
- **M3 done** (2026-11-18): `validator.py` — layer C colour (WCAG contrast
  error; grayscale + protan/deutan/tritan collisions as info), abbreviation
  legend inside the figure (`LegendItem kind="abbr"`) or a warning, auto-fix
  ladder (wrap snake↔z, overview width; never resets the user's aspect),
  ≤3 rounds, logged in `report["fixes"]`; layer D semantic LLM review
  (advisory, guard: suggested shape must be another category, only drawn
  components); layer E vision (qwen2.5vl:3b) is **off by default** — 6/6 notes
  on clean figures were false; notes must quote a real label. Review streams
  after the figure is saved. Layout: with an explicit aspect, narrower module
  frames are tried to meet the target height (text never shrinks).
- Complex example `06_multimodal_detr.txt` (6 modules): at IEEE 2-col width the
  All-in-one needs ~6.8 in height (not landscape); use module mode (overview is
  7.16×2.8 in) or `slide-16x9` + aspect 2:1 for a landscape All-in-one.
- **Import spec** (2026-11-19): `importer.py` converts positioned figure specs
  (`fmap/conv/block/vector/op/arrow/chain/panel/bracket/legend`, e.g. `prompt/PISF.txt`)
  into prompts at three levels — default (module mode), medium (All-in-one 2-col,
  tensors folded, keep ≤5/module), small (one box per module). Pure code, no LLM.
  UI tab "Import spec", `POST /api/import`, CLI `python -m archdiag.importer`.
  Grouping: panel → bracket range → (comment section × legend colour) → losses.
  Highlight comes from the spec's own "proposed" legend entry (user's file).
  Also: `[note="a \\ b"]` = several caption lines; spaces around `$…$` are kept.
  PISF medium is still ~14 in tall at 7.16 in (layout of many cross-module links).
- **2026-11-20 batch (user requests):**
  - 2D/3D "auto" (default; replaces Creator style / 3D default): only `[dims=]` with ≥ 4 numbers
    (C×D×H×W volumes) are 3D; everything else flat. UI 3D/2D and `style_hint: 3d|flat` still force.
    Creator's style is logged as not applied. Examples 01–04, 06, template and importer use `auto`.
  - Module-by-module numbering: `tags` M1… in prompt order (`build`); `Node.tag` badge on overview
    boxes, `Group.tag` badge top-right of module frames, ports say `from M2` / `to M5 (Conv)`.
  - M4 exports in `vector.py` (parses our own SVG): PDF (reportlab, embedded TTF, no Helvetica ref),
    EPS (own PS writer, text as fontTools outlines — Ghostscript is not on winget), PPTX (python-pptx,
    native shapes + text boxes grouped per element; "All figures" = one deck), TikZ (.tex, mathptmx
    + amssymb; prompt maths kept via `data-tex` on SVG text). Verified: EPS via MiKTeX `mgs`,
    TikZ compiles with MiKTeX pdflatex (newtx would need `xpatch`, not installed), PPTX via PowerPoint.
  - UI: ⚙ hides the settings panel; icon-only editor tabs when narrow (container query); 📋 Copy
    template = `template.convert_prompt()` (full format guide for other LLMs); step bar scrolls,
    module steps show M1…; page preview of preset × height before the first Generate.
- **2026-11-20 batch 2 (user requests):**
  - TikZ uses `newtx` (MiKTeX packages xpatch, xstring, carlisle, binhex, fontaxes installed).
  - Module figures: `layout._layout_module` puts link boxes (square dashed `port`, "from"/"to" on its own
    line) just outside the frame, level with their box: side where the row starts/ends if nothing is in
    between, else above first / below last row; side room is reserved only when used; long frame titles
    wrap (`Group.title_lines`). Links into the same box merge ("from M3, M4").
  - Layout: dotted links also order layers unless they close a loop (loss modules read left→right); a box
    alone in its column is centred on its same-row inputs (Σ fed by 3 stacked losses sits at the middle).
    Importer: in an all-dotted module only the last term goes to `out`.
  - Router: several arrows into an operator get different sides (facing their sources); arrows into
    one box side (and fan-out from link boxes) are spread along it; labels into an operator sit just
    before it (loss weights ×0.1 next to Σ).
  - `views.prepare` (build + structural_check): Settings.tensors (default on; off folds tensor boxes),
    Settings.equations (default **off**: "L = f(x)" → "L", formula captions/labels hidden).
  - `builder.module_colors`: proposed (`highlight:`) modules share one colour, never reused by others.
  - **v2 canvas editing**: `edits.py` overlay in `DiagramIR.edits` {move, edge (points|sides), fill};
    `Store.get` applies it (raw=True = auto layout); pipeline applies it after each Generate;
    `/api/diagrams/{id}/edits|element|prompt_edit`; text/shape edits rewrite the prompt line.
    `web/editor.js`: select/drag/segment-drag/end-drag/dblclick/toolbar/undo. Tested end to end with
    headless Edge over CDP (scratchpad script, not in the repo).
- **2026-11-20 batch 3 (user requests):**
  - Link boxes say only the module number; one box per (inner box, arrow style), listing the linked modules
    ("M5, M8" → L_pres); unused `in`/`out` boundaries are not drawn (`builder._link_boxes`, `boundary_used`;
    validate skips their flow edges). Port shape is square.
  - Importer: `mod.in` / `mod.out` only when the module has a single entry / exit, else the exact component;
    an arrow drawn from an output starts at its producer (PISF loss terms now name their sources).
    CONVERT_PROMPT rule 10 asks other LLMs for the same.
  - Arrow weights: main 1.6 pt, skip dashed 1.1, loss dotted 1.1, thick 2.4 (`render.EDGE_WIDTHS`); legend
    shows "Main flow" when other styles appear.
  - Router rewritten (`router._Router`): multi-start/multi-goal A* over a grid with lanes; costs for bends,
    crossings (CROSS=32, tuned on examples + PISF: 120 → 86 crossings), running on / beside other arrows;
    bundle mates (same source + style, or same top-level target + style) share trunks; boxes that overlap
    across a gap get straight arrows (`_plan_straight`, shifts slot spreads); operators keep planned sides;
    2 rounds of rip-up-and-reroute. Faster than before (test suite 3 min → 45 s).
  - Layout: rows shift (forward + backward passes) so linked boxes line up — a U-Net folds into a U;
    dotted-only sinks (loss modules) go below the flow under their sources (`side_nodes`); top-level row
    gaps grow by one lane per arrow bundle that must run along them.
  - UI: emojis replaced by inline line icons (`web/icons.js`, Lucide paths) with tooltips.
  - Metrics script used for tuning lived in the scratchpad (crossings / overlap / bends / length per figure).
- **2026-11-23 batch 4 (user requests; CLASP spec `prompt/CLASP.txt`):**
  - Importer: author's module headings (`# M3 — Name`, `# ROW 2 — M4  Name`; lines naming several modules
    reset) group the elements when they cover ≥ 80 % of them (PISF does not: its headings list several
    modules per line, so it keeps the old grouping); order and numbers kept (`number:` in MODULE → badge
    via `builder.module_tags`, unnumbered modules take the next numbers). Labelled arrows become layers
    only when solid and inside one module or layer-like (`_layer_like`); dashed non-loss = skip, a dashed
    back-arrow = dotted; `_clean` keeps `[…]`; symbolic dims (`N×45`); tensors never fold across modules;
    generic title part ("ARCHITECTURE FIGURE — CLASP …") dropped. `check_conversion` (elements / arrows /
    text lines; shown in the Import tab, CLI) — CLASP 46/46, 52/52, 82/82; PISF 67/67, 88/88, 126/126.
  - `views.is_formula`: parts joined by `·`/`;` judged separately; `name = number` is a setting, kept
    (`k = 8`, `λ = 0.01`) when equations are hidden.
  - Shapes: 130 (`shapes_more.py`: data / security / vision / training families); inference ignores
    `$…$`, text after `→`, and icons lose to a role noun at the end (`Top-k Retriever`). Gold updated:
    `answer.llm` += llm, `fe.stft`/`fe.mag` += spectrogram; rules 77/81.
  - Resize (canvas): `edits["size"] = {fig: {"group:<id>" | node: [w, h]}}`; `apply_edits` → `_resize` →
    `builder.place_figure` (layout with `sizes`; `_layout_group(want=)` re-flows to the width, spreads rows
    over extra height; `resize_node` grows boxes, min = auto size). SVG carries `data-box` / `data-kind`;
    editor.js handles e / s / se.
  - Palettes: 8–12 fills each (`styles._EXTRA_FILLS`, single-hue: in-between shades); editor shows 12 swatches.
  - Module-by-module is the default every session (UI forces it on load; every import level opens in it).
  - Overview: loss boxes sit just below what is above their spot (`_place_aside`), not below the whole figure.
  - LLM: qwen3.5:9b vs qwen2.5-coder:7b re-benchmarked (95 % vs 94 % final, 15.6 vs 8.8 s / prompt) →
    default stays qwen2.5-coder:7b (bench/RESULTS.md); bench skips prompts without gold (06).
- **2026-11-23 batch 5 (user report: OCG-Net spec `prompt/OCG.txt` gave 5 unlinked modules; Plan/Review skipped):**
  - Importer: `text` lines are no longer elements; they become `note:` lines of the module they describe
    (`_text_owner`: shared rare words, IDF-weighted; a text right after a text follows it; else the module of
    the element declared before it); default level only; split on wide spacing (`_text_parts`). Fallback
    grouping: an element in the main colour of a panel/bracket module and linked to it joins it (GAP after the
    Swin stages, τ maps after the C1 bracket). The check also lists prompt lint warnings. CLASP / PISF output
    unchanged (diffed).
  - MODULE `note:` (parser `Module.notes` → `Group.notes`): drawn at the bottom of the frame, wrapped at the
    frame width; a narrow frame widens up to `layout.NOTE_W` (200 pt, within the page); router + label
    placement avoid it; formula notes hidden when equations are off.
  - `views.is_formula`: `name = number` settings inside a longer line are removed before looking for a relation
    (`… HorizontalFlip p = 0.5` is a setting; `x = 3 + y` stays a formula).
  - UI: opening a diagram from History no longer copies its Creator / model / Review / vision settings
    (`APP_PREFS`, app.js); one-time reset (`ad.prefsFix`) because test diagrams saved with Creator/Review
    off had switched them off for the user (Plan shown struck out, no Review).
  - User decisions: keep author numbering with fallback; text → note under its module; colour + bracket grouping.
- **LAN access** (2026-11-20, user request): `server --lan` / `--host 0.0.0.0`,
  `start_lan.bat`; prints LAN URLs (`server.lan_addresses`). Default stays 127.0.0.1. No auth.
- **Open:** 05_rag All-in-one layout (module order, arrows wrapping round the
  left); output node of 06 overview drops to a second row (CLASP's M8 too: 8 columns do not fit
  7.16 in); vision model quality; resvg PNGs switch font for a line holding a glyph Liberation Serif lacks (∪).
- Windows verified on the owner's PC (Win 11, RTX 3050): setup.bat, tests,
  server, CLI renders. Port 8765 is in a Windows-reserved range there → server
  now falls back to the next free port (`server.find_free_port`).
- Benchmark lesson: after fixing keyword rules the rules alone score 94% and the
  LLM adds ~0 net on shapes; the bench set has been used for tuning, so judge
  real gains on a held-out set (M7).

## Run / test
```bat
setup.bat                       :: one time: .venv + packages + self-test
start.bat                       :: server at http://127.0.0.1:8765 and opens browser
.venv\Scripts\python -m pytest -q tests
.venv\Scripts\python -m archdiag.cli examples\01_hybrid_vit.txt --mode module --dpi 1200 --out out
.venv\Scripts\python bench\creator_bench.py   :: needs Ollama; ~2 min per model
.venv\Scripts\python -m archdiag.cli examples\06_multimodal_detr.txt --mode allinone --preset slide-16x9 --aspect 2:1 --out out
```
Tests never call Ollama (fake LLMs in `tests/test_creator.py`, `test_drafter.py`,
`test_validator.py`; pipeline tests pass `validator: off`). torch (CPU) is
installed by setup for From code; `tests/code_samples/` holds the traced models. Ollama/pulls
started from a Claude shell die when the session restarts — start Ollama via
`llm.ensure_running()` (detached) and long pulls with `Start-Process`.
Always run the tests and render the examples (look at the PNGs) after layout,
routing or shape changes — visual regressions don't show up in unit tests.

## User's decisions (do not change without asking)
| Topic | Decision |
| --- | --- |
| Hardware | RTX 3050 **8 GB**, 32 GB RAM, **Windows** |
| Domains | Deep learning first; later cloud, WSN, quantum circuits, cryptography (M6) |
| Typography | **Times New Roman, bold, large** — 10 / 9 / 8 pt at print size, min 8 pt; maths regular weight |
| Default size | **IEEE single column 3.5 in**; overview figure uses IEEE double column (7.16 in) |
| 2D/3D | (changed 2026-11-20) **auto: 3D only for C×D×H×W volumes** (`[dims=]` with ≥ 4 numbers), all else 2D; prompt `style_hint: 3d/flat` or the UI setting force one style; the Creator no longer decides |
| Module-by-module numbering | M1, M2, … badges; cross-module ports use the number, not the name |
| Emphasis | **only from the user** (`highlight:` in the prompt); the LLM never emphasises |
| Module-by-module | **separate file per module** + overview |
| DPI | exports 1000–2400, default **1200**; 150 DPI allowed for preview only |
| Auto-fix | allowed, silent, ≤ 3 rounds, every fix logged |
| Offline | required after one-time setup |
| Prompt writing | drafted by an LLM from the user's code |
| Exports | PPTX, SVG, PNG, PDF, JPEG (+ EPS, TikZ) + Download all |
| v2 | canvas editing started 2026-11-20: move boxes/frames, drag arrows, edit text, shape, colour (resize not yet) |
| Display defaults | tensors shown, equations hidden (user decision 2026-11-20) |
| Proposed modules | share one colour (user decision 2026-11-20) |
| Link boxes | square, just outside the module frame; text = module number only, one box per inner box + style (user decisions 2026-11-20) |
| Arrow weights | main flow bold 1.6 pt, skip dashed 1.1 pt, loss dotted 1.1 pt (user decision 2026-11-20) |
| Overview layout | may reorder / fold modules, bundle arrows, put loss links in outer lanes, widen gaps (user decision 2026-11-20) |
| UI icons | line icons + tooltips, no emojis (user decision 2026-11-20) |
| Module numbers | a spec's own numbering is kept (M2 … M8 in CLASP; the input record has no box) (user decision 2026-11-23) |
| Resize | dragging a module frame re-flows its content (user decision 2026-11-23) |
| Default mode | Module-by-module on every start and every import (user decision 2026-11-23) |
| Default LLM | qwen2.5-coder:7b kept after the Qwen 3.5 test (user asked for the best; tie on quality, 1.8× faster) |

## Architecture (archdiag/)
`prompt text → parser.py (AST + lint) → builder.py (IR figures per mode) →
layout.py (positions) → router.py (arrows + labels) → render.py (SVG) →
validate.py (checks) → export.py`; `pipeline.py` turns this into a stream of
events; `server.py` (FastAPI + WebSocket) + `web/` (plain JS, no build step).

Core rules:
- **The LLM never produces coordinates.** It may only choose shapes, labels,
  grouping and summaries; layout/routing/rendering stay deterministic code.
- All geometry is in **points at final print size** (canvas = preset width in
  inches × 72). Never shrink text to fit; wrap rows, abbreviate, or split.
- Every IR element carries `source_ids` back to the prompt (no hallucinated parts).
- Validator layers A–C (structure, geometry, colour) are code and blocking;
  LLM layers (D semantic, E vision) are advisory.
- Text widths come from Liberation Serif metrics (`archdiag/data/font_metrics.json`),
  metric-identical to Times New Roman. PNG via `resvg_py.svg_to_bytes(..., dpi=...)`
  (the `dpi` argument is required because the SVG size is in inches).

## M2 spec
Creator guards (keep): explicit `[shape=]` wins; LLM shape only if rule gave
`block` or same category; labels may only shorten (every word kept as ≥3-letter
prefix, no new numbers/words, no bare acronyms); style suggestion applies only
when the prompt has no `style_hint` (stored as `doc.meta["_creator_style"]`);
no LLM emphasis at all (user decision 2026-11-18); summary drops norm/act/dropout.

- Ollama for Windows; JSON-schema constrained output (`format=` Pydantic schema), temperature 0,
  re-validate every reply with Pydantic.
- Model: benchmark Qwen 3.5 9B, Qwen2.5-Coder 7B, Llama 3.1 8B (Q4_K_M) on the
  example set; best becomes default, others selectable.
- Creator: one short **plan** call (style, grouping, All-in-one summary), then one
  **enrich** call per module: pick a shape id from a shortlist of ~40 relevant
  shapes for each component, short labels (no emphasis — user decision). Keyword rules
  (`shapes.infer_shape`) remain the fallback when Ollama is unavailable.
- Draft from code (UI tab "From code"): local LLM runs `template.HELPER_PROMPT`;
  for PyTorch also an exact path via `torch.fx` / module introspection; cross-check
  the two and flag differences; lint before showing.
- Stream new step events (`plan`, `module:<id>`) to the UI step bar.
- Update `setup.ps1` to install/check Ollama and pull the chosen model.

## Later milestones
M3 Validator agent (contrast/grayscale/colour-blind checks, LLM semantic layer,
vision check, auto-fix, abbreviation legend) · M4 PDF (Playwright), PPTX
(python-pptx native shapes), EPS (Ghostscript), TikZ, captions, paper profiles ·
M5 Overview + insets mode, version diff/rollback UI · M6 domain packs + layouts
(circuit grid, protocol sequence, WSN topology) · M7 60-prompt evaluation set,
≥ 99% fidelity, offline test.

## Open follow-ups (defaults in use)
Bold maths → regular weight · overview on double column → yes · abbreviation
legend → inside figure · code framework → PyTorch.
