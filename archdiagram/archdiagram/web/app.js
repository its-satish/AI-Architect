/* ArchDiagram AI — browser UI (no build step, works offline). */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const SVGNS = "http://www.w3.org/2000/svg";

const state = {
  meta: null,
  settings: {},
  diagramId: null,
  figures: new Map(),      // id -> {title, kind, width, height, warnings, el}
  activeFig: null,
  zoom: "fit",
  ws: null,
  busy: false,
  queued: null,
  lintErrors: 0,
  history: [],
  edits: {},               // canvas edits of the open diagram (editor.js / archdiag/edits.py)
};

// ------------------------------------------------------------------ utils --
function store(k, v) { try { localStorage.setItem("ad." + k, JSON.stringify(v)); } catch (e) { /* storage may be unavailable */ } }
function recall(k, d) { try { const v = localStorage.getItem("ad." + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } }
function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
function esc(s) { return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
async function copyText(text) {
  try { if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); return true; } }
  catch (e) { /* fall back below */ }
  const ta = document.createElement("textarea");      // works on plain http (LAN access) too
  ta.value = text; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
  document.body.appendChild(ta); ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
  document.body.removeChild(ta);
  return ok;
}
function setStatus(text, busy = false) { const el = $("#status"); el.textContent = text; el.classList.toggle("busy", busy); }
function log(text, cls = "") {
  const d = document.createElement("div");
  d.className = cls;
  d.textContent = `${new Date().toLocaleTimeString()}  ${text}`;
  $("#dtab-log").prepend(d);
}
function ago(ts) {
  const s = Date.now() / 1000 - ts;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(ts * 1000).toLocaleDateString();
}

// ------------------------------------------------------------------- init --
async function init() {
  const meta = await (await fetch("/api/meta")).json();
  state.meta = meta;
  $("#version").textContent = "v" + meta.version;
  state.settings = Object.assign({}, meta.defaults, recall("settings", {}));
  state.settings.mode = "module";      // every session starts Module-by-module (user decision 2026-11-23)
  if (recall("prefsFix", 0) < 1) {     // one time: undo Creator/Review "off" picked up from test diagrams in History
    for (const k of APP_PREFS) state.settings[k] = meta.defaults[k];
    store("settings", state.settings); store("prefsFix", 1);
  }

  const preset = $("#preset");
  for (const [k, v] of Object.entries(meta.presets)) preset.add(new Option(`${v.name} — ${v.w} in`, k));
  for (const a of meta.aspects) $("#aspect").add(new Option(a === "auto" ? "Auto (fit content)" : `Aspect ${a}`, a));
  for (const d of meta.dpis) $("#dpi").add(new Option(d === 150 ? "150 DPI (preview)" : `${d} DPI`, d));
  $("#dpi").value = recall("dpi", 1200);
  for (const ex of meta.examples) $("#exampleSelect").add(new Option(ex.title, ex.file));
  $("#helperPrompt").textContent = meta.helper_prompt;

  const pal = $("#palettes");
  for (const [k, p] of Object.entries(meta.palettes)) {
    const b = document.createElement("button");
    b.className = "pal";
    b.dataset.id = k;
    b.title = `${p.name} (${p.kind === "single" ? "single shade" : "multi-colour"})`;
    b.innerHTML = `<span class="sw">${p.fills.map(f => `<i style="background:${f}"></i>`).join("")}</span><span class="n">${esc(p.name)}</span>`;
    b.onclick = () => { state.settings.palette = k; syncSettingsUI(); settingsChanged(); };
    pal.appendChild(b);
  }
  syncSettingsUI();
  bindSettings();
  loadLlmStatus();

  const prompt = $("#prompt");
  prompt.value = recall("prompt", meta.template);
  updateGutter([]);
  prompt.addEventListener("input", () => { updateGutter(); lintSoon(); store("prompt", prompt.value); });
  prompt.addEventListener("scroll", () => { $("#gutter").scrollTop = prompt.scrollTop; });
  prompt.addEventListener("keydown", e => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); generate(false); }
    if (e.key === "Tab") {
      e.preventDefault();
      const s = prompt.selectionStart;
      prompt.setRangeText("  ", s, prompt.selectionEnd, "end");
      prompt.dispatchEvent(new Event("input"));
    }
  });
  lint();

  $("#btnGenerate").onclick = () => generate(false);
  $("#btnTemplate").onclick = () => {
    if (prompt.value.trim() && !confirm("Replace the current prompt with the blank template?")) return;
    prompt.value = meta.template; prompt.dispatchEvent(new Event("input"));
  };
  $("#btnNew").onclick = newDiagram;
  $("#exampleSelect").onchange = async e => {
    const f = e.target.value;
    if (!f) return;
    const text = await (await fetch("/api/examples/" + encodeURIComponent(f))).text();
    newDiagram(false);
    prompt.value = text; prompt.dispatchEvent(new Event("input"));
    e.target.value = "";
    generate(false);
  };
  $("#btnCopyHelper").onclick = async () => {
    if (await copyText(meta.helper_prompt)) setStatus("Helper prompt copied");
    else { selectText($("#helperPrompt")); setStatus("Press Ctrl+C to copy"); }
  };
  $("#btnCopyTemplate").onclick = async () => {
    const ok = await copyText(meta.convert_prompt);
    setStatus(ok ? "Template copied — paste it into any LLM, then add the text to convert at the end"
                 : "Copy failed — your browser blocked the clipboard");
    log(ok ? `copied the format guide + template (${meta.convert_prompt.split("\n").length} lines)` : "copy failed",
        ok ? "" : "warning");
  };
  // the right settings panel can be hidden for more canvas space (remembered)
  const setSettingsHidden = hidden => {
    $(".app").classList.toggle("no-settings", hidden);
    $("#btnSettings").classList.toggle("active", !hidden);
    store("settingsHidden", hidden);
    requestAnimationFrame(() => { applyZoom(); updatePagePreview(); });
  };
  setSettingsHidden(recall("settingsHidden", false));
  $("#btnSettings").onclick = () => setSettingsHidden(!$(".app").classList.contains("no-settings"));
  $("#btnDraft").onclick = draftFromCode;
  $("#btnCodeFile").onclick = () => $("#codeFile").click();
  $("#codeFile").onchange = async e => { const f = e.target.files[0]; if (f) $("#code").value = await f.text(); e.target.value = ""; };
  $("#code").value = recall("code", "");
  $("#code").oninput = debounce(() => store("code", $("#code").value), 400);
  $("#inputShape").value = recall("inputShape", "");
  $("#inputShape").oninput = () => store("inputShape", $("#inputShape").value);
  $$(".editor-pane .tab").forEach(t => t.onclick = () => {
    $$(".editor-pane .tab").forEach(x => x.classList.toggle("active", x === t));
    $("#tab-prompt").classList.toggle("hidden", t.dataset.tab !== "prompt");
    $("#tab-draft").classList.toggle("hidden", t.dataset.tab !== "draft");
    $("#tab-import").classList.toggle("hidden", t.dataset.tab !== "import");
  });
  $("#btnImport").onclick = importSpec;
  $("#btnSpecFile").onclick = () => $("#specFile").click();
  $("#specFile").onchange = async e => {
    const f = e.target.files[0];
    if (f) { $("#specText").value = await f.text(); state.specName = f.name; store("specText", $("#specText").value); }
    e.target.value = "";
  };
  $("#specText").value = recall("specText", "");
  $("#specText").oninput = debounce(() => { state.specName = ""; store("specText", $("#specText").value); }, 400);
  $$(".drawer .tab").forEach(t => t.onclick = () => {
    $$(".drawer .tab").forEach(x => x.classList.toggle("active", x === t));
    $("#dtab-report").classList.toggle("hidden", t.dataset.dtab !== "report");
    $("#dtab-log").classList.toggle("hidden", t.dataset.dtab !== "log");
  });
  $("#drawerToggle").onclick = () => {
    const c = $("#drawer").classList.toggle("collapsed");
    $("#drawerToggle").innerHTML = icon(c ? "up" : "down");
    applyZoom();
  };
  $("#zoomIn").onclick = () => setZoom(curZoom() * 1.25);
  $("#zoomOut").onclick = () => setZoom(curZoom() / 1.25);
  $("#zoomFit").onclick = () => setZoom("fit");
  $("#btnResetLayout").onclick = () => edResetFigure();
  $("#zoom100").onclick = () => setZoom(1);
  window.addEventListener("resize", debounce(() => { applyZoom(); updatePagePreview(); }, 80));
  $$(".exports .btn").forEach(b => b.onclick = () => exportFmt(b.dataset.fmt));
  $("#btnAll").onclick = exportAll;
  $("#btnPreview").onclick = previewPng;
  $("#historySearch").oninput = renderHistory;
  $("#dpi").onchange = () => store("dpi", +$("#dpi").value);
  updateExportButtons();
  updatePagePreview();
  await loadHistory();
  const last = recall("diagramId", null);
  if (last && state.history.some(h => h.id === last)) openDiagram(last);
}

// ------------------------------------------------------------ from code --
async function draftFromCode() {
  const code = $("#code").value;
  const box = $("#draftResult");
  if (!code.trim()) { box.innerHTML = '<p class="warn">Paste some code first.</p>'; return; }
  $("#btnDraft").disabled = true;
  setStatus("Drafting from code…", true);
  box.innerHTML = '<p class="muted">Tracing and asking the local model… (10–60 s)</p>';
  try {
    const r = await fetch("/api/draft", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code, input_shape: $("#inputShape").value, model: $("#model").value,
                             use_llm: $("#creator").value !== "off", independent: $("#independent").checked }) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || r.statusText);
    state.draft = d;
    const steps = d.steps.filter(s => s.status !== "running").map(s =>
      `<li class="${s.status}">${esc(s.step)}: ${esc(s.status)}${s.ms ? " · " + (s.ms / 1000).toFixed(1) + " s" : ""}${s.note ? " — " + esc(s.note) : ""}</li>`).join("");
    const errs = l => (l || []).filter(i => i.severity === "error").length;
    const card = (key, title) => {
      const text = d[key];
      if (!text) return `<div class="draft-card off"><b>${title}</b><p class="muted">${esc(d[key + "_error"] || "not available")}</p></div>`;
      const rec = d.recommended === key ? ' <span class="badge">recommended</span>' : "";
      return `<div class="draft-card"><b>${title}</b>${rec}<p class="muted">${text.split("\n").length} lines · ${errs(d[key + "_lint"])} lint error(s)</p>
        <button class="btn${d.recommended === key ? " primary" : ""}" data-use="${key}">Use this draft</button></div>`;
    };
    const diffs = d.diffs.length ? `<p><b>Cross-check:</b></p><ul class="diffs">${d.diffs.map(x => `<li class="warn">${esc(x)}</li>`).join("")}</ul>`
      : (d.exact && d.llm && !errs(d.llm_lint) ? '<p class="ok">Cross-check: both drafts have the same layers.</p>' : "");
    const pol = (d.polish || []).length ? `<p class="muted">LLM naming: ${d.polish.map(esc).join(" · ")}</p>` : "";
    const st = d.stats && d.stats.model ? `<p class="muted">${esc(d.stats.model)}: ${d.stats.modules} modules, ${d.stats.components} layers, ${(d.stats.parameters / 1e6).toFixed(2)} M parameters</p>` : "";
    box.innerHTML = `<ul class="draft-steps">${steps}</ul>${st}<div class="draft-cards">${card("exact", "Exact (torch.fx)")}${card("llm", "LLM draft" + (d.model ? " · " + esc(d.model) : ""))}</div>${diffs}${pol}`;
    box.querySelectorAll("[data-use]").forEach(b => b.onclick = () => useDraft(d[b.dataset.use]));
    setStatus("Draft ready");
    log(`Draft from code: recommended ${d.recommended || "none"}; ${d.diffs.length} cross-check difference(s)`);
  } catch (e) {
    box.innerHTML = `<p class="warn">Drafting failed: ${esc(e.message)}</p>`;
    setStatus("Drafting failed");
  } finally { $("#btnDraft").disabled = false; }
}

// ------------------------------------------------------------ import spec --
const LEVEL_INFO = {
  default: "Every element: tensors as boxes, all label lines as captions",
  medium: "Tensors folded into their layer as dims; All-in-one shows ≤ 5 parts per module",
  small: "One box per module, no losses",
};

async function importSpec() {
  const text = $("#specText").value;
  const box = $("#importResult");
  if (!text.trim()) { box.innerHTML = '<p class="warn">Paste a figure spec first.</p>'; return; }
  try {
    const r = await fetch("/api/import", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, name: state.specName || "", highlight: $("#specHighlight").checked }) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || r.statusText);
    const errs = l => (l || []).filter(i => i.severity === "error").length;
    const warns = l => (l || []).filter(i => i.severity === "warning").length;
    const cards = d.levels.map(lv => {
      const s = d.suggested[lv];
      const n = (d[lv].match(/^## MODULE /gm) || []).length;
      return `<div class="draft-card"><b>${lv[0].toUpperCase() + lv.slice(1)}</b>
        <p class="muted">${esc(LEVEL_INFO[lv])}</p>
        <p class="muted">${n} module(s) · ${d[lv].split("\n").length} lines · ${errs(d.lint[lv])} error(s), ${warns(d.lint[lv])} warning(s)<br>
          opens as ${esc(s.mode === "module" ? "Module-by-module" : "All-in-one")}, ${esc(state.meta.presets[s.preset] ? state.meta.presets[s.preset].name : s.preset)}</p>
        <button class="btn${lv === "default" ? " primary" : ""}" data-level="${lv}">Use this</button></div>`;
    }).join("");
    const notes = d.notes.length ? `<ul class="diffs">${d.notes.map(x => `<li class="warn">${esc(x)}</li>`).join("")}</ul>` : "";
    let check = "";
    if (d.check) {          // is everything the spec draws in the default prompt?
      const c = d.check, ok = !c.problems.length;
      const n = k => `${c[k][0]}/${c[k][1]}`;
      check = `<p class="${ok ? "ok" : "warn"}">${icon(ok ? "check" : "alert")} Check (default level): ${n("elements")} elements,
        ${n("arrows")} arrows, ${n("texts")} text lines kept as written${ok ? "" : ` — ${c.problems.length} problem(s)`}</p>` +
        (ok ? "" : `<ul class="diffs">${c.problems.map(x => `<li class="warn">${esc(x)}</li>`).join("")}</ul>`);
    }
    box.innerHTML = `${check}<div class="draft-cards">${cards}</div>${notes}`;
    box.querySelectorAll("[data-level]").forEach(b => b.onclick = () => {
      const s = d.suggested[b.dataset.level];
      Object.assign(state.settings, { mode: s.mode, preset: s.preset });
      store("settings", state.settings);
      syncSettingsUI();
      useDraft(d[b.dataset.level]);
    });
    setStatus("Spec converted");
    log(`Import spec: ${d.levels.length} levels, ${d.notes.length} note(s)`);
  } catch (e) {
    box.innerHTML = `<p class="warn">Import failed: ${esc(e.message)}</p>`;
    setStatus("Import failed");
  }
}

function useDraft(text) {
  newDiagram(false);
  const ed = $("#prompt");
  ed.value = text; ed.dispatchEvent(new Event("input"));
  $$(".editor-pane .tab")[0].click();
  generate(false);
}

function selectText(el) { const r = document.createRange(); r.selectNodeContents(el); const s = getSelection(); s.removeAllRanges(); s.addRange(r); }

// --------------------------------------------------------------- settings --
const APP_PREFS = ["creator", "model", "validator", "vision"];   // not taken from an opened diagram
const SETTING_IDS = { mode: "mode", style: "style", preset: "preset", aspect: "aspect", colorBy: "color_by",
  textScale: "text_scale", legend: "legend", wrap: "wrap", creator: "creator", model: "model", validator: "validator", vision: "vision" };

async function loadLlmStatus() {
  let st;
  try { st = await (await fetch("/api/llm/status")).json(); } catch (e) { return; }
  const sel = $("#model");
  const keep = state.settings.model || "";
  sel.innerHTML = "";
  sel.add(new Option(`Default (${st.default})`, ""));
  for (const m of st.models) sel.add(new Option(m + (st.candidates.includes(m) ? "" : " (not benchmarked)"), m));
  if (keep && !st.models.includes(keep)) sel.add(new Option(`${keep} (not installed)`, keep));
  sel.value = keep;
  const el = $("#llmStatus");
  if (!st.available) {
    el.innerHTML = `<span style="color:var(--warn)">Ollama is not running</span> — keyword rules are used. Start Ollama (or run setup.bat) and reload.`;
  } else if (!st.models.length) {
    el.innerHTML = `<span style="color:var(--warn)">No model installed</span> — run <code>ollama pull ${esc(st.default)}</code>.`;
  } else {
    el.innerHTML = `<span style="color:var(--ok)">Ollama ${esc(st.version)} ready</span> · ${st.models.length} model(s). The LLM never places anything; it only picks shapes and short labels.`;
  }
  setTimeout(loadLlmStatus, st.available ? 60000 : 10000);
}

function syncSettingsUI() {
  for (const [id, key] of Object.entries(SETTING_IDS)) $("#" + id).value = String(state.settings[key]);
  $("#overviewDouble").checked = !!state.settings.overview_double;
  $("#optTensors").checked = state.settings.tensors !== false;
  $("#optEquations").checked = !!state.settings.equations;
  $$(".pal").forEach(b => b.classList.toggle("active", b.dataset.id === state.settings.palette));
  $("#overviewDouble").closest("label").classList.toggle("hidden", state.settings.mode !== "module");
}

function bindSettings() {
  for (const [id, key] of Object.entries(SETTING_IDS)) {
    $("#" + id).onchange = e => {
      state.settings[key] = key === "text_scale" ? +e.target.value : e.target.value;
      syncSettingsUI(); settingsChanged();
    };
  }
  $("#overviewDouble").onchange = e => { state.settings.overview_double = e.target.checked; settingsChanged(); };
  $("#optTensors").onchange = e => { state.settings.tensors = e.target.checked; settingsChanged(); };
  $("#optEquations").onchange = e => { state.settings.equations = e.target.checked; settingsChanged(); };
}

const settingsChanged = debounce(() => {
  store("settings", state.settings);
  updatePagePreview();
  if (state.diagramId && state.lintErrors === 0) generate(true);
}, 250);

// ------------------------------------------------------------------- lint --
const lintSoon = debounce(lint, 350);
async function lint() {
  const res = await fetch("/api/lint", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt: $("#prompt").value }) });
  showIssues((await res.json()).issues);
}

function showIssues(issues) {
  state.lintErrors = issues.filter(i => i.severity === "error").length;
  $("#btnGenerate").disabled = state.lintErrors > 0;
  const box = $("#lint");
  if (!issues.length) { box.innerHTML = `<div class="ok">${icon("check")} Prompt is valid</div>`; updateGutter([]); return; }
  box.innerHTML = issues.map(i => `<div class="item ${i.severity}" data-line="${i.line}">
      <span class="ln">line ${i.line}</span><span class="sev">${i.severity}</span><span>${esc(i.message)}</span></div>`).join("");
  $$(".item", box).forEach(el => el.onclick = () => gotoLine(+el.dataset.line));
  updateGutter(issues);
}

function updateGutter(issues) {
  if (issues) state.issueLines = issues;
  const marks = new Map();
  for (const i of state.issueLines || []) if (!marks.has(i.line) || i.severity === "error") marks.set(i.line, i.severity);
  const n = $("#prompt").value.split("\n").length;
  let html = "";
  for (let k = 1; k <= n; k++) {
    const m = marks.get(k);
    html += m ? `<span class="${m[0]}">${k}</span>\n` : `${k}\n`;
  }
  $("#gutter").innerHTML = html;
  $("#gutter").scrollTop = $("#prompt").scrollTop;
}

function gotoLine(line) {
  const ta = $("#prompt");
  const lines = ta.value.split("\n");
  let start = 0;
  for (let k = 0; k < line - 1 && k < lines.length; k++) start += lines[k].length + 1;
  const end = start + (lines[line - 1] || "").length;
  $$(".editor-pane .tab")[0].click();
  ta.focus();
  ta.setSelectionRange(start, end);
  const lh = parseFloat(getComputedStyle(ta).lineHeight) || 19;
  ta.scrollTop = Math.max(0, (line - 4) * lh);
}

// --------------------------------------------------------------- generate --
function socket() {
  return new Promise((resolve, reject) => {
    if (state.ws && state.ws.readyState === 1) return resolve(state.ws);
    const ws = new WebSocket(`ws://${location.host}/ws/generate`);
    ws.onopen = () => { state.ws = ws; resolve(ws); };
    ws.onerror = () => reject(new Error("cannot reach the local server"));
    ws.onclose = () => { state.ws = null; if (state.busy) { state.busy = false; setStatus("Connection lost"); } };
    ws.onmessage = e => handle(JSON.parse(e.data));
  });
}

async function generate(replace) {
  if (state.lintErrors) { setStatus("Fix the prompt errors first"); return; }
  const msg = { action: "generate", prompt: $("#prompt").value, settings: state.settings,
    diagram_id: state.diagramId, replace: !!replace, animate: !replace, edits: state.edits };
  if (state.busy) { state.queued = msg; return; }
  state.busy = true;
  state._runStarted = false;
  resetSteps();
  setStatus(replace ? "Updating…" : "Generating…", true);
  try { (await socket()).send(JSON.stringify(msg)); }
  catch (err) { state.busy = false; setStatus(err.message); }
}

function resetSteps() {
  $$("#steps li.mod").forEach(li => li.remove());
  $$("#steps li").forEach(li => li.className = "");
}

function stepItem(ev) {
  let li = $(`#steps li[data-step="${CSS.escape(ev.step)}"]`);
  if (!li && ev.step.startsWith("module:")) {          // Creator: one step per module, before Layout
    li = document.createElement("li");
    li.dataset.step = ev.step;
    const tag = ev.tag || "M" + ($$('#steps li[data-step^="module:"]').length + 1);   // same numbering as the figures
    li.textContent = tag;
    li.title = `Creator: ${tag} · ${ev.label || ev.step.slice(7)}`;
    $("#steps").insertBefore(li, $('#steps li[data-step="layout"]'));
  }
  return li;
}

function handle(ev) {
  switch (ev.type) {
    case "step": {
      const li = stepItem(ev);
      if (li) {
        li.className = ev.status + (ev.step.startsWith("module:") ? " mod" : "");
        if (ev.status === "running") li.scrollIntoView({ block: "nearest", inline: "nearest" });   // keep the live step visible
        if (ev.note) li.title = (li.dataset.step.startsWith("module:") ? li.title.split(" — ")[0] + " — " : "") + ev.note;
      }
      if (ev.status === "done") log(`${ev.label || ev.step} done (${ev.ms} ms)` + (ev.note ? ` — ${ev.note}` : ""));
      if (ev.status === "fallback") log(`${ev.label || ev.step}: ${ev.note || "fallback"} — keyword rules used`, "warning");
      break;
    }
    case "creator": {
      log(`Creator (${ev.model}): ${ev.applied} change(s) applied, ${ev.log.length - ev.applied} suggestion(s) not applied`);
      for (const x of ev.log.slice().reverse()) {
        const what = `${x.element || x.step} ${x.field}: ${x.old || "—"} → ${x.new || "—"} (${x.reason})`;
        log((x.applied ? "Applied: " : "Not applied: ") + what, x.applied ? "" : "muted");
      }
      break;
    }
    case "lint": showIssues(ev.issues); break;
    case "error": setStatus(ev.message); log(ev.message, "error"); break;
    case "figure_start": startFigure(ev); break;
    case "element": addElement(ev); break;
    case "figure_done": {
      const f = state.figures.get(ev.figure);
      if (f) { f.warnings = ev.warnings || []; f.groups = ev.groups || {}; edBindFigure(ev.figure); renderTabs(); if (state.activeFig === ev.figure) showWarnings(); }
      break;
    }
    case "report": showReport(ev.report); break;
    case "review": {
      state.review = ev.issues || [];
      log(`Review (${ev.model || "no model"}${ev.vision_model ? " + " + ev.vision_model : ""}): ${state.review.length} advisory note(s)` + (ev.note ? ` — ${ev.note}` : ""));
      for (const i of state.review) log(`[${i.layer}] ${i.element}: ${i.message}`, "muted");
      if (state.report) showReport(state.report);
      break;
    }
    case "saved":
      if (state.diagramId !== ev.diagram_id) { ED.undo = []; ED.redo = []; }
      state.diagramId = ev.diagram_id;
      store("diagramId", ev.diagram_id);
      $("#docTitle").textContent = ev.title;
      log(`saved as version ${ev.version}`);
      loadHistory();
      break;
    case "done":
      state.busy = false;
      if (state.queued) { const q = state.queued; state.queued = null; state.busy = true; state._runStarted = false; resetSteps(); state.ws.send(JSON.stringify(q)); }
      else setStatus("Ready");
      updateExportButtons();
      break;
  }
}

function clearFigures() {
  edSelect(null);
  state.figures.clear();
  $("#stage").innerHTML = "";
  $("#figTabs").innerHTML = "";
  $("#emptyState").classList.remove("hidden");
  updatePagePreview();
}

// ----------------------------------------------------------- page preview --
// Before the first Generate the canvas shows the page the figure will get at the chosen
// size preset / height, at print size (scaled down only when it does not fit).
function updatePagePreview() {
  const box = $("#pagePreview");
  if (!box || !state.meta || $("#emptyState").classList.contains("hidden")) return;
  const s = state.settings;
  const p = state.meta.presets[s.preset] || { w: 3.5, name: s.preset };
  const m = /^(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)$/.exec(s.aspect || "");
  const hIn = m ? p.w * +m[2] / +m[1] : null;
  const c = $("#canvas");
  const pxW = p.w * 96, pxH = (hIn || p.w / 1.6) * 96;
  const k = Math.max(0.1, Math.min(1, (c.clientWidth - 48) / pxW, (c.clientHeight - 130) / pxH));
  box.style.width = (pxW * k).toFixed(1) + "px";
  box.style.height = (pxH * k).toFixed(1) + "px";
  box.classList.toggle("auto-h", !hIn);
  $("#pageDim").textContent = `${p.w.toFixed(2)} in × ${hIn ? hIn.toFixed(2) + " in" : "auto height"}`;
  const mode = s.mode === "module"
    ? "Module-by-module" + (s.overview_double && s.preset === "ieee-1col" ? " · overview 7.16 in" : "")
    : "All-in-one";
  $("#pageSub").textContent = `${p.name} · ${mode} · ${k < 0.999 ? "shown at " + Math.round(k * 100) + "%" : "actual size"}`;
}

function startFigure(ev) {
  if (!state._runStarted) { state.wantFig = state.activeFig; clearFigures(); state._runStarted = true; }
  const sheet = document.createElement("div");
  sheet.className = "sheet hidden";
  sheet.dataset.fig = ev.figure;
  const svg = parseSvg(ev.open + "</svg>");
  sheet.appendChild(svg);
  $("#stage").appendChild(sheet);
  state.figures.set(ev.figure, { title: ev.title, kind: ev.kind, width: ev.width, height: ev.height, warnings: [], el: sheet, svg });
  $("#emptyState").classList.add("hidden");
  if (state.figures.size === 1 || ev.figure === state.wantFig) showFigure(ev.figure);
  renderTabs();
}

function addElement(ev) {
  const f = state.figures.get(ev.figure);
  if (!f) return;
  const doc = new DOMParser().parseFromString(`<svg xmlns="${SVGNS}">${ev.svg}</svg>`, "image/svg+xml");
  const node = doc.documentElement.firstElementChild;
  if (!node) return;
  const el = document.importNode(node, true);
  f.svg.appendChild(el);
}

function parseSvg(text) {
  const doc = new DOMParser().parseFromString(text, "image/svg+xml");
  return document.importNode(doc.documentElement, true);
}

function jumpToSource(src) {
  const m = /line (\d+)/.exec(src || "");
  if (m) gotoLine(+m[1]);
}

function renderTabs() {
  const tabs = $("#figTabs");
  tabs.innerHTML = "";
  const sel = $("#exportFigure");
  const prev = sel.value;
  sel.innerHTML = `<option value="all">All figures</option>`;
  for (const [id, f] of state.figures) {
    const b = document.createElement("button");
    b.className = "figtab" + (id === state.activeFig ? " active" : "");
    const label = f.kind === "overview" ? "Overview" : (f.kind === "allinone" ? "All-in-one" : f.title);
    b.innerHTML = esc(label) + (f.warnings.length ? `<span class="warn-dot" title="${f.warnings.length} warning(s)"></span>` : "");
    b.onclick = () => showFigure(id);
    tabs.appendChild(b);
    sel.add(new Option(label, id));
  }
  if ([...sel.options].some(o => o.value === prev)) sel.value = prev;
}

function showFigure(id) {
  if (state.activeFig !== id) edSelect(null);
  state.activeFig = id;
  for (const [fid, f] of state.figures) f.el.classList.toggle("hidden", fid !== id);
  $$(".figtab").forEach((b, k) => b.classList.toggle("active", [...state.figures.keys()][k] === id));
  applyZoom();
  showWarnings();
  edUpdateButtons();
}

function showWarnings() {
  $$(".fig-warn").forEach(e => e.remove());
  const f = state.figures.get(state.activeFig);
  if (!f || !f.warnings.length) return;
  const d = document.createElement("div");
  d.className = "fig-warn";
  d.textContent = " " + f.warnings.join(" · ");
  d.insertAdjacentHTML("afterbegin", icon("alert"));
  $("#canvas").appendChild(d);
}

// ------------------------------------------------------------------- zoom --
function naturalPx(f) { return { w: f.width / 72 * 96, h: f.height / 72 * 96 }; }
function curZoom() {
  const f = state.figures.get(state.activeFig);
  if (!f) return 1;
  return state.zoom === "fit" ? fitZoom(f) : state.zoom;
}
function fitZoom(f) {
  const c = $("#canvas");
  const n = naturalPx(f);
  return Math.max(0.2, Math.min((c.clientWidth - 48) / n.w, (c.clientHeight - 48) / n.h, 4));
}
function setZoom(z) { state.zoom = z === "fit" ? "fit" : Math.max(0.2, Math.min(8, z)); applyZoom(); }
function applyZoom() {
  const f = state.figures.get(state.activeFig);
  if (!f) return;
  const z = curZoom();
  const n = naturalPx(f);
  f.svg.setAttribute("width", (n.w * z).toFixed(1));
  f.svg.setAttribute("height", (n.h * z).toFixed(1));
  setStatusZoom(z);
}
function setStatusZoom(z) { $("#zoom100").textContent = Math.round(z * 100) + "%"; }

// ----------------------------------------------------------------- report --
function showReport(r) {
  if (state.report !== r) state.review = [];
  state.report = r;
  const good = r.errors === 0;
  $("#fidelity").innerHTML = `Fidelity <b class="${r.fidelity >= 99 && good ? "good" : "bad"}">${r.fidelity}%</b>
    (${r.found}/${r.expected} prompt elements drawn) · ${r.errors} error(s) · ${r.warnings} warning(s)`;
  const body = $("#dtab-report");
  const fixes = (r.fixes || []).map(x => `<div class="row info"><span class="k">auto-fix ${x.round}</span><span>${esc(x.change)} — ${x.applied ? "applied" : "no improvement, kept"} (${esc(x.before)} → ${esc(x.after)})</span></div>`).join("");
  const review = (state.review || []).map(i => `<div class="row advisory"><span class="k">${i.layer === "E" ? "vision" : "semantic"}</span><span>${esc(i.element)}: ${esc(i.message)}</span></div>`).join("");
  const rows = r.issues.map(i => `<div class="row ${i.severity}"><span class="k">${esc(i.rule)}</span><span>${esc(i.message)}</span></div>`).join("");
  const pass = r.errors === 0 && r.warnings === 0 ? `<p style="color:var(--ok)">${icon("check")} All blocking checks passed: every element from the prompt is drawn, no overlaps, no arrow crosses a box, text ≥ 8 pt, contrast ≥ 4.5:1.</p>` : "";
  body.innerHTML = pass + rows + fixes + review;
}

// ---------------------------------------------------------------- history --
async function loadHistory() {
  state.history = await (await fetch("/api/diagrams")).json();
  renderHistory();
}

function renderHistory() {
  const q = $("#historySearch").value.toLowerCase();
  const ul = $("#historyList");
  ul.innerHTML = "";
  const items = state.history.filter(h => h.title.toLowerCase().includes(q));
  if (!items.length) { ul.innerHTML = `<li class="empty-h">${q ? "No match" : "Nothing saved yet"}</li>`; return; }
  for (const h of items) {
    const li = document.createElement("li");
    li.className = h.id === state.diagramId ? "active" : "";
    li.innerHTML = `<img alt="" src="/api/diagrams/${h.id}/thumb.svg?u=${h.updated}">
      <div><div class="t" title="${esc(h.title)}">${esc(h.title)}</div>
      <div class="m">${h.mode === "allinone" ? "All-in-one" : "Module-by-module"} · ${ago(h.updated)} · v${h.versions}</div></div>
      <div class="acts"><button data-a="dup" title="Duplicate">${icon("copy")}</button><button data-a="del" title="Delete">${icon("close")}</button></div>`;
    li.onclick = e => {
      const a = e.target.dataset.a;
      if (a === "del") { e.stopPropagation(); deleteDiagram(h); return; }
      if (a === "dup") { e.stopPropagation(); duplicateDiagram(h); return; }
      openDiagram(h.id);
    };
    ul.appendChild(li);
  }
}

async function openDiagram(id) {
  const r = await fetch("/api/diagrams/" + id);
  if (!r.ok) return;
  const d = await r.json();
  if (state.diagramId !== id) { ED.undo = []; ED.redo = []; }
  state.diagramId = id;
  state.edits = d.edits || {};
  store("diagramId", id);
  $("#prompt").value = d.prompt;
  store("prompt", d.prompt);
  updateGutter([]);
  lint();
  // the diagram brings its look; the LLM steps (Creator, Review, model) stay the user's own choice
  const own = Object.fromEntries(APP_PREFS.map(k => [k, state.settings[k]]));
  state.settings = Object.assign({}, state.meta.defaults, d.settings, own);
  store("settings", state.settings);
  syncSettingsUI();
  clearFigures();
  for (const f of d.figures) {
    const sheet = document.createElement("div");
    sheet.className = "sheet hidden";
    const svg = parseSvg(f.svg);
    sheet.appendChild(svg);
    $("#stage").appendChild(sheet);
    state.figures.set(f.id, { title: f.title, kind: f.kind, width: f.width, height: f.height, warnings: f.warnings,
                              groups: f.groups || {}, el: sheet, svg });
    edBindFigure(f.id);
  }
  $("#emptyState").classList.toggle("hidden", state.figures.size > 0);
  state.activeFig = d.figures.length ? d.figures[0].id : null;
  renderTabs();
  if (state.activeFig) showFigure(state.activeFig);
  $("#docTitle").textContent = d.title;
  renderHistory();
  updateExportButtons();
  setStatus(`Opened “${d.title}” (version ${d.version})`);
}

async function deleteDiagram(h) {
  if (!confirm(`Delete “${h.title}” and all its versions? This cannot be undone.`)) return;
  await fetch("/api/diagrams/" + h.id, { method: "DELETE" });
  if (state.diagramId === h.id) newDiagram(false);
  loadHistory();
}

async function duplicateDiagram(h) {
  const r = await (await fetch(`/api/diagrams/${h.id}/duplicate`, { method: "POST" })).json();
  await loadHistory();
  openDiagram(r.diagram_id);
}

function newDiagram(resetPrompt = true) {
  state.diagramId = null;
  state.edits = {};
  ED.undo = []; ED.redo = [];
  store("diagramId", null);
  clearFigures();
  state.activeFig = null;
  $("#docTitle").textContent = "New diagram";
  $("#fidelity").textContent = "";
  $("#dtab-report").innerHTML = `<p class="muted">Generate a diagram to see the checks.</p>`;
  if (resetPrompt) { $("#prompt").value = state.meta.template; $("#prompt").dispatchEvent(new Event("input")); }
  renderHistory();
  updateExportButtons();
}

// ---------------------------------------------------------------- exports --
function updateExportButtons() {
  const has = !!state.diagramId && state.figures.size > 0;
  $$(".exports .btn").forEach(b => { b.disabled = !has; });
  $("#btnAll").disabled = !has;
  $("#btnPreview").disabled = !has;
}

async function download(url) {
  setStatus("Exporting…", true);
  try {
    const r = await fetch(url);
    if (!r.ok) {
      let msg = r.statusText;
      try { msg = (await r.json()).error || msg; } catch (e) { /* not JSON */ }
      setStatus("Export failed: " + msg); log("export failed: " + msg, "error");
      return;
    }
    const cd = r.headers.get("Content-Disposition") || "";
    const m = /filename\*=UTF-8''([^;]+)/.exec(cd);
    const name = m ? decodeURIComponent(m[1]) : "diagram";
    const blob = await r.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    setStatus("Saved " + name); log("exported " + name);
  } finally { $("#status").classList.remove("busy"); }
}

function exportFmt(fmt) {
  if (!state.diagramId) return;
  const dpi = $("#dpi").value, fig = $("#exportFigure").value;
  download(`/api/diagrams/${state.diagramId}/export?fmt=${fmt}&dpi=${dpi}&figure=${encodeURIComponent(fig)}`);
}
function exportAll() {
  if (!state.diagramId) return;
  download(`/api/diagrams/${state.diagramId}/export_all?dpi=${$("#dpi").value}`);
}
function previewPng() {
  if (!state.diagramId || !state.activeFig) return;
  window.open(`/api/diagrams/${state.diagramId}/export?fmt=png&dpi=150&inline=1&figure=${encodeURIComponent(state.activeFig)}`, "_blank");
}

init().catch(err => { setStatus("Could not start: " + err.message); console.error(err); });
