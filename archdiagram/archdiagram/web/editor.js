/* ArchDiagram AI — canvas editing (v2).
 *
 * Click: select (and jump to the prompt line) · drag a box or a module frame: move it ·
 * drag the handles of a selected module frame / module box: resize it (its content re-flows) ·
 * drag an arrow: move that segment (the arrow is then pinned) · drag an arrow's end onto another
 * side of its box: the arrow leaves / enters there · double-click: edit the text (written into the
 * prompt) · toolbar: text, shape, colour, reset · Ctrl+Z / Ctrl+Y: undo / redo · arrow keys: nudge.
 *
 * Layout edits are an overlay stored with the diagram (archdiag/edits.py): the server applies them
 * on top of the automatic layout, re-routes the arrows and every export uses the result.
 */
"use strict";

const ED = { sel: null, drag: null, undo: [], redo: [], busy: false };

function edClone(x) { return JSON.parse(JSON.stringify(x || {})); }
function edEmpty(e) { return !e || !Object.keys(e).some(k => e[k] && Object.keys(e[k]).length); }

function svgPt(svg, ev) {
  const p = svg.createSVGPoint();
  p.x = ev.clientX; p.y = ev.clientY;
  return p.matrixTransform(svg.getScreenCTM().inverse());
}
function elInfo(el) {
  const m = /^(node|group|edge|label)-(.*)$/.exec(el.id || "");
  return m ? { kind: m[1], id: m[2] } : null;
}
function edgePts(el) {
  return (el.dataset.pts || "").trim().split(/\s+/).filter(Boolean).map(p => p.split(",").map(Number));
}

// ------------------------------------------------------------ binding --
function edBindFigure(fid) {
  const f = state.figures.get(fid);
  if (!f) return;
  const svg = f.svg;
  svg.classList.add("editable");
  // wide invisible strokes so thin arrows are easy to grab
  svg.querySelectorAll("g.ad-edge").forEach(g => {
    if (g.querySelector(".hit") || !g.dataset.from) return;
    const line = g.querySelector("path");
    if (!line) return;
    const hit = document.createElementNS(SVGNS, "path");
    hit.setAttribute("d", "M " + edgePts(g).map(p => p.join(" ")).join(" L "));
    hit.setAttribute("class", "hit");
    g.appendChild(hit);
  });
  if (svg._edBound) return;
  svg._edBound = true;
  svg.addEventListener("pointerdown", ev => edDown(fid, ev));
  svg.addEventListener("dblclick", ev => {
    const el = ev.target.closest(".ad-node, .ad-group, .ad-edge, .ad-label");
    if (el) edEditText(fid, el);
  });
}

// ------------------------------------------------------------ pointer --
function edDown(fid, ev) {
  if (ev.button !== 0 || !state.diagramId || state.busy) return;
  const f = state.figures.get(fid);
  const h = ev.target.closest(".ed-handle");
  if (h && ED.sel) {                                 // resize a module frame / box
    ED.drag = { fid, resize: h.dataset.dir, el: ED.sel.el, info: ED.sel.info, box: edBox(ED.sel.el),
                start: svgPt(f.svg, ev), sx: ev.clientX, sy: ev.clientY, moved: false };
    ev.preventDefault();
    window.addEventListener("pointermove", edMove);
    window.addEventListener("pointerup", edUp, { once: true });
    return;
  }
  const el = ev.target.closest(".ad-node, .ad-group, .ad-edge, .ad-label");
  if (!el || el.closest(".ad-legend")) { edSelect(null); return; }
  const info = elInfo(el);
  if (!info) return;
  const target = info.kind === "label" ? f.svg.querySelector(`#edge-${CSS.escape(info.id)}`) : el;
  const start = svgPt(f.svg, ev);
  const d = { fid, el: target, info: info.kind === "label" ? { kind: "edge", id: info.id } : info,
              start, sx: ev.clientX, sy: ev.clientY, moved: false };
  if (d.info.kind === "edge" && target) {
    d.pts = edgePts(target);
    const n = d.pts.length;
    const near = (p) => Math.hypot(p[0] - start.x, p[1] - start.y) < 7;
    if (ED.sel && ED.sel.el === target && near(d.pts[0])) d.endDrag = 0;
    else if (ED.sel && ED.sel.el === target && near(d.pts[n - 1])) d.endDrag = 1;
    else d.seg = edNearestSeg(d.pts, start);
  }
  ED.drag = d;
  ev.preventDefault();
  window.addEventListener("pointermove", edMove);
  window.addEventListener("pointerup", edUp, { once: true });
}

function edNearestSeg(pts, p) {
  let best = 0, bd = Infinity;
  for (let k = 0; k < pts.length - 1; k++) {
    const [a, b] = [pts[k], pts[k + 1]];
    const t = Math.max(0, Math.min(1, ((p.x - a[0]) * (b[0] - a[0]) + (p.y - a[1]) * (b[1] - a[1])) /
      (((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) || 1)));
    const dd = Math.hypot(a[0] + t * (b[0] - a[0]) - p.x, a[1] + t * (b[1] - a[1]) - p.y);
    if (dd < bd) { bd = dd; best = k; }
  }
  return best;
}

/* Moving segment k of an orthogonal path by `off` (perpendicular). An inner segment just moves;
 * the first / last segment gets a bump in its middle so the arrow still leaves / enters its box. */
function edMoveSeg(pts, k, off) {
  const p = pts.map(q => q.slice());
  const [a, b] = [p[k], p[k + 1]];
  const horiz = Math.abs(a[1] - b[1]) < 0.05;
  const shift = q => horiz ? [q[0], q[1] + off] : [q[0] + off, q[1]];
  if (k > 0 && k < p.length - 2) {
    p[k] = shift(a); p[k + 1] = shift(b);
    return p;
  }
  const m1 = [a[0] + (b[0] - a[0]) * 0.3, a[1] + (b[1] - a[1]) * 0.3];
  const m2 = [a[0] + (b[0] - a[0]) * 0.7, a[1] + (b[1] - a[1]) * 0.7];
  p.splice(k + 1, 0, m1, shift(m1), shift(m2), m2);
  return p;
}

function edPathD(pts) {
  const p = pts.map(q => q.slice());
  const n = p.length, [a, b] = [p[n - 2], p[n - 1]];
  const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  p[n - 1] = [b[0] - (b[0] - a[0]) / L * 3.7, b[1] - (b[1] - a[1]) / L * 3.7];
  return "M " + p.map(q => q[0].toFixed(2) + " " + q[1].toFixed(2)).join(" L ");
}

function edMove(ev) {
  const d = ED.drag;
  if (!d) return;
  if (!d.moved && Math.hypot(ev.clientX - d.sx, ev.clientY - d.sy) < 4) return;
  const f = state.figures.get(d.fid);
  if (!d.moved) { d.moved = true; f.svg.classList.add("ed-dragging"); edHideToolbar(); }
  const p = svgPt(f.svg, ev);
  const dx = p.x - d.start.x, dy = p.y - d.start.y;
  d.dx = dx; d.dy = dy;
  if (d.resize) {
    const [x, y, w, h] = d.box;
    d.size = [Math.max(12, w + (d.resize.includes("e") ? dx : 0)), Math.max(12, h + (d.resize.includes("s") ? dy : 0))];
    let g = f.svg.querySelector(".ed-ghost");
    if (!g) { g = document.createElementNS(SVGNS, "rect"); g.setAttribute("class", "ed-ghost"); f.svg.appendChild(g); }
    g.setAttribute("x", x); g.setAttribute("y", y);
    g.setAttribute("width", d.size[0]); g.setAttribute("height", d.size[1]);
    return;
  }
  if (d.info.kind === "node" || d.info.kind === "group") {
    const t = `translate(${dx.toFixed(2)} ${dy.toFixed(2)})`;
    d.el.setAttribute("transform", t);
    if (d.info.kind === "group")
      for (const nid of (f.groups || {})[d.info.id] || [])
        f.svg.querySelector(`#node-${CSS.escape(nid)}`)?.setAttribute("transform", t);
  } else if (d.info.kind === "edge" && d.endDrag === undefined) {
    const [a, b] = [d.pts[d.seg], d.pts[d.seg + 1]];
    const off = Math.abs(a[1] - b[1]) < 0.05 ? dy : dx;
    d.newPts = edMoveSeg(d.pts, d.seg, off);
    d.el.querySelector("path").setAttribute("d", edPathD(d.newPts));
  } else if (d.info.kind === "edge") {
    let dot = f.svg.querySelector(".ed-dot");
    if (!dot) { dot = document.createElementNS(SVGNS, "circle"); dot.setAttribute("class", "ed-dot"); dot.setAttribute("r", "3"); f.svg.appendChild(dot); }
    dot.setAttribute("cx", p.x); dot.setAttribute("cy", p.y);
    d.drop = p;
  }
}

function edUp(ev) {
  window.removeEventListener("pointermove", edMove);
  const d = ED.drag;
  ED.drag = null;
  if (!d) return;
  const f = state.figures.get(d.fid);
  f.svg.classList.remove("ed-dragging");
  f.svg.querySelector(".ed-dot")?.remove();
  f.svg.querySelector(".ed-ghost")?.remove();
  if (!d.moved) {                                   // a click: select, jump to the prompt line
    if (d.resize) return;
    edSelect({ fid: d.fid, el: d.el, info: d.info });
    if (d.info.kind === "node") jumpToSource(d.el.dataset.src);
    return;
  }
  const e = edClone(state.edits);
  if (d.resize) {
    if (!d.size) return;
    const key = d.info.kind === "group" ? "group:" + d.info.id : d.info.id;
    e.size = e.size || {}; e.size[d.fid] = e.size[d.fid] || {};
    const prev = e.size[d.fid][key];
    // the width handle leaves the height to the content (unless a height was set before); the
    // height handle keeps the width the frame has now
    let [w, h] = d.size;
    if (d.resize === "e") h = prev ? prev[1] : 0;
    e.size[d.fid][key] = [+w.toFixed(2), +h.toFixed(2)];
    edCommit(e, d.info);
    return;
  }
  if (d.info.kind === "node" || d.info.kind === "group") {
    const key = d.info.kind === "group" ? "group:" + d.info.id : d.info.id;
    e.move = e.move || {}; e.move[d.fid] = e.move[d.fid] || {};
    const old = e.move[d.fid][key] || [0, 0];
    e.move[d.fid][key] = [+(old[0] + d.dx).toFixed(2), +(old[1] + d.dy).toFixed(2)];
  } else if (d.info.kind === "edge" && d.endDrag === undefined) {
    if (!d.newPts) return;
    e.edge = e.edge || {}; e.edge[d.fid] = e.edge[d.fid] || {};
    e.edge[d.fid][d.info.id] = { points: d.newPts.map(q => [+q[0].toFixed(2), +q[1].toFixed(2)]) };
  } else if (d.info.kind === "edge") {
    const side = edSideAt(f, d, ev);
    if (!side) { setStatus("Drop the end of the arrow on a side of its own box"); return; }
    const cur = edCurrentSides(d.pts);
    const sides = d.endDrag === 0 ? [side, cur[1]] : [cur[0], side];
    e.edge = e.edge || {}; e.edge[d.fid] = e.edge[d.fid] || {};
    e.edge[d.fid][d.info.id] = { sides };
  }
  edCommit(e, d.info);
}

/* Which side of the arrow's own box the end was dropped on. */
function edSideAt(f, d, ev) {
  const nid = d.endDrag === 0 ? d.el.dataset.from : d.el.dataset.to;
  const box = f.svg.querySelector(`#node-${CSS.escape(nid)}`);
  if (!box) return null;
  const g = box.querySelector("rect, polygon, path, ellipse, circle") || box;
  const b = g.getBBox();
  const p = d.drop || svgPt(f.svg, ev);
  const pad = 14;
  if (p.x < b.x - pad || p.x > b.x + b.width + pad || p.y < b.y - pad || p.y > b.y + b.height + pad) return null;
  const dist = { left: Math.abs(p.x - b.x), right: Math.abs(p.x - b.x - b.width),
                 top: Math.abs(p.y - b.y), bottom: Math.abs(p.y - b.y - b.height) };
  return Object.entries(dist).sort((a, c) => a[1] - c[1])[0][0];
}
function edCurrentSides(pts) {
  const n = pts.length;
  const out = (a, b) => Math.abs(a[1] - b[1]) < 0.05 ? (b[0] > a[0] ? "right" : "left") : (b[1] > a[1] ? "bottom" : "top");
  const into = (a, b) => ({ right: "left", left: "right", bottom: "top", top: "bottom" })[out(a, b)];
  return [out(pts[0], pts[1]), into(pts[n - 2], pts[n - 1])];
}

// ------------------------------------------------------------ commit --
async function edCommit(newEdits, reselect, fromHistory) {
  if (!state.diagramId || ED.busy) return;
  ED.busy = true;
  const prev = edClone(state.edits);
  setStatus("Applying edit…", true);
  try {
    const r = await fetch(`/api/diagrams/${state.diagramId}/edits`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ edits: newEdits }) });
    if (!r.ok) throw new Error((await r.json()).error || r.statusText);
    const res = await r.json();
    if (!fromHistory) { ED.undo.push(prev); ED.redo = []; }
    state.edits = res.edits || {};
    edReplaceFigures(res.figures);
    if (reselect) {
      const f = state.figures.get(state.activeFig);
      const el = f && f.svg.querySelector(`#${reselect.kind}-${CSS.escape(reselect.id)}`);
      edSelect(el ? { fid: state.activeFig, el, info: reselect } : null);
    }
    setStatus(edEmpty(state.edits) ? "Ready" : "Edited — Ctrl+Z undoes");
    edUpdateButtons();
  } catch (err) {
    setStatus("Edit failed: " + err.message);
    edReplaceFigures(null);
  } finally { ED.busy = false; }
}

/* New SVGs for every figure (an edit may grow the page); keeps the current tab and zoom. */
function edReplaceFigures(figs) {
  if (!figs) {                                       // failed: undo the live drag preview
    for (const f of state.figures.values()) f.svg.querySelectorAll("[transform]").forEach(x => {
      if (x.matches(".ad-node, .ad-group")) x.removeAttribute("transform"); });
    return;
  }
  for (const fd of figs) {
    const f = state.figures.get(fd.id);
    if (!f) continue;
    const svg = parseSvg(fd.svg);
    f.el.replaceChild(svg, f.svg);
    Object.assign(f, { svg, width: fd.width, height: fd.height, warnings: fd.warnings, groups: fd.groups });
    edBindFigure(fd.id);
  }
  applyZoom();
  showWarnings();
}

function edUndo() { if (ED.undo.length) { ED.redo.push(edClone(state.edits)); edCommit(ED.undo.pop(), null, true); } }
function edRedo() { if (ED.redo.length) { ED.undo.push(edClone(state.edits)); edCommit(ED.redo.pop(), null, true); } }

function edResetFigure() {
  const fid = state.activeFig;
  const e = edClone(state.edits);
  let any = false;
  for (const k of ["move", "edge", "size"]) if (e[k] && e[k][fid]) { delete e[k][fid]; any = true; }
  if (!any) { setStatus("This figure has no moved, resized boxes or arrows"); return; }
  edSelect(null);
  edCommit(e);
}

function edUpdateButtons() {
  const b = $("#btnResetLayout");
  if (!b) return;
  const fid = state.activeFig;
  const e = state.edits || {};
  b.disabled = !((e.move && e.move[fid]) || (e.edge && e.edge[fid]) || (e.size && e.size[fid]));
}

// ------------------------------------------------------------ selection + toolbar --
function edSelect(sel) {
  $$(".ed-sel").forEach(x => x.classList.remove("ed-sel"));
  $$(".ed-handles").forEach(x => x.remove());
  ED.sel = sel;
  if (!sel) { edHideToolbar(); return; }
  sel.el.classList.add("ed-sel");
  edShowHandles(sel);
  edShowToolbar(sel);
}

function edBox(el) { return (el.dataset.box || "0 0 0 0").split(" ").map(Number); }

/* Resize handles (right edge, bottom edge, corner) on a module frame or an overview module box:
 * a frame's content re-flows to the new width and spreads over the new height (edits.py). */
function edShowHandles(sel) {
  const resizable = sel.info.kind === "group" || (sel.info.kind === "node" && sel.el.dataset.kind === "module");
  if (!resizable || !sel.el.dataset.box) return;
  const f = state.figures.get(sel.fid);
  const [x, y, w, h] = edBox(sel.el);
  const g = document.createElementNS(SVGNS, "g");
  g.setAttribute("class", "ed-handles");
  const hs = 5;
  for (const [dir, cx, cy, tip] of [["e", x + w, y + h / 2, "Drag to resize the width (the content re-flows)"],
                                    ["s", x + w / 2, y + h, "Drag to resize the height"],
                                    ["se", x + w, y + h, "Drag to resize"]]) {
    const r = document.createElementNS(SVGNS, "rect");
    r.setAttribute("class", "ed-handle " + dir);
    r.dataset.dir = dir;
    r.setAttribute("x", cx - hs / 2); r.setAttribute("y", cy - hs / 2);
    r.setAttribute("width", hs); r.setAttribute("height", hs);
    const t = document.createElementNS(SVGNS, "title"); t.textContent = tip; r.appendChild(t);
    g.appendChild(r);
  }
  f.svg.appendChild(g);
}

function edHideToolbar() { $("#edToolbar")?.classList.add("hidden"); }

async function edShowToolbar(sel) {
  const tb = $("#edToolbar");
  const info = await edElementInfo(sel.fid, sel.info);
  if (ED.sel !== sel) return;
  const isBox = sel.info.kind === "node" || sel.info.kind === "group";
  const canText = ["item", "module", "edge"].includes(info.type);
  const canShape = info.type === "item";
  const canFill = isBox && info.ref && !["port", "op"].includes(info.type);
  const fills = (state.meta.palettes[state.settings.palette] || {}).fills || [];
  let html = "";
  if (canText) html += `<button class="btn" data-act="text" title="Edit text (double-click also works)">${icon("pencil")}</button>`;
  if (canShape) {
    html += `<select data-act="shape" title="Shape (written into the prompt as [shape=…])"><option value="">Auto shape</option>`;
    for (const [grp, ids] of Object.entries(state.meta.shapes))
      if (grp !== "op") html += `<optgroup label="${esc(grp)}">` + ids.filter(i => i !== "port").map(i =>
        `<option value="${esc(i)}"${i === info.shape ? " selected" : ""}>${esc(i)}</option>`).join("") + "</optgroup>";
    html += "</select>";
  }
  if (canFill) {
    html += `<span class="sw-row" title="Fill colour">` + fills.slice(0, 12).map(c =>
      `<button class="sw" data-act="fill" data-c="${c}" style="background:${c}" title="${c}"></button>`).join("") +
      `<input type="color" data-act="fillpick" value="${info.fill || fills[1] || "#cce5ff"}" title="Any colour">` +
      `<button class="btn" data-act="nofill" title="No custom colour: back to the palette colour">${icon("nofill")}</button></span>`;
  }
  if (sel.info.kind === "edge") html += `<button class="btn" data-act="autoroute" title="Auto-route: route this arrow automatically again">${icon("route")}</button>`;
  else html += `<button class="btn" data-act="reset" title="Reset: put this element back where the layout placed it">${icon("reset")}</button>`;
  if (info.note) html += `<span class="muted small">${esc(info.note)}</span>`;
  tb.innerHTML = html;
  tb.classList.remove("hidden");
  edPlaceToolbar(sel);
  tb.onclick = e => {
    const b = e.target.closest("[data-act]");
    if (!b) return;
    const act = b.dataset.act;
    if (act === "text") edEditText(sel.fid, sel.el);
    else if (act === "fill") edSetFill(info.ref, b.dataset.c, sel);
    else if (act === "nofill") edSetFill(info.ref, null, sel);
    else if (act === "reset") edResetElement(sel);
    else if (act === "autoroute") edResetElement(sel);
  };
  tb.onchange = e => {
    const b = e.target.closest("[data-act]");
    if (!b) return;
    if (b.dataset.act === "shape") edPromptEdit(sel, { shape: b.value });
    if (b.dataset.act === "fillpick") edSetFill(info.ref, b.value, sel);
  };
}

function edPlaceToolbar(sel) {
  const tb = $("#edToolbar"), c = $("#canvas");
  const r = sel.el.getBoundingClientRect(), cr = c.getBoundingClientRect();
  let x = r.left - cr.left + c.scrollLeft, y = r.top - cr.top + c.scrollTop - tb.offsetHeight - 6;
  if (y < c.scrollTop + 4) y = r.bottom - cr.top + c.scrollTop + 6;
  x = Math.min(Math.max(x, c.scrollLeft + 4), c.scrollLeft + c.clientWidth - tb.offsetWidth - 4);
  tb.style.left = x + "px"; tb.style.top = y + "px";
}

async function edElementInfo(fid, info) {
  try {
    const q = new URLSearchParams({ figure: fid, kind: info.kind, id: info.id });
    const r = await fetch(`/api/diagrams/${state.diagramId}/element?${q}`);
    return r.ok ? await r.json() : { type: "none" };
  } catch (e) { return { type: "none" }; }
}

function edSetFill(ref, color, sel) {
  const e = edClone(state.edits);
  e.fill = e.fill || {};
  if (color) e.fill[ref] = color.toUpperCase(); else delete e.fill[ref];
  edCommit(e, sel.info);
}

function edResetElement(sel) {
  const e = edClone(state.edits);
  const fid = sel.fid;
  if (sel.info.kind === "edge") { if (e.edge && e.edge[fid]) delete e.edge[fid][sel.info.id]; }
  else {
    const key = sel.info.kind === "group" ? "group:" + sel.info.id : sel.info.id;
    if (e.move && e.move[fid]) delete e.move[fid][key];
    if (e.size && e.size[fid]) delete e.size[fid][key];
  }
  edCommit(e, sel.info);
}

// ------------------------------------------------------------ text / shape (prompt) --
async function edEditText(fid, el) {
  const raw = elInfo(el);
  if (!raw || !state.diagramId) return;
  const kind = raw.kind === "label" ? "edge" : raw.kind;
  const info = await edElementInfo(fid, { kind, id: raw.id });
  if (!["item", "module", "edge"].includes(info.type)) { setStatus(info.note || "This element's text comes from elsewhere in the prompt"); return; }
  edHideToolbar();
  const c = $("#canvas");
  const r = el.getBoundingClientRect(), cr = c.getBoundingClientRect();
  const box = document.createElement("input");
  box.className = "ed-input";
  box.value = info.text || "";
  box.placeholder = kind === "edge" ? "arrow label (empty = none)" : "text";
  box.style.left = (r.left - cr.left + c.scrollLeft) + "px";
  box.style.top = (r.top - cr.top + c.scrollTop + Math.max(0, r.height / 2 - 14)) + "px";
  box.style.width = Math.max(160, r.width) + "px";
  c.appendChild(box);
  box.focus(); box.select();
  let done = false;
  const finish = ok => {
    if (done) return; done = true;
    const v = box.value; box.remove();
    if (ok && v !== (info.text || "")) edPromptEdit({ fid, info: { kind, id: raw.id } }, { text: v });
  };
  box.addEventListener("keydown", e => { if (e.key === "Enter") finish(true); if (e.key === "Escape") finish(false); });
  box.addEventListener("blur", () => finish(true));
}

async function edPromptEdit(sel, change) {
  const r = await fetch(`/api/diagrams/${state.diagramId}/prompt_edit`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ figure: sel.fid, kind: sel.info.kind, id: sel.info.id, ...change }) });
  const res = await r.json();
  if (!r.ok) { setStatus(res.error || "Could not change the prompt"); return; }
  $("#prompt").value = res.prompt;
  store("prompt", res.prompt);
  updateGutter([]);
  await lint();
  log(change.shape !== undefined ? `shape set in the prompt: ${change.shape || "auto"}` : "text changed in the prompt");
  edSelect(null);
  generate(true);
}

// ------------------------------------------------------------ keys --
document.addEventListener("keydown", e => {
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || "");
  if (typing) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !e.shiftKey) { e.preventDefault(); edUndo(); }
  else if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === "y" || (e.key.toLowerCase() === "z" && e.shiftKey))) { e.preventDefault(); edRedo(); }
  else if (e.key === "Escape") edSelect(null);
  else if (ED.sel && /^Arrow/.test(e.key) && (ED.sel.info.kind === "node" || ED.sel.info.kind === "group")) {
    e.preventDefault();
    const step = e.shiftKey ? 5 : 1;
    const [dx, dy] = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    const ed = edClone(state.edits), fid = ED.sel.fid;
    const key = ED.sel.info.kind === "group" ? "group:" + ED.sel.info.id : ED.sel.info.id;
    ed.move = ed.move || {}; ed.move[fid] = ed.move[fid] || {};
    const old = ed.move[fid][key] || [0, 0];
    ed.move[fid][key] = [old[0] + dx, old[1] + dy];
    edCommit(ed, ED.sel.info);
  }
});
