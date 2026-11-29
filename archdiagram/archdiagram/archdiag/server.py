"""Local web server: python -m archdiag.server [--port 8765] [--open]

Serves the UI, lints prompts, streams generation over a WebSocket and
exports figures. Binds to 127.0.0.1 only; nothing leaves your machine.
"""
from __future__ import annotations

import argparse
import sys
import asyncio
import threading
import webbrowser
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__, drafter, importer, llm
from .export import FORMATS_LATER, export_figure, export_zip, pptx_deck
from .gallery import gallery_svg
from .edits import apply_edits, clean_edits, edit_prompt, element_ref
from .parser import parse
from .pipeline import generate, group_members, lint
from .render import figure_svg
from .shapes import SHAPES
from .storage import Store
from .styles import ASPECTS, EXPORT_DPIS, PALETTES, PRESETS, Settings
from .template import HELPER_PROMPT, TEMPLATE, convert_prompt

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
EXAMPLES = ROOT / "examples"

app = FastAPI(title="ArchDiagram AI", version=__version__)
store = Store()


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/web", StaticFiles(directory=WEB), name="web")


@app.get("/api/meta")
def meta():
    examples = []
    for p in sorted(EXAMPLES.glob("*.txt")):
        first = next((l for l in p.read_text(encoding="utf-8").splitlines() if l.startswith("title:")), p.stem)
        examples.append({"file": p.name, "title": first.replace("title:", "").strip()})
    groups: dict[str, list[str]] = {}
    for sid, sd in SHAPES.items():
        groups.setdefault(sd.group, []).append(sid)
    return {
        "version": __version__, "template": TEMPLATE, "helper_prompt": HELPER_PROMPT.format(template=TEMPLATE),
        "convert_prompt": convert_prompt(),
        "examples": examples,
        "palettes": {k: {"name": v["name"], "kind": v["kind"], "fills": v["fills"]} for k, v in PALETTES.items()},
        "presets": {k: {"name": v["name"], "w": round(v["w"], 3)} for k, v in PRESETS.items()},
        "aspects": list(ASPECTS), "dpis": EXPORT_DPIS, "shapes": groups,
        "defaults": Settings().to_dict(), "later_formats": FORMATS_LATER,
    }


@app.get("/api/examples/{name}")
def example(name: str):
    p = (EXAMPLES / name).resolve()
    if p.parent != EXAMPLES.resolve() or not p.exists():
        raise HTTPException(404)
    return Response(p.read_text(encoding="utf-8"), media_type="text/plain; charset=utf-8")


@app.get("/api/llm/status")
async def api_llm_status():
    return await asyncio.to_thread(llm.status)


@app.post("/api/draft")
async def api_draft(body: dict):
    """From code: exact torch.fx draft + local-LLM draft + cross-check (see drafter.py)."""
    code = str(body.get("code", ""))
    if not code.strip():
        raise HTTPException(400, "paste some code first")
    gen = drafter.draft(code, str(body.get("input_shape", "")), body.get("model") or None,
                        bool(body.get("use_llm", True)), independent=bool(body.get("independent", True)))
    events = await asyncio.to_thread(list, gen)
    return {"steps": [e for e in events if e["type"] == "step"], **events[-1]}


@app.post("/api/import")
def api_import(body: dict):
    """Import: positioned figure spec (fmap/conv/arrow/panel/…) -> prompts at three levels (see importer.py)."""
    text = str(body.get("text", ""))
    if not text.strip():
        raise HTTPException(400, "paste a figure spec first")
    try:
        res = importer.convert(text, source_name=str(body.get("name", "")), highlight=bool(body.get("highlight", True)))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"levels": list(importer.LEVELS), **res}


@app.post("/api/lint")
async def api_lint(body: dict):
    return {"issues": lint(body.get("prompt", ""))}


@app.get("/api/gallery.svg")
def api_gallery(d3: int = 1, palette: str | None = None):
    s = Settings.from_dict({"palette": palette} if palette else {})
    return Response(gallery_svg(s, bool(d3)), media_type="image/svg+xml")


@app.get("/api/diagrams")
def api_list():
    return store.list()


@app.get("/api/diagrams/{did}")
def api_get(did: str, version: int | None = None):
    got = store.get(did, version)
    if not got:
        raise HTTPException(404)
    ir = got["ir"]
    return {"diagram_id": did, "version": got["version"], "prompt": got["prompt"], "settings": got["settings"],
            "title": ir.title, "versions": store.versions(did), "edits": ir.edits, "figures": _figures(ir)}


def _figures(ir) -> list[dict]:
    s = Settings.from_dict(ir.settings)
    return [{"id": f.id, "title": f.title, "kind": f.kind, "width": f.width, "height": f.height,
             "warnings": f.warnings, "groups": group_members(f), "svg": figure_svg(f, s)} for f in ir.figures]


@app.post("/api/diagrams/{did}/edits")
def api_edits(did: str, body: dict):
    """Canvas edits (moves, arrows, colours): replaces the overlay of the latest version, returns the figures."""
    got = store.get(did, raw=True)
    if not got:
        raise HTTPException(404)
    base = got["ir"]
    base.edits = clean_edits(body.get("edits"))
    view = apply_edits(base)
    s = Settings.from_dict(view.settings)
    store.save(base, figure_svg(view.figures[0], s), did, replace_latest=True)
    return {"edits": base.edits, "figures": _figures(view)}


def _element(did: str, figure: str, kind: str, eid: str):
    got = store.get(did)
    if not got:
        raise HTTPException(404)
    f = next((x for x in got["ir"].figures if x.id == figure), None)
    if f is None:
        raise HTTPException(404, "no such figure")
    doc = parse(got["prompt"], set(SHAPES))
    return got, element_ref(doc, f, kind, eid)


@app.get("/api/diagrams/{did}/element")
def api_element(did: str, figure: str, kind: str, id: str):
    """What a clicked canvas element is in the prompt (text to edit, shape, colour ref)."""
    return _element(did, figure, kind, id)[1]


@app.post("/api/diagrams/{did}/prompt_edit")
def api_prompt_edit(did: str, body: dict):
    """Writes a canvas text / shape edit into the stored prompt; the UI then regenerates."""
    got, info = _element(did, str(body.get("figure", "")), str(body.get("kind", "")), str(body.get("id", "")))
    try:
        new = edit_prompt(got["prompt"], info, body.get("text"), body.get("shape"))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"prompt": new}


@app.get("/api/diagrams/{did}/thumb.svg")
def api_thumb(did: str):
    t = store.thumb(did)
    if not t:
        raise HTTPException(404)
    return Response(t, media_type="image/svg+xml")


@app.delete("/api/diagrams/{did}")
def api_delete(did: str):
    store.delete(did)
    return {"ok": True}


@app.post("/api/diagrams/{did}/duplicate")
def api_duplicate(did: str):
    new_id = store.duplicate(did)
    if not new_id:
        raise HTTPException(404)
    return {"diagram_id": new_id}


def _download(name: str, data: bytes, mime: str, inline: bool = False) -> Response:
    disp = "inline" if inline else "attachment"
    return Response(data, media_type=mime,
                    headers={"Content-Disposition": f"{disp}; filename*=UTF-8''{quote(name)}"})


@app.get("/api/diagrams/{did}/export")
def api_export(did: str, fmt: str = "png", dpi: int = 1200, figure: str = "all", inline: int = 0,
               version: int | None = None):
    got = store.get(did, version)
    if not got:
        raise HTTPException(404)
    ir = got["ir"]
    try:
        if figure == "all" and len(ir.figures) > 1 and fmt == "pptx":     # one deck, one slide per figure
            name, data = pptx_deck(ir)
            return _download(name, data, "application/vnd.openxmlformats-officedocument.presentationml.presentation")
        if figure == "all" and len(ir.figures) > 1:
            name, data = export_zip(ir, dpi, formats=(fmt,))
            return _download(name.replace("_all.zip", f"_{fmt}.zip"), data, "application/zip")
        f = ir.figures[0] if figure == "all" else next((x for x in ir.figures if x.id == figure), None)
        if f is None:
            raise HTTPException(404, "no such figure")
        name, data, mime = export_figure(ir, f, fmt, dpi)
        return _download(name, data, mime, bool(inline))
    except NotImplementedError as e:
        return JSONResponse({"error": str(e)}, status_code=501)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.get("/api/diagrams/{did}/export_all")
def api_export_all(did: str, dpi: int = 1200):
    got = store.get(did)
    if not got:
        raise HTTPException(404)
    try:
        name, data = export_zip(got["ir"], dpi)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return _download(name, data, "application/zip")


@app.websocket("/ws/generate")
async def ws_generate(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("action") != "generate":
                continue
            delay = 0.014 if msg.get("animate", True) else 0
            ir = None
            # the Creator blocks on the local LLM for seconds: run the pipeline in a worker thread
            it = generate(msg.get("prompt", ""), msg.get("settings") or {}, edits=msg.get("edits"))
            while True:
                ev = await asyncio.to_thread(next, it, None)
                if ev is None:
                    break
                if ev["type"] == "result":
                    ir = ev["ir"]
                    s = Settings.from_dict(ir.settings)
                    thumb = figure_svg(apply_edits(ir).figures[0], s)
                    did, vid = store.save(ir, thumb, msg.get("diagram_id"), replace_latest=bool(msg.get("replace")))
                    await ws.send_json({"type": "saved", "diagram_id": did, "version": vid, "title": ir.title})
                    continue
                await ws.send_json(ev)
                if ev["type"] == "element" and delay:
                    await asyncio.sleep(delay)
            await ws.send_json({"type": "done"})
    except WebSocketDisconnect:
        return


def find_free_port(start: int, tries: int = 50, host: str = "127.0.0.1") -> int:
    """First port >= start that can be bound. On Windows, Hyper-V/WSL reserve
    port ranges (netsh int ipv4 show excludedportrange) and binding inside one
    fails with WinError 10013, so a fixed port is not reliable."""
    import socket
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise SystemExit(f"No free port found in {start}-{start + tries - 1}; pass --port <number>.")


def lan_addresses() -> list[str]:
    """This machine's IPv4 addresses that other computers on the network can reach."""
    import socket
    ips: list[str] = []
    try:  # the address the OS would use for outgoing traffic (no packet is sent for UDP connect)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.append(info[4][0])
    except OSError:
        pass
    seen = []
    for ip in ips:
        if not ip.startswith("127.") and not ip.startswith("169.254.") and ip not in seen:
            seen.append(ip)
    return seen


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="ArchDiagram AI local server")
    ap.add_argument("--port", type=int, default=8765, help="preferred port; the next free one is used if busy")
    ap.add_argument("--open", action="store_true", help="open the browser when ready")
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to listen on; 0.0.0.0 (or --lan) lets other computers on your network connect")
    ap.add_argument("--lan", action="store_true", help="same as --host 0.0.0.0")
    a = ap.parse_args(argv)
    import uvicorn
    host = "0.0.0.0" if a.lan else a.host
    port = find_free_port(a.port, host=host)
    if port != a.port:
        print(f"Port {a.port} is busy or reserved by Windows; using {port} instead.")
    url = f"http://127.0.0.1:{port}"
    print(f"ArchDiagram AI {__version__} running at {url}  (close this window or Ctrl+C to stop)")
    if host != "127.0.0.1":
        ips = lan_addresses() if host == "0.0.0.0" else [host]
        print("Network access is ON. Other computers on your network can open:")
        for ip in ips or ["<this PC's IP address>"]:
            print(f"    http://{ip}:{port}")
        print("There is no login: anyone on this network can use the app and see its history.")
        print("If Windows Firewall asks, allow Python on Private networks.")
    if a.open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    # start Ollama in the background if it is installed but not running (Creator falls back to rules otherwise)
    threading.Thread(target=llm.ensure_running, daemon=True).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
