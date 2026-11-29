"""Command line: python -m archdiag.cli PROMPT.txt [--mode module|allinone] [--dpi 1200] [--out DIR]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .export import export_figure, export_zip
from .pipeline import generate


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="ArchDiagram AI — render a prompt file without the UI")
    ap.add_argument("prompt", type=Path)
    ap.add_argument("--mode", default="module", choices=["module", "allinone"])
    ap.add_argument("--palette", default=None)
    ap.add_argument("--preset", default=None)
    ap.add_argument("--style", default=None, choices=["prompt", "3d", "flat"])
    ap.add_argument("--creator", default="auto", choices=["auto", "off"],
                    help="auto: local LLM (Ollama) refines shapes/labels when running; off: keyword rules only")
    ap.add_argument("--model", default=None, help="Ollama model for the Creator (default: %(default)s → built-in)")
    ap.add_argument("--validator", default="auto", choices=["auto", "off"],
                    help="auto: advisory LLM review (semantic + vision) after drawing; off: code checks only")
    ap.add_argument("--aspect", default=None, help="height ratio, e.g. 2:1, 16:9 (default auto)")
    ap.add_argument("--dpi", type=int, default=1200)
    ap.add_argument("--formats", default="svg,png")
    ap.add_argument("--zip", action="store_true", help="write one ZIP with everything")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("-v", "--verbose", action="store_true", help="also list rejected Creator suggestions")
    a = ap.parse_args(argv)

    settings = {"mode": a.mode}
    for k in ("palette", "preset", "style", "creator", "model", "validator", "aspect"):
        if getattr(a, k):
            settings[k] = getattr(a, k)
    ir = None
    for ev in generate(a.prompt.read_text(encoding="utf-8"), settings):
        if ev["type"] == "step" and ev["step"].startswith(("plan", "module:")) and ev["status"] != "running":
            print(f"  creator {ev['step']}: {ev['status']}" + (f" ({ev['note']})" if ev.get("note") else "")
                  + (f" {ev['ms']} ms" if ev.get("ms") else ""))
        elif ev["type"] == "creator":
            print(f"creator: {ev['model']}, {ev['applied']} change(s) applied")
            for x in ev["log"]:
                if x["applied"] or a.verbose:
                    mark = "+" if x["applied"] else "-"
                    print(f"  {mark} {x['element'] or x['step']} {x['field']}: {x['old']} → {x['new']}  ({x['reason']})")
        elif ev["type"] == "lint":
            for i in ev["issues"]:
                print(f"  line {i['line']}: {i['severity']}: {i['message']}")
        elif ev["type"] == "error":
            print("ERROR:", ev["message"])
            return 1
        elif ev["type"] == "report":
            r = ev["report"]
            print(f"fidelity {r['fidelity']}%  ({r['found']}/{r['expected']}), {r['errors']} error(s), {r['warnings']} warning(s)")
            for i in r["issues"]:
                print(f"  [{i['severity']}] {i['rule']}: {i['message']}")
            for x in r.get("fixes", []):
                print(f"  auto-fix round {x['round']}: {x['change']} — {'applied' if x['applied'] else 'not better'}"
                      f" ({x['before']} → {x['after']})")
        elif ev["type"] == "review":
            print(f"review ({ev.get('model')}, vision {ev.get('vision_model')}): {len(ev['issues'])} advisory note(s)"
                  + (f" — {ev['note']}" if ev.get("note") else ""))
            for i in ev["issues"]:
                print(f"  [{i['layer']}] {i['element']}: {i['message']}")
        elif ev["type"] == "result":
            ir = ev["ir"]
    a.out.mkdir(parents=True, exist_ok=True)
    if a.zip:
        name, data = export_zip(ir, a.dpi)
        (a.out / name).write_bytes(data)
        print("wrote", a.out / name)
        return 0
    for f in ir.figures:
        for fmt in a.formats.split(","):
            name, data, _ = export_figure(ir, f, fmt.strip(), a.dpi)
            (a.out / name).write_bytes(data)
            print("wrote", a.out / name)
    (a.out / "diagram.json").write_text(ir.model_dump_json(indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
