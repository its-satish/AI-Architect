"""Benchmark the Creator's local models on the example set + bench prompts.

    .venv\\Scripts\\python bench\\creator_bench.py [--models qwen2.5-coder:7b,qwen3.5:9b,llama3.1:8b]

For every model and prompt: explicit [shape=] attributes are stripped from the
module components, the Creator runs (plan + one enrich call per module) and the
chosen shapes are compared with bench/gold_shapes.json. Reports:
  rule    keyword-rule accuracy (the fallback, same for every model)
  llm     raw LLM shape accuracy (what the model proposed)
  final   accuracy after the Creator's guards (what gets drawn)
  invalid replies that failed schema validation even after one retry
  ms      wall time per prompt with the model already loaded (warm)
  style   whether the plan's 2D/3D suggestion matches the prompt's own style_hint
plus GPU residency (size_vram / size from /api/ps) and label/summary stats.
Writes bench/RESULTS.md and bench/results.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from archdiag import creator as cr  # noqa: E402
from archdiag import llm  # noqa: E402
from archdiag.parser import parse  # noqa: E402
from archdiag.shapes import SHAPES  # noqa: E402

GOLD = json.loads((ROOT / "bench" / "gold_shapes.json").read_text(encoding="utf-8"))
PROMPTS = [p for p in sorted((ROOT / "examples").glob("*.txt")) + sorted((ROOT / "bench" / "prompts").glob("*.txt"))
           if p.stem in GOLD]           # prompts with gold shapes only (06 was added later without gold)


def run_prompt(model: str, path: Path) -> dict:
    doc = parse(path.read_text(encoding="utf-8"), set(SHAPES))
    for mod in doc.modules.values():
        for c in mod.components.values():
            c.attrs.pop("shape", None)
    gold = GOLD[path.stem]
    rule = {f"{m}.{c}": cr.rule_shape(it) for m, mod in doc.modules.items() for c, it in mod.components.items()}
    raw: dict[str, str] = {}
    invalid = 0

    def chat(model_, system, user, schema):
        nonlocal invalid
        try:
            obj, st = llm.chat_json(model_, system, user, schema)
        except llm.LLMError:
            invalid += 1
            raise
        if schema.__name__.startswith("Enrich_"):
            mid = schema.__name__[len("Enrich_"):]
            for cid, ch in obj.model_dump(by_alias=True).items():
                raw[f"{mid}.{cid}"] = ch["shape"]
        return obj, st

    cr.clear_cache()
    c = cr.Creator(model=model, chat=chat)
    t0 = time.perf_counter()
    for _ in c.run(doc):
        pass
    ms = int((time.perf_counter() - t0) * 1000)
    final = {f"{m}.{cid}": (it.attrs.get("shape") or cr.rule_shape(it))
             for m, mod in doc.modules.items() for cid, it in mod.components.items()}
    keys = list(gold)
    hit = lambda d: sum(1 for k in keys if d.get(k) in gold[k])  # noqa: E731
    labels = [x for x in c.log if x["field"] == "label"]
    summ = [x for x in c.log if x["field"] == "summary" and x["applied"]]
    minor_in_summary = 0
    for x in summ:
        mod = doc.modules[x["element"]]
        for cid in x["new"].split(", "):
            if cid in mod.components and SHAPES[final[f"{mod.id}.{cid}"]].cat in cr.MINOR_CATS:
                minor_in_summary += 1
    return {"prompt": path.stem, "n": len(keys), "rule": hit(rule), "llm": hit(raw), "final": hit(final),
            "llm_answered": len(raw), "invalid": invalid, "ms": ms,
            "labels_applied": sum(x["applied"] for x in labels), "labels_rejected": sum(not x["applied"] for x in labels),
            "style": next((x["new"] for x in c.log if x["field"] == "style"), ""),
            "style_gold": doc.meta.get("style_hint", "").lower(),   # scored only where the prompt sets one
            "summary_minor": minor_in_summary,
            "wrong_final": {k: final[k] for k in keys if final[k] not in gold[k]},
            "wrong_llm": {k: raw.get(k) for k in keys if raw.get(k) not in gold[k]},
            "applied": [x for x in c.log if x["applied"]]}


def ps(model: str) -> dict:
    try:
        for m in llm._request("/api/ps").get("models", []):
            if m["name"] == model:
                return {"size": m.get("size", 0), "size_vram": m.get("size_vram", 0)}
    except llm.LLMError:
        pass
    return {}


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(llm.CANDIDATE_MODELS))
    a = ap.parse_args(argv)
    st = llm.status()
    if not st["available"]:
        print("Ollama is not running:", st["error"])
        return 1
    results = {}
    for model in [m.strip() for m in a.models.split(",") if m.strip()]:
        if not llm.has_model(model, st["models"]):
            print(f"skip {model}: not installed (ollama pull {model})")
            continue
        for m in st["models"]:          # cold start: nothing else in VRAM
            llm._request("/api/generate", {"model": m, "prompt": "", "keep_alive": 0}, timeout=60)
        t0 = time.perf_counter()
        llm._request("/api/generate", {"model": model, "prompt": "", "keep_alive": "15m"}, timeout=600)
        load_ms = int((time.perf_counter() - t0) * 1000)
        mem = ps(model)
        rows = []
        for p in PROMPTS:
            r = run_prompt(model, p)
            rows.append(r)
            print(f"{model:20s} {r['prompt']:20s} rule {r['rule']:2d}/{r['n']}  llm {r['llm']:2d}  final {r['final']:2d}  "
                  f"invalid {r['invalid']}  {r['ms']:6d} ms  wrong={r['wrong_final']}", flush=True)
        results[model] = {"load_ms": load_ms, "mem": mem, "rows": rows}
        llm._request("/api/generate", {"model": model, "prompt": "", "keep_alive": 0}, timeout=60)  # free VRAM
    write_report(results)
    return 0


def write_report(results: dict):
    out = ROOT / "bench"
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    lines = ["# Creator model benchmark", "",
             f"Date: {time.strftime('%Y-%m-%d')} · Ollama {llm.status()['version']} · "
             f"{len(PROMPTS)} prompts ({', '.join(p.stem for p in PROMPTS)})", "",
             "Explicit `[shape=]` attributes are stripped, so every component is a real choice. "
             "*rule* = keyword rules alone (the fallback); *LLM* = what the model proposed; "
             "*final* = what is drawn after the Creator's guards.", "",
             "| Model | rule | LLM | final | invalid replies | warm s / prompt | load s | on GPU |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for model, res in results.items():
        rows = res["rows"]
        n = sum(r["n"] for r in rows)
        pct = lambda k: f"{100 * sum(r[k] for r in rows) / n:.0f}% ({sum(r[k] for r in rows)}/{n})"  # noqa: E731
        mem = res["mem"]
        gpu = f"{100 * mem['size_vram'] / mem['size']:.0f}% of {mem['size'] / 2**30:.1f} GB" if mem.get("size") else "?"
        lines.append(f"| {model} | {pct('rule')} | {pct('llm')} | {pct('final')} | {sum(r['invalid'] for r in rows)} | "
                     f"{sum(r['ms'] for r in rows) / len(rows) / 1000:.1f} | {res['load_ms'] / 1000:.1f} | {gpu} |")
    lines += ["", "## Errors after guards (final shape not in gold set)", ""]
    for model, res in results.items():
        wrong = {f"{r['prompt']}:{k}": v for r in res["rows"] for k, v in r["wrong_final"].items()}
        lines.append(f"- **{model}**: " + (", ".join(f"`{k}`→{v}" for k, v in wrong.items()) or "none"))
    lines += ["", "## Labels, style, summary", "", "| Model | labels applied | labels rejected | style = prompt's style_hint | minor layers in summaries |",
              "| --- | --- | --- | --- | --- |"]
    for model, res in results.items():
        rows = res["rows"]
        lines.append(f"| {model} | {sum(r['labels_applied'] for r in rows)} | {sum(r['labels_rejected'] for r in rows)} | "
                     f"{sum(r['style'] == r['style_gold'] for r in rows if r['style_gold'])}/{sum(1 for r in rows if r['style_gold'])} "
                     f"({', '.join(r['prompt'].split('_')[0] + '=' + r['style'] for r in rows if not r['style_gold'])}) | {sum(r['summary_minor'] for r in rows)} |")
    lines += ["", "*style*: how often the plan's 2D/3D suggestion matches the author's `style_hint` on prompts that "
              "set one; in brackets what it suggested for prompts without one (there the suggestion is applied)."]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
