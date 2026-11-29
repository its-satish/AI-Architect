"""Draft a diagram prompt from research code (M2, UI tab "From code").

Two independent drafts, then a cross-check:
  exact : PyTorch only — `fxdraft.draft_exact` traces the model with torch.fx
          (exact layers, order, skips, repeats, shapes), in an isolated process;
  llm   : the local LLM fills the template with `template.HELPER_PROMPT`
          (works for any framework; gives readable module names + purposes).
          Its draft is linted; on lint errors it gets one retry with the errors.
  check : layer-kind counts (conv, attention, norm, ... x repeat) of the two
          drafts are compared and every difference is flagged.

Both drafts are linted before they are shown. The recommended draft is the LLM
one only when it agrees with the trace; otherwise the exact one.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from typing import Callable, Iterator

from . import llm
from .fxdraft import draft_exact
from .parser import parse
from .shapes import SHAPES, infer_shape
from .template import HELPER_PROMPT, TEMPLATE

from pydantic import BaseModel, ConfigDict, Field, create_model

CAT_NAMES = {"conv": "convolution", "attn": "attention", "norm": "normalisation", "act": "activation",
             "drop": "dropout", "rnn": "recurrent", "dense": "linear / dense", "pool": "pooling",
             "embed": "embedding", "op": "operator"}


class _Skip(Exception):
    pass


def is_pytorch(code: str) -> bool:
    return bool(re.search(r"^\s*(import torch|from torch)", code, re.M)) or "nn.Module" in code


def clean_reply(text: str) -> str:
    """LLM reply -> prompt text: drop code fences and chatter before `## DIAGRAM`."""
    m = re.search(r"```[a-zA-Z]*\n(.*?)```", text, re.S)
    if m and "## DIAGRAM" in m.group(1):
        text = m.group(1)
    i = text.find("## DIAGRAM")
    if i > 0:
        text = text[i:]
    j = text.find("## DIAGRAM", 10)                # small models sometimes start over
    if j > 0:
        text = text[:j]
    return text.strip() + "\n"


def layer_counts(prompt: str) -> tuple[Counter, int]:
    """Component kinds weighted by the module's repeat, and the number of modules."""
    doc = parse(prompt, set(SHAPES))
    c: Counter = Counter()
    for mod in doc.modules.values():
        rep = mod.repeat if isinstance(getattr(mod, "repeat", 1), int) else 1
        for it in mod.components.values():
            shape = it.attrs.get("shape") if it.attrs.get("shape") in SHAPES else infer_shape(f"{it.type} {it.text}")
            c[SHAPES[shape].cat] += max(1, rep)
    return c, len(doc.modules)


def cross_check(exact: str, other: str) -> list[str]:
    a, ma = layer_counts(exact)
    b, mb = layer_counts(other)
    diffs = []
    for cat in sorted(set(a) | set(b), key=lambda k: -max(a[k], b[k])):
        if a[cat] != b[cat]:
            diffs.append(f"{CAT_NAMES.get(cat, cat)} layers: code has {a[cat]}, LLM draft has {b[cat]}")
    if ma != mb:
        diffs.append(f"modules: trace found {ma}, LLM draft has {mb} (grouping differs; not an error by itself)")
    return diffs


POLISH_SYSTEM = """You name the parts of a traced PyTorch model for a research-paper figure.
You get the exact module list (ids, class names, layers) and the source code.
Return a figure title (at most 8 words), and for every module a short display name
(at most 4 words, the way a paper would name the stage) and a purpose (at most 12 words).
Do not mention layers that are not listed. Reply with JSON only."""


class _S(BaseModel):
    model_config = ConfigDict(extra="ignore")


def polish_schema(module_ids: list[str]) -> type[BaseModel]:
    mod = create_model("Naming", __base__=_S, name=(str, Field(max_length=40)), purpose=(str, Field(max_length=100)))
    fields = {f"m{i}": (mod, Field(alias=mid)) for i, mid in enumerate(module_ids)}
    mods = create_model("Modules", __base__=_S, **fields)
    return create_model("Polish", __base__=_S, title=(str, Field(max_length=80)), modules=(mods, ...))


def polish(exact: str, code: str, model: str, chat_json: Callable) -> tuple[str, list[str]]:
    """Fill title / module names / purposes of the exact draft. Structure is untouched:
    only the `title:`, `## MODULE id: name` and `purpose:` lines are (re)written."""
    doc = parse(exact, set(SHAPES))
    ids = list(doc.modules)
    listing = "\n".join(f"- {mid}: {m.name} — " + ", ".join(it.text for it in m.components.values())
                        + (f" (x{m.repeat})" if m.repeat > 1 else "") for mid, m in doc.modules.items())
    user = f"Modules:\n{listing}\n\nCode:\n{code.strip()[:6000]}"
    got, _ = chat_json(model, POLISH_SYSTEM, user, polish_schema(ids))
    data = got.model_dump(by_alias=True)
    log = []
    lines, cur = [], None
    for line in exact.splitlines():
        m = re.match(r"## MODULE ([\w-]+):\s*(.*)$", line)
        if line.startswith("title:") and data["title"].strip():
            lines.append(f"title: {' '.join(data['title'].split())}")
            log.append(f"title → {data['title'].strip()}")
            continue
        if m and m.group(1) in data["modules"]:
            cur = data["modules"][m.group(1)]
            name = " ".join(cur["name"].split()) or m.group(2)
            lines.append(f"## MODULE {m.group(1)}: {name}")
            if cur["purpose"].strip():
                lines.append(f"purpose: {' '.join(cur['purpose'].split())}")
            log.append(f"{m.group(1)}: {m.group(2)} → {name}")
            continue
        lines.append(line)
    return "\n".join(lines) + "\n", log


def _lint(text: str) -> list[dict]:
    return [i.to_dict() for i in parse(text, set(SHAPES)).issues]


def _errors(issues: list[dict]) -> list[dict]:
    return [i for i in issues if i.get("severity") == "error"]


def llm_user_prompt(code: str) -> str:
    return HELPER_PROMPT.format(template=TEMPLATE).replace("...paste your model code here...", code.strip())


def draft(code: str, input_shape: str = "", model: str | None = None, use_llm: bool = True,
          chat: Callable | None = None, status: Callable | None = None,
          chat_json: Callable | None = None, independent: bool = True) -> Iterator[dict]:
    """Yields step events, then {"type": "draft", ...}. `chat`/`status` are injectable for tests."""
    t0 = time.perf_counter()
    chat = chat or llm.chat_text
    chat_json = chat_json or llm.chat_json
    status = status or llm.status
    ms = lambda: int((time.perf_counter() - t0) * 1000)  # noqa: E731
    out = {"type": "draft", "exact": "", "exact_error": "", "exact_lint": [], "stats": {},
           "llm": "", "llm_error": "", "llm_lint": [], "llm_retry": False, "model": "",
           "diffs": [], "recommended": "", "polish": []}

    if is_pytorch(code):
        yield {"type": "step", "step": "trace", "status": "running"}
        r = draft_exact(code, input_shape)
        if r.get("ok"):
            out["exact"], out["stats"] = r["prompt"], r.get("stats", {})
            out["exact_lint"] = _lint(r["prompt"])
            note = r.get("note", "")
            yield {"type": "step", "step": "trace", "status": "done", "ms": ms(), "note": note}
        else:
            out["exact_error"] = r.get("error", "tracing failed")
            yield {"type": "step", "step": "trace", "status": "failed", "note": out["exact_error"], "ms": ms()}
    else:
        out["exact_error"] = "not PyTorch code: exact tracing skipped"
        yield {"type": "step", "step": "trace", "status": "off", "note": out["exact_error"]}

    if use_llm:
        yield {"type": "step", "step": "llm", "status": "running"}
        st = status()
        name = llm.pick_model(model, st.get("models", [])) if st.get("available") else None
        if not name:
            out["llm_error"] = st.get("error") or "no local model installed (ollama pull " + llm.DEFAULT_MODEL + ")"
            yield {"type": "step", "step": "llm", "status": "fallback", "note": out["llm_error"]}
        else:
            out["model"] = name
            try:
                if out["exact"] and not independent:
                    raise _Skip()
                user = llm_user_prompt(code)
                system = "You turn research code into structured architecture-diagram prompts. Output only the prompt."
                reply, _ = chat(name, system, user)
                text = clean_reply(reply)
                issues = _lint(text)
                if _errors(issues):                       # one auto-fix round, logged
                    out["llm_retry"] = True
                    errs = "\n".join(f"line {i['line']}: {i['message']}" for i in _errors(issues))
                    reply2, _ = chat(name, system, user, history=[
                        {"role": "assistant", "content": reply},
                        {"role": "user", "content": f"The prompt linter found these errors:\n{errs}\n"
                                                    "Output the full corrected prompt only."}])
                    text2 = clean_reply(reply2)
                    issues2 = _lint(text2)
                    if len(_errors(issues2)) <= len(_errors(issues)):
                        text, issues = text2, issues2
                out["llm"], out["llm_lint"] = text, issues
                yield {"type": "step", "step": "llm", "status": "done", "ms": ms()}
            except _Skip:
                yield {"type": "step", "step": "llm", "status": "off", "note": "independent draft off"}
            except llm.LLMError as e:
                out["llm_error"] = str(e)
                yield {"type": "step", "step": "llm", "status": "fallback", "note": str(e)[:200]}
            if out["exact"]:                              # names + purposes for the exact draft
                try:
                    text, out["polish"] = polish(out["exact"], code, name, chat_json)
                    if not _errors(_lint(text)):
                        out["exact"], out["exact_lint"] = text, _lint(text)
                except llm.LLMError as e:
                    out["polish"] = [f"naming failed: {e}"]
    else:
        yield {"type": "step", "step": "llm", "status": "off"}

    yield {"type": "step", "step": "check", "status": "running"}
    if out["exact"] and out["llm"] and not _errors(out["llm_lint"]):
        out["diffs"] = cross_check(out["exact"], out["llm"])
    llm_ok = bool(out["llm"]) and not _errors(out["llm_lint"])
    exact_ok = bool(out["exact"]) and not _errors(out["exact_lint"])
    layer_diffs = [d for d in out["diffs"] if not d.startswith("modules:")]
    if llm_ok and (not exact_ok or not layer_diffs):
        out["recommended"] = "llm"
    elif exact_ok:
        out["recommended"] = "exact"
    elif out["llm"]:
        out["recommended"] = "llm"
    yield {"type": "step", "step": "check", "status": "done", "ms": ms()}
    yield out
