"""Minimal Ollama client (standard library only; talks to the local server).

Every call uses JSON-schema constrained output (`format=<schema>`), temperature 0
and a fixed seed, and every reply is re-validated with Pydantic. Nothing here
ever leaves the machine: the default host is 127.0.0.1.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

# Default chosen by bench/creator_bench.py (see bench/RESULTS.md); others stay selectable.
DEFAULT_MODEL = "qwen2.5-coder:7b"
CANDIDATE_MODELS = ["qwen2.5-coder:7b", "qwen3.5:9b", "llama3.1:8b"]

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


def host() -> str:
    h = os.environ.get("OLLAMA_HOST", "").strip() or "127.0.0.1:11434"
    if h.startswith("0.0.0.0"):
        h = "127.0.0.1" + h[len("0.0.0.0"):]
    if not h.startswith("http"):
        h = "http://" + h
    if h.count(":") == 1:          # scheme only, no port
        h += ":11434"
    return h.rstrip("/")


def _request(path: str, body: dict | None = None, timeout: float = 5.0) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(host() + path, data=data, method="POST" if body is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")
        raise LLMError(f"Ollama {path}: HTTP {e.code} {msg[:300]}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        raise LLMError(f"Ollama is not reachable at {host()} ({e})") from e


def status(timeout: float = 1.5) -> dict:
    """{'available': bool, 'version': str, 'models': [names], 'default': str, 'error': str}"""
    out = {"available": False, "version": "", "models": [], "default": DEFAULT_MODEL,
           "candidates": CANDIDATE_MODELS, "error": ""}
    try:
        out["version"] = _request("/api/version", timeout=timeout).get("version", "")
        out["models"] = sorted({m["name"] for m in _request("/api/tags", timeout=timeout).get("models", [])
                                if not m["name"].startswith("llamacpp:")})
        out["available"] = True
    except LLMError as e:
        out["error"] = str(e)
    return out


def has_model(name: str, models: list[str]) -> bool:
    return name in models or (":" not in name and f"{name}:latest" in models)


def pick_model(requested: str | None, models: list[str]) -> str | None:
    """Requested model if installed, else the default, else the first installed candidate."""
    for m in [requested, DEFAULT_MODEL, *CANDIDATE_MODELS]:
        if m and has_model(m, models):
            return m
    return None


def ollama_exe() -> str | None:
    exe = shutil.which("ollama")
    if exe:
        return exe
    if sys.platform == "win32":
        p = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if p.exists():
            return str(p)
    return None


def ensure_running(wait: float = 8.0) -> bool:
    """Start `ollama serve` in the background if it is installed but not running."""
    if status(0.8)["available"]:
        return True
    exe = ollama_exe()
    if not exe:
        return False
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
    try:
        subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
    except OSError:
        return False
    t0 = time.time()
    while time.time() - t0 < wait:
        if status(0.8)["available"]:
            return True
        time.sleep(0.4)
    return False


def chat_json(model: str, system: str, user: str, schema: type[T], *, timeout: float = 300.0,
              retries: int = 1, num_ctx: int = 4096, images: list[str] | None = None) -> tuple[T, dict]:
    """One constrained-JSON chat call. Returns (validated object, stats).

    Retries once with the validation error appended if the reply does not
    validate (constrained decoding makes this rare, but e.g. maxLength is not
    enforced by every backend)."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if images:
        messages[1]["images"] = images
    stats = {"model": model, "calls": 0, "ms": 0, "eval_tokens": 0, "retries": 0}
    last = ""
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        body = {"model": model, "messages": messages, "stream": False, "think": False,
                "format": schema.model_json_schema(), "keep_alive": "15m",
                "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx}}
        r = _request("/api/chat", body, timeout=timeout)
        stats["calls"] += 1
        stats["ms"] += int((time.perf_counter() - t0) * 1000)
        stats["eval_tokens"] += int(r.get("eval_count", 0))
        content = (r.get("message") or {}).get("content", "")
        try:
            return schema.model_validate_json(content), stats
        except ValidationError as e:
            last = str(e)
            stats["retries"] += 1
            messages = messages[:2] + [{"role": "assistant", "content": content},
                                       {"role": "user", "content": f"That reply was invalid:\n{last[:800]}\n"
                                                                   "Reply again with valid JSON only."}]
    raise LLMError(f"{model} gave no valid reply after {retries + 1} tries: {last[:300]}")


def chat_text(model: str, system: str, user: str, *, timeout: float = 600.0, num_ctx: int = 8192,
              num_predict: int = 1500, history: list | None = None) -> tuple[str, dict]:
    """One free-text chat call (temperature 0). Used for the code -> prompt draft,
    whose output is checked by the prompt linter instead of a JSON schema."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}] + (history or [])
    t0 = time.perf_counter()
    body = {"model": model, "messages": messages, "stream": False, "think": False, "keep_alive": "15m",
            "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": num_predict}}
    r = _request("/api/chat", body, timeout=timeout)
    content = (r.get("message") or {}).get("content", "")
    return content, {"model": model, "ms": int((time.perf_counter() - t0) * 1000),
                     "eval_tokens": int(r.get("eval_count", 0))}
