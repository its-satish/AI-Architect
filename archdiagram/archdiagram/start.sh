#!/usr/bin/env sh
# Linux / macOS: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt, then ./start.sh
cd "$(dirname "$0")"
PY=".venv/bin/python"; [ -x "$PY" ] || PY=python3
exec "$PY" -m archdiag.server --port 8765 --open
