"""SQLite history: diagrams and their versions (prompt + settings + IR)."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

from .ir import DiagramIR

DATA_DIR = Path(__file__).resolve().parent.parent / "userdata"


class Store:
    def __init__(self, path: Path | None = None):
        path = path or DATA_DIR / "archdiagram.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS diagrams (
            id TEXT PRIMARY KEY, title TEXT, mode TEXT, created REAL, updated REAL, thumb TEXT);
        CREATE TABLE IF NOT EXISTS versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, diagram_id TEXT, created REAL,
            prompt TEXT, settings TEXT, ir TEXT,
            FOREIGN KEY(diagram_id) REFERENCES diagrams(id) ON DELETE CASCADE);
        CREATE INDEX IF NOT EXISTS ix_versions ON versions(diagram_id, id);
        """)
        self.db.commit()

    def save(self, ir: DiagramIR, thumb: str, diagram_id: str | None = None, replace_latest: bool = False) -> tuple[str, int]:
        now = time.time()
        mode = ir.settings.get("mode", "module")
        if diagram_id and self.db.execute("SELECT 1 FROM diagrams WHERE id=?", (diagram_id,)).fetchone():
            self.db.execute("UPDATE diagrams SET title=?, mode=?, updated=?, thumb=? WHERE id=?",
                            (ir.title, mode, now, thumb, diagram_id))
        else:
            diagram_id = uuid.uuid4().hex[:12]
            self.db.execute("INSERT INTO diagrams VALUES (?,?,?,?,?,?)", (diagram_id, ir.title, mode, now, now, thumb))
        latest = self.db.execute("SELECT id FROM versions WHERE diagram_id=? ORDER BY id DESC LIMIT 1",
                                 (diagram_id,)).fetchone()
        payload = (ir.prompt, json.dumps(ir.settings), ir.model_dump_json())
        if replace_latest and latest:
            self.db.execute("UPDATE versions SET prompt=?, settings=?, ir=?, created=? WHERE id=?",
                            payload + (now, latest["id"]))
            vid = latest["id"]
        else:
            cur = self.db.execute("INSERT INTO versions (diagram_id, created, prompt, settings, ir) VALUES (?,?,?,?,?)",
                                  (diagram_id, now) + payload)
            vid = cur.lastrowid
        self.db.commit()
        return diagram_id, vid

    def list(self) -> list[dict]:
        rows = self.db.execute("""SELECT d.id, d.title, d.mode, d.created, d.updated,
                                  (SELECT COUNT(*) FROM versions v WHERE v.diagram_id=d.id) AS versions
                                  FROM diagrams d ORDER BY d.updated DESC""").fetchall()
        return [dict(r) for r in rows]

    def thumb(self, diagram_id: str) -> str | None:
        r = self.db.execute("SELECT thumb FROM diagrams WHERE id=?", (diagram_id,)).fetchone()
        return r["thumb"] if r else None

    def get(self, diagram_id: str, version: int | None = None, raw: bool = False) -> dict | None:
        """`ir` has the canvas edits applied (what the user sees and exports); raw=True gives the
        stored automatic layout with its `edits` overlay."""
        q = "SELECT * FROM versions WHERE diagram_id=?" + (" AND id=?" if version else "") + " ORDER BY id DESC LIMIT 1"
        r = self.db.execute(q, (diagram_id, version) if version else (diagram_id,)).fetchone()
        if not r:
            return None
        ir = DiagramIR.model_validate_json(r["ir"])
        if not raw and ir.edits:
            from .edits import apply_edits
            ir = apply_edits(ir)
        return {"diagram_id": diagram_id, "version": r["id"], "created": r["created"], "prompt": r["prompt"],
                "settings": json.loads(r["settings"]), "ir": ir}

    def versions(self, diagram_id: str) -> list[dict]:
        rows = self.db.execute("SELECT id, created FROM versions WHERE diagram_id=? ORDER BY id DESC", (diagram_id,))
        return [dict(r) for r in rows]

    def delete(self, diagram_id: str):
        self.db.execute("DELETE FROM versions WHERE diagram_id=?", (diagram_id,))
        self.db.execute("DELETE FROM diagrams WHERE id=?", (diagram_id,))
        self.db.commit()

    def duplicate(self, diagram_id: str) -> str | None:
        got = self.get(diagram_id, raw=True)
        if not got:
            return None
        ir = got["ir"]
        ir.title = ir.title + " (copy)"
        new_id, _ = self.save(ir, self.thumb(diagram_id) or "")
        return new_id
