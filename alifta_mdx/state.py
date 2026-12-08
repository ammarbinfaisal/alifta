"""
SQLite state: the single source of truth for what has been done.

Pausable / resumable:
  * every page's latest MDX, status, issues and token use live in `pages`;
    every LLM attempt is kept in `attempts` (an audit trail of repairs);
  * `python -m alifta_mdx pause` sets a flag that workers check between
    pages, so they stop cleanly after the page in flight;
  * killing the process is also safe: a page left `in_progress` is redone
    on the next `run`, and finished pages are never redone (unless --force).

WAL mode lets the two volume workers and status/verify readers share it.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from .config import paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS volumes (
    vol          INTEGER PRIMARY KEY,
    pdf          TEXT NOT NULL,
    total_pages  INTEGER,
    status       TEXT NOT NULL DEFAULT 'pending',  -- pending | running | paused | done | crashed
    started      TEXT,
    finished     TEXT,
    note         TEXT
);
CREATE TABLE IF NOT EXISTS pages (
    vol               INTEGER NOT NULL,
    pdf_page          INTEGER NOT NULL,
    kind              TEXT,                  -- text | scan
    status            TEXT NOT NULL,         -- in_progress | ok | warn | failed
    stage             TEXT,                  -- page | volume
    attempts          INTEGER DEFAULT 0,
    mdx               TEXT,
    issues            TEXT,                  -- JSON list
    metrics           TEXT,                  -- JSON object
    volume_repaired   INTEGER DEFAULT 0,
    calls             INTEGER DEFAULT 0,
    prompt_tokens     INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    reasoning_tokens  INTEGER DEFAULT 0,
    seconds           REAL DEFAULT 0,
    model             TEXT,
    updated           TEXT,
    PRIMARY KEY (vol, pdf_page)
);
CREATE TABLE IF NOT EXISTS attempts (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    vol               INTEGER NOT NULL,
    pdf_page          INTEGER NOT NULL,
    stage             TEXT,
    attempt           INTEGER,
    mdx               TEXT,
    issues            TEXT,
    metrics           TEXT,
    error             TEXT,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    reasoning_tokens  INTEGER,
    seconds           REAL,
    created           TEXT
);
CREATE INDEX IF NOT EXISTS attempts_page ON attempts (vol, pdf_page);
CREATE TABLE IF NOT EXISTS verifications (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run       TEXT,
    vol       INTEGER,
    pdf_page  INTEGER,
    verdict   TEXT,
    report    TEXT,
    created   TEXT
);
CREATE TABLE IF NOT EXISTS control (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class State:
    def __init__(self, path: Optional[Path] = None) -> None:
        path = path or paths().work / "state.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=60000")
        self.db.executescript(SCHEMA)

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    # ---- control ---------------------------------------------------------
    def set_flag(self, key: str, value: Optional[str]) -> None:
        with self.tx() as db:
            if value is None:
                db.execute("DELETE FROM control WHERE key=?", (key,))
            else:
                db.execute("INSERT INTO control(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                           (key, value))

    def paused(self) -> bool:
        row = self.db.execute("SELECT value FROM control WHERE key='pause'").fetchone()
        return bool(row and row["value"] == "1")

    # ---- volumes ---------------------------------------------------------
    def upsert_volume(self, vol: int, pdf: str, total_pages: int) -> None:
        with self.tx() as db:
            db.execute("INSERT INTO volumes(vol, pdf, total_pages) VALUES(?, ?, ?) "
                       "ON CONFLICT(vol) DO UPDATE SET pdf=excluded.pdf, total_pages=excluded.total_pages",
                       (vol, pdf, total_pages))

    def set_volume(self, vol: int, status: str, note: Optional[str] = None) -> None:
        with self.tx() as db:
            if status == "running":
                db.execute("UPDATE volumes SET status=?, started=COALESCE(started, ?), note=? WHERE vol=?",
                           (status, now(), note, vol))
            else:
                db.execute("UPDATE volumes SET status=?, finished=?, note=? WHERE vol=?",
                           (status, now() if status == "done" else None, note, vol))

    def volume(self, vol: int) -> Optional[sqlite3.Row]:
        return self.db.execute("SELECT * FROM volumes WHERE vol=?", (vol,)).fetchone()

    # ---- pages -----------------------------------------------------------
    def page(self, vol: int, p: int) -> Optional[sqlite3.Row]:
        return self.db.execute("SELECT * FROM pages WHERE vol=? AND pdf_page=?", (vol, p)).fetchone()

    def pages(self, vol: Optional[int] = None) -> list[sqlite3.Row]:
        if vol is None:
            return self.db.execute("SELECT * FROM pages ORDER BY vol, pdf_page").fetchall()
        return self.db.execute("SELECT * FROM pages WHERE vol=? ORDER BY pdf_page", (vol,)).fetchall()

    def page_mdx(self, vol: int) -> list[tuple[int, str]]:
        rows = self.db.execute("SELECT pdf_page, mdx FROM pages WHERE vol=? AND mdx IS NOT NULL AND mdx != '' "
                               "ORDER BY pdf_page", (vol,)).fetchall()
        return [(r["pdf_page"], r["mdx"]) for r in rows]

    def mark_in_progress(self, vol: int, p: int, kind: str, model: str) -> None:
        with self.tx() as db:
            db.execute("INSERT INTO pages(vol, pdf_page, kind, status, model, updated) VALUES(?, ?, ?, 'in_progress', ?, ?) "
                       "ON CONFLICT(vol, pdf_page) DO UPDATE SET status='in_progress', kind=excluded.kind, "
                       "model=excluded.model, updated=excluded.updated",
                       (vol, p, kind, model, now()))

    def record_attempt(self, vol: int, p: int, stage: str, attempt: int, mdx: str, issues: list[dict],
                       metrics: dict, usage: Any, error: Optional[str] = None) -> None:
        with self.tx() as db:
            db.execute("INSERT INTO attempts(vol, pdf_page, stage, attempt, mdx, issues, metrics, error, prompt_tokens, "
                       "completion_tokens, reasoning_tokens, seconds, created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (vol, p, stage, attempt, mdx, json.dumps(issues, ensure_ascii=False), json.dumps(metrics),
                        error, usage.prompt_tokens, usage.completion_tokens, usage.reasoning_tokens, usage.seconds, now()))

    def save_page(self, vol: int, p: int, *, kind: str, status: str, stage: str, attempts: int, mdx: str,
                  issues: list[dict], metrics: dict, usage: Any, model: str) -> None:
        with self.tx() as db:
            db.execute(
                "INSERT INTO pages(vol, pdf_page, kind, status, stage, attempts, mdx, issues, metrics, calls, prompt_tokens, "
                "completion_tokens, reasoning_tokens, seconds, model, updated) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(vol, pdf_page) DO UPDATE SET kind=excluded.kind, status=excluded.status, stage=excluded.stage, "
                "attempts=excluded.attempts, mdx=excluded.mdx, issues=excluded.issues, metrics=excluded.metrics, "
                "calls=pages.calls+excluded.calls, prompt_tokens=pages.prompt_tokens+excluded.prompt_tokens, "
                "completion_tokens=pages.completion_tokens+excluded.completion_tokens, "
                "reasoning_tokens=pages.reasoning_tokens+excluded.reasoning_tokens, seconds=pages.seconds+excluded.seconds, "
                "model=excluded.model, updated=excluded.updated",
                (vol, p, kind, status, stage, attempts, mdx, json.dumps(issues, ensure_ascii=False), json.dumps(metrics),
                 usage.calls, usage.prompt_tokens, usage.completion_tokens, usage.reasoning_tokens, usage.seconds,
                 model, now()))

    def set_page_fields(self, vol: int, p: int, **fields: Any) -> None:
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.tx() as db:
            db.execute(f"UPDATE pages SET {cols} WHERE vol=? AND pdf_page=?", (*fields.values(), vol, p))

    # ---- verification ----------------------------------------------------
    def record_verification(self, run: str, vol: int, p: int, verdict: str, report: dict) -> None:
        with self.tx() as db:
            db.execute("INSERT INTO verifications(run, vol, pdf_page, verdict, report, created) VALUES(?,?,?,?,?,?)",
                       (run, vol, p, verdict, json.dumps(report, ensure_ascii=False), now()))
