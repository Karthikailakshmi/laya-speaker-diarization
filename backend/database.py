"""SQLite persistence. Parameterised SQL only, foreign keys on, explicit transactions."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, filename TEXT NOT NULL, stored_path TEXT, audio_format TEXT, file_size_bytes INTEGER,
  audio_duration_s REAL, status TEXT NOT NULL DEFAULT 'queued', stage TEXT, error_message TEXT,
  demo_mode INTEGER NOT NULL DEFAULT 0,
  transcription_model TEXT, transcription_demo INTEGER NOT NULL DEFAULT 0,
  diarization_model TEXT, diarization_demo INTEGER NOT NULL DEFAULT 0,
  laya_version TEXT, config_json TEXT,
  transcription_latency_s REAL, diarization_latency_s REAL, speaker_detection_latency_s REAL, laya_speaker_latency_s REAL, laya_latency_s REAL, retry_latency_s REAL,
  cumulative_latency_s REAL, end_to_end_s REAL, rtf REAL,
  num_speakers INTEGER, num_segments INTEGER, warnings_json TEXT,
  created_at TEXT NOT NULL, completed_at TEXT
);
CREATE TABLE IF NOT EXISTS speakers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  label TEXT NOT NULL, raw_label TEXT, total_speaking_s REAL NOT NULL DEFAULT 0, segment_count INTEGER NOT NULL DEFAULT 0,
  UNIQUE(session_id, label)
);
CREATE TABLE IF NOT EXISTS segments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  seq INTEGER NOT NULL,
  speaker_id INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
  transcript TEXT NOT NULL DEFAULT '', start_s REAL, end_s REAL, duration_s REAL, evidence_json TEXT,
  UNIQUE(session_id, seq)
);
CREATE TABLE IF NOT EXISTS laya_decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
  attempt INTEGER NOT NULL CHECK (attempt >= 0),
  retry_count INTEGER NOT NULL CHECK (retry_count >= 0),
  speaker_label TEXT, start_s REAL, end_s REAL, duration_s REAL, transcript TEXT,
  confidence REAL CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
  evidence_score REAL NOT NULL CHECK (evidence_score >= 1.0 AND evidence_score <= 10.0),
  decision TEXT NOT NULL CHECK (decision IN ('ACCEPT','RETRY','UNRESOLVED')),
  reasoning TEXT NOT NULL, decision_latency_s REAL NOT NULL, retry_latency_s REAL NOT NULL DEFAULT 0,
  retry_stage TEXT, retry_stage_applied TEXT, error TEXT, evidence_json TEXT,
  created_at TEXT NOT NULL,
  UNIQUE(segment_id, attempt)
);
CREATE INDEX IF NOT EXISTS idx_segments_session ON segments(session_id);
CREATE INDEX IF NOT EXISTS idx_decisions_segment ON laya_decisions(segment_id);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def connect(path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=30, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(path)
    try:
        conn.executescript(SCHEMA)
        for col in ("speaker_detection_latency_s", "laya_speaker_latency_s"):  # databases created before these columns
            if col not in _columns(conn, "sessions"):
                conn.execute(f"ALTER TABLE sessions ADD COLUMN {col} REAL")
    finally:
        conn.close()


@contextmanager
def transaction(conn: sqlite3.Connection):
    conn.execute("BEGIN")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def _columns(conn, table) -> set:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}


def create_session(conn, session_id: str, filename: str, **fields) -> None:
    cols = _columns(conn, "sessions")
    data = {"id": session_id, "filename": filename, "created_at": now_iso(), **fields}
    bad = set(data) - cols
    if bad:
        raise ValueError(f"Unknown session columns: {bad}")
    keys = list(data)
    with transaction(conn):
        conn.execute(f"INSERT INTO sessions ({','.join(keys)}) VALUES ({','.join('?' * len(keys))})",
                     [data[k] for k in keys])


def update_session(conn, session_id: str, **fields) -> None:
    if not fields:
        return
    bad = set(fields) - _columns(conn, "sessions")
    if bad:
        raise ValueError(f"Unknown session columns: {bad}")
    with transaction(conn):
        conn.execute(f"UPDATE sessions SET {','.join(f'{k}=?' for k in fields)} WHERE id=?",
                     [*fields.values(), session_id])


def get_session(conn, session_id: str):
    return conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()


def list_sessions(conn):
    return conn.execute("SELECT * FROM sessions ORDER BY created_at DESC").fetchall()


def delete_session(conn, session_id: str) -> bool:
    with transaction(conn):
        cur = conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
    return cur.rowcount > 0


def insert_speaker(conn, session_id, label, raw_label=None) -> int:
    cur = conn.execute("INSERT INTO speakers (session_id,label,raw_label) VALUES (?,?,?)",
                       (session_id, label, raw_label))
    return cur.lastrowid


def update_speaker_totals(conn, speaker_id, total_s, count) -> None:
    conn.execute("UPDATE speakers SET total_speaking_s=?, segment_count=? WHERE id=?", (total_s, count, speaker_id))


def insert_segment(conn, session_id, seq, speaker_id, transcript, start_s, end_s, duration_s, evidence_json) -> int:
    cur = conn.execute(
        "INSERT INTO segments (session_id,seq,speaker_id,transcript,start_s,end_s,duration_s,evidence_json) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (session_id, seq, speaker_id, transcript, start_s, end_s, duration_s, evidence_json))
    return cur.lastrowid


def update_segment(conn, segment_id, transcript, start_s, end_s, duration_s, evidence_json) -> None:
    conn.execute("UPDATE segments SET transcript=?,start_s=?,end_s=?,duration_s=?,evidence_json=? WHERE id=?",
                 (transcript, start_s, end_s, duration_s, evidence_json, segment_id))


def insert_decision(conn, segment_id: int, d: dict) -> int:
    cur = conn.execute(
        "INSERT INTO laya_decisions (segment_id,attempt,retry_count,speaker_label,start_s,end_s,duration_s,transcript,"
        "confidence,evidence_score,decision,reasoning,decision_latency_s,retry_latency_s,retry_stage,"
        "retry_stage_applied,error,evidence_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (segment_id, d["attempt"], d["retry_count"], d.get("speaker_id"), d.get("start"), d.get("end"),
         d.get("duration"), d.get("transcript"), d.get("confidence"), d["evidence_score"], d["decision"],
         d["reasoning"], d["latency_s"], d.get("retry_latency_s", 0.0), d.get("retry_stage"),
         d.get("retry_stage_applied"), d.get("error"), d.get("evidence_json"), now_iso()))
    return cur.lastrowid


def get_speakers(conn, session_id):
    return conn.execute("SELECT * FROM speakers WHERE session_id=? ORDER BY id", (session_id,)).fetchall()


def get_segment_rows(conn, session_id):
    return conn.execute(
        "SELECT s.*, sp.label AS speaker FROM segments s JOIN speakers sp ON sp.id=s.speaker_id "
        "WHERE s.session_id=? ORDER BY s.start_s, s.seq", (session_id,)).fetchall()


def get_decision_rows(conn, session_id):
    return conn.execute(
        "SELECT d.* FROM laya_decisions d JOIN segments s ON s.id=d.segment_id "
        "WHERE s.session_id=? ORDER BY d.segment_id, d.attempt", (session_id,)).fetchall()
