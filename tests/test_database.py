import sqlite3

import pytest

from backend import database as db
from backend.laya_engine import LayaDecision


def dec(attempt, decision="RETRY", conf=0.5, score=5.0):
    return LayaDecision("001", "Speaker 1", 0.0, 2.0, 2.0, "hi", conf, score, decision, "because", 0.001, attempt, attempt,
                        {"k": 1}, retry_stage="diarization" if decision == "RETRY" else None).to_dict()


def make(conn):
    db.create_session(conn, "a", "a.wav", audio_duration_s=10.0)
    spk = db.insert_speaker(conn, "a", "Speaker 1", "SPK_A")
    seg = db.insert_segment(conn, "a", 1, spk, "hi", 0.0, 2.0, 2.0, "{}")
    return spk, seg


def test_init_is_idempotent_and_creates_tables(settings):
    db.init_db(settings.db_path)
    c = db.connect(settings.db_path)
    names = {r["name"] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"sessions", "speakers", "segments", "laya_decisions"} <= names
    assert c.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_session_round_trip(conn):
    db.create_session(conn, "x", "f.mp3", audio_duration_s=12.5, audio_format="mp3")
    db.update_session(conn, "x", status="completed", transcription_latency_s=1.25)
    r = db.get_session(conn, "x")
    assert (r["status"], r["audio_duration_s"], r["transcription_latency_s"]) == ("completed", 12.5, 1.25)
    with pytest.raises(ValueError):
        db.update_session(conn, "x", not_a_column=1)


def test_decision_history_persists_across_retries(conn):
    _, seg = make(conn)
    db.insert_decision(conn, seg, dec(0, "RETRY"))
    db.insert_decision(conn, seg, dec(1, "RETRY"))
    db.insert_decision(conn, seg, dec(2, "UNRESOLVED"))
    rows = db.get_decision_rows(conn, "a")
    assert [(r["attempt"], r["decision"]) for r in rows] == [(0, "RETRY"), (1, "RETRY"), (2, "UNRESOLVED")]
    with pytest.raises(sqlite3.IntegrityError):  # one row per segment+attempt
        db.insert_decision(conn, seg, dec(1))


def test_constraints_reject_invalid_values(conn):
    _, seg = make(conn)
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_decision(conn, seg, dec(0, conf=1.5))
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_decision(conn, seg, dec(0, score=11.0))
    bad = dec(0); bad["decision"] = "MAYBE"
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_decision(conn, seg, bad)


def test_null_confidence_allowed_for_errors(conn):
    _, seg = make(conn)
    db.insert_decision(conn, seg, dec(0, "UNRESOLVED", conf=None, score=1.0))
    assert db.get_decision_rows(conn, "a")[0]["confidence"] is None


def test_foreign_keys_and_cascade(conn):
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_speaker(conn, "missing-session", "Speaker 1")
    _, seg = make(conn)
    db.insert_decision(conn, seg, dec(0))
    db.delete_session(conn, "a")
    assert conn.execute("SELECT COUNT(*) FROM laya_decisions").fetchone()[0] == 0


def test_transaction_rolls_back(conn):
    with pytest.raises(RuntimeError):
        with db.transaction(conn):
            conn.execute("INSERT INTO sessions (id,filename,created_at) VALUES ('r','r.wav','now')")
            raise RuntimeError("boom")
    assert db.get_session(conn, "r") is None


def test_parameterised_queries_resist_injection(conn):
    db.create_session(conn, "x'; DROP TABLE sessions;--", "evil.wav")
    assert db.get_session(conn, "x'; DROP TABLE sessions;--") is not None
    assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1
