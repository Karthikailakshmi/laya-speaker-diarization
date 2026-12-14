import csv
import json
import math

import pytest

from backend import database as db, reports
from backend.metrics import calibration_report, compute_rtf, fmt_duration, fmt_timestamp, latency_summary, segment_duration, speaker_totals
from backend.pipeline import Seg, assign_words, build_segments, label_map, normalize_turns
from backend.models import Turn, Word


# ---- helpers / metrics ----
def test_fmt_duration_rules():
    assert fmt_duration(0.0123) == "12.3 ms" and fmt_duration(0.25) == "250 ms"
    assert fmt_duration(12.4512) == "12.45 s" and fmt_duration(59.999) == "60.00 s"
    assert fmt_duration(141) == "2.35 min" and fmt_duration(None) == "n/a"


def test_timestamp_and_segment_duration():
    assert fmt_timestamp(75.5) == "01:15.500"
    assert segment_duration(1.25, 3.75) == 2.5 and segment_duration(3, 3) is None and segment_duration(None, 2) is None


def test_latency_and_rtf_calculations():
    lat = latency_summary(2.0, 3.0, 0.5, 0.25, 4.0)
    assert lat["cumulative_s"] == 5.75 and lat["overlap_saved_s"] == pytest.approx(1.75)  # concurrency: sum > wall clock
    assert compute_rtf(30, 60) == 0.5 and compute_rtf(None, 60) is None and compute_rtf(5, 0) is None


def test_calibration_report():
    r = calibration_report([(0.9, True), (0.9, True), (0.1, False), (0.2, False)], bins=5)
    assert r["n"] == 4 and 0 <= r["ece"] <= 1 and 0 <= r["brier"] <= 1


def test_normalize_turns_drops_invalid_and_merges():
    turns, dropped = normalize_turns([Turn("A", 0, 1), Turn("A", 1.1, 2), Turn("B", 2, 1), Turn("", 0, 1), Turn("B", float("nan"), 3), Turn("B", 3, 4)])
    assert dropped == 3 and [(t.speaker, t.start, t.end) for t in turns] == [("A", 0, 2), ("B", 3, 4)]


def test_label_map_by_first_appearance():
    assert label_map([Turn("Z", 5, 6), Turn("Q", 0, 1)]) == {"Q": "Speaker 1", "Z": "Speaker 2"}


def test_segment_building_and_word_assignment():
    turns = [Turn("Speaker 1", 0, 2), Turn("Speaker 2", 2.2, 4)]
    words = [Word(0.1, 0.5, "a"), Word(1.0, 1.5, "b"), Word(2.3, 2.8, "c"), Word(3.5, 3.9, "d"), Word(30, 31, "far")]
    segs, orphans = build_segments(turns, words, [])
    assert orphans == 1 and [s.text for s in segs] == ["a b", "c d"]
    assert all(s.features["boundary_quality"] == 1.0 and s.features["overlap_ratio"] == 0 for s in segs)


def test_overlap_feature():
    segs, _ = build_segments([Turn("Speaker 1", 0, 4), Turn("Speaker 2", 3, 6)], [Word(0.5, 1, "x"), Word(4, 5, "y")], [])
    assert segs[0].features["overlap_ratio"] == pytest.approx(0.25) and segs[0].features["overlapping_speakers"] == ["Speaker 2"]


# ---- full pipeline (DEMO adapters: synthetic, exercises every code path) ----
def test_pipeline_persists_and_every_segment_decided(conn, demo_session):
    ses = db.get_session(conn, demo_session)
    assert ses["status"] == "completed" and ses["demo_mode"] == 1 and ses["num_segments"] > 0
    views = reports.load_segment_views(conn, demo_session)
    assert len(views) == ses["num_segments"]
    for v in views:
        assert v["current"] is not None and v["current"]["decision"] in ("ACCEPT", "UNRESOLVED")  # never ends on RETRY
        assert v["history"][-1]["attempt"] == len(v["history"]) - 1
        assert v["duration_s"] == pytest.approx(v["end_s"] - v["start_s"])


def test_pipeline_retry_limit_and_history(conn, demo_session, settings):
    views = reports.load_segment_views(conn, demo_session)
    max_r = settings.laya.max_retries
    assert all(v["current"]["retry_count"] <= max_r for v in views)
    retried = [v for v in views if len(v["history"]) > 1]
    assert retried, "demo scenario must exercise retries"
    for v in retried:
        assert all(h["decision"] == "RETRY" for h in v["history"][:-1])
        assert all(h["retry_stage_applied"] for h in v["history"][1:])
    decs = {v["current"]["decision"] for v in views}
    assert decs == {"ACCEPT", "UNRESOLVED"}
    recovered = [v for v in retried if v["current"]["decision"] == "ACCEPT"]
    assert recovered and any(v["current"]["decision"] == "UNRESOLVED" and len(v["history"]) == max_r + 1 for v in retried)


def test_speaker_grouping_keeps_individual_decisions(conn, demo_session):
    rep = reports.build_report(conn, demo_session)
    flat = {v["segment_id"]: v["current"]["decision"] for v in rep["segments"]}
    grouped = {v["segment_id"]: v["current"]["decision"] for segs in rep["segments_by_speaker"].values() for v in segs}
    assert flat == grouped and len(set(flat.values())) > 1
    for label, segs in rep["segments_by_speaker"].items():
        assert all(v["speaker"] == label for v in segs)
    totals = speaker_totals(rep["segments"])
    for sp in rep["speakers"]:
        assert sp["total_speaking_s"] == pytest.approx(totals[sp["label"]]["total_s"])
    assert sum(sp["pct"] for sp in rep["speakers"]) == pytest.approx(100.0)


def test_latency_accounting(conn, demo_session):
    s = db.get_session(conn, demo_session)
    parts = (s["transcription_latency_s"] + s["diarization_latency_s"] + s["speaker_detection_latency_s"]
             + s["laya_speaker_latency_s"] + s["laya_latency_s"] + s["retry_latency_s"])
    assert s["cumulative_latency_s"] == pytest.approx(parts)
    assert s["laya_latency_s"] == pytest.approx(sum(r["decision_latency_s"] for r in db.get_decision_rows(conn, demo_session)))
    assert s["end_to_end_s"] > 0 and s["rtf"] == pytest.approx(s["end_to_end_s"] / 60.0)


def test_transcription_failure_is_recorded(settings, conn):
    class Boom:
        name, demo = "boom", False
        def transcribe(self, *a, **k): raise RuntimeError("API down")
    from backend.demo import DemoDiarizer
    from backend.pipeline import PipelineRun
    db.create_session(conn, "f1", "f.wav", audio_duration_s=30.0)
    PipelineRun(settings, "f1", "x.wav", 30.0, Boom(), DemoDiarizer()).run()
    s = db.get_session(conn, "f1")
    assert s["status"] == "failed" and "API down" in s["error_message"]


def test_no_speakers_detected(settings, conn):
    from backend.demo import DemoTranscriber
    from backend.models import DiarizationResult
    from backend.pipeline import PipelineRun

    class Empty:
        name, demo = "empty", False
        def diarize(self, *a, **k): return DiarizationResult([], "empty", 0.01)
    db.create_session(conn, "f2", "f.wav", audio_duration_s=30.0)
    PipelineRun(settings, "f2", "x.wav", 30.0, DemoTranscriber(), Empty()).run()
    s = db.get_session(conn, "f2")
    assert s["status"] == "failed" and "No speakers detected" in s["error_message"]


def test_failed_retry_is_recorded_and_bounded(settings, conn):
    from backend.demo import DemoDiarizer, DemoTranscriber
    from backend.pipeline import PipelineRun

    class FlakyDiarizer(DemoDiarizer):
        def diarize_window(self, *a, **k): raise RuntimeError("window diarization failed")
    class FlakyTranscriber(DemoTranscriber):
        def transcribe_window(self, *a, **k): raise RuntimeError("window transcription failed")
    db.create_session(conn, "f3", "f.wav", audio_duration_s=60.0)
    PipelineRun(settings, "f3", "x.wav", 60.0, FlakyTranscriber(), FlakyDiarizer()).run()
    assert db.get_session(conn, "f3")["status"] == "completed"
    for v in reports.load_segment_views(conn, "f3"):
        assert len(v["history"]) <= settings.laya.max_retries + 1 and v["current"]["decision"] != "RETRY"
    assert any(v["current"]["decision"] == "UNRESOLVED" and "failed" in json.dumps(v["evidence"]) for v in reports.load_segment_views(conn, "f3"))


# ---- exports use stored data ----
def test_exports(conn, demo_session, tmp_path):
    rep = reports.build_report(conn, demo_session)
    n = rep["session"]["num_segments"]
    p = reports.export(conn, demo_session, "json", tmp_path)
    data = json.loads(p.read_text())
    assert data["session"]["id"] == demo_session and len(data["segments"]) == n and "rtf_explanation" in data
    assert "reviewer" not in p.read_text().lower() and "DER" not in data["session"]

    rows = list(csv.DictReader(open(reports.export(conn, demo_session, "csv", tmp_path), encoding="utf-8")))
    assert len(rows) == n and {"segment_id", "speaker", "confidence", "evidence_score", "decision", "reasoning", "retry_count"} <= set(rows[0])

    from openpyxl import load_workbook
    wb = load_workbook(reports.export(conn, demo_session, "xlsx", tmp_path))
    assert wb.sheetnames == ["Session Summary", "Speaker Statistics", "Segment Details", "LAYA Decision History"]
    assert wb["Segment Details"].max_row == n + 1 and wb["LAYA Decision History"].max_row == len(rep["decision_history"]) + 1

    pdf = reports.export(conn, demo_session, "pdf", tmp_path)
    assert pdf.read_bytes().startswith(b"%PDF") and pdf.stat().st_size > 2000
    with pytest.raises(ValueError):
        reports.export(conn, demo_session, "docx", tmp_path)


# ---- dashboard data: overall decision, per-speaker LAYA stats, speaker-detection latency ----
def test_overall_decision_rule():
    from backend.metrics import overall_decision
    assert overall_decision(["ACCEPT", "ACCEPT", "UNRESOLVED"]) == "ACCEPT"
    assert overall_decision(["ACCEPT", "UNRESOLVED"]) == "UNRESOLVED"      # tie -> more cautious
    assert overall_decision(["ACCEPT", "RETRY"]) == "RETRY"
    assert overall_decision([None, None]) is None and overall_decision([]) is None


def test_report_has_overall_and_per_speaker_laya_values(conn, demo_session):
    rep = reports.build_report(conn, demo_session)
    o = rep["overall"]
    assert o["decision"] in ("ACCEPT", "RETRY", "UNRESOLVED") and o["segments"] == rep["session"]["num_segments"]
    assert 0.0 <= o["mean_confidence"] <= 1.0 and 1.0 <= o["mean_score"] <= 10.0   # different scales, never mixed
    for sp in rep["speakers"]:
        assert sp["laya_decision"] in ("ACCEPT", "RETRY", "UNRESOLVED")
        assert 0.0 <= sp["mean_confidence"] <= 1.0 and 1.0 <= sp["mean_score"] <= 10.0


def test_speaker_detection_latency_recorded_and_in_cumulative(conn, demo_session):
    s = db.get_session(conn, demo_session)
    assert s["speaker_detection_latency_s"] is not None and s["speaker_detection_latency_s"] >= 0


def test_old_database_gets_speaker_detection_column(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, filename TEXT NOT NULL, status TEXT, created_at TEXT NOT NULL)")
    c.commit(); c.close()
    db.init_db(path)
    c = db.connect(path)
    assert "speaker_detection_latency_s" in {r["name"] for r in c.execute("PRAGMA table_info(sessions)")}
    c.close()


def test_laya_speaker_latency_recorded(conn, demo_session):
    s = db.get_session(conn, demo_session)
    assert s["laya_speaker_latency_s"] is not None and s["laya_speaker_latency_s"] >= 0
