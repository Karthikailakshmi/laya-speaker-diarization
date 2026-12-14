"""Report assembly from STORED session data and exports (JSON, CSV, Excel, PDF)."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from . import database as db
from .metrics import RTF_EXPLANATION, fmt_duration, fmt_timestamp, overall_decision

DECISION_ORDER = ("ACCEPT", "RETRY", "UNRESOLVED")
EXPORTS = {"pdf": "application/pdf", "csv": "text/csv", "json": "application/json",
           "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}


def _decision_dict(row) -> dict:
    d = dict(row)
    d["evidence"] = json.loads(d.pop("evidence_json") or "{}")
    return d


def load_segment_views(conn, session_id: str) -> list:
    hist: dict = {}
    for r in db.get_decision_rows(conn, session_id):
        hist.setdefault(r["segment_id"], []).append(_decision_dict(r))
    views = []
    for s in db.get_segment_rows(conn, session_id):
        h = hist.get(s["id"], [])
        views.append({"db_id": s["id"], "seq": s["seq"], "segment_id": f"{s['seq']:03d}", "speaker": s["speaker"],
                      "transcript": s["transcript"], "start_s": s["start_s"], "end_s": s["end_s"],
                      "duration_s": s["duration_s"], "evidence": json.loads(s["evidence_json"] or "{}"),
                      "current": h[-1] if h else None, "history": h})
    return views


def _counts(items) -> dict:
    c = {k: 0 for k in DECISION_ORDER}
    for i in items:
        c[i] += 1
    return c


def build_report(conn, session_id: str) -> dict:
    row = db.get_session(conn, session_id)
    if row is None:
        raise KeyError(session_id)
    ses = dict(row)
    ses["warnings"] = json.loads(ses.pop("warnings_json") or "[]")
    ses["config"] = json.loads(ses.pop("config_json") or "{}")
    views = load_segment_views(conn, session_id)
    speakers = []
    grand = sum(s["total_speaking_s"] for s in db.get_speakers(conn, session_id)) or 0.0
    for sp in db.get_speakers(conn, session_id):
        mine = [v for v in views if v["speaker"] == sp["label"]]
        confs = [v["current"]["confidence"] for v in mine if v["current"] and v["current"]["confidence"] is not None]
        scores = [v["current"]["evidence_score"] for v in mine if v["current"]]
        speakers.append({
            "label": sp["label"], "raw_label": sp["raw_label"], "total_speaking_s": sp["total_speaking_s"],
            "pct": (sp["total_speaking_s"] / grand * 100) if grand else 0.0, "segment_count": sp["segment_count"],
            "decisions": _counts(v["current"]["decision"] for v in mine if v["current"]),
            "mean_confidence": sum(confs) / len(confs) if confs else None,        # LAYA confidence, 0.0-1.0
            "mean_score": sum(scores) / len(scores) if scores else None,          # LAYA evidence score, 1-10
            "laya_decision": overall_decision(v["current"]["decision"] for v in mine if v["current"])})
    by_speaker = {sp["label"]: [v for v in views if v["speaker"] == sp["label"]] for sp in speakers}
    history = [{"segment_id": v["segment_id"], "speaker": v["speaker"], **h} for v in views for h in v["history"]]
    cur = [v["current"] for v in views if v["current"]]
    all_conf = [c["confidence"] for c in cur if c["confidence"] is not None]
    overall = {"decision": overall_decision(c["decision"] for c in cur),
               "mean_confidence": sum(all_conf) / len(all_conf) if all_conf else None,   # 0.0-1.0
               "mean_score": sum(c["evidence_score"] for c in cur) / len(cur) if cur else None,  # 1-10
               "segments": len(cur),
               # speakers LAYA confirmed: at least one segment with a final ACCEPT decision
               "laya_speakers": sum(1 for sp in speakers if sp["decisions"].get("ACCEPT", 0) > 0),
               "rule": "most common final segment decision; ties go to the more cautious one"}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session": ses, "overall": overall, "speakers": speakers, "segments_by_speaker": by_speaker, "segments": views,
        "decision_history": history,
        "distribution": {"final": _counts(c["decision"] for c in cur), "all_attempts": _counts(h["decision"] for h in history)},
        "rtf_explanation": RTF_EXPLANATION,
    }


def _flat_rows(rep: dict) -> list:
    rows = []
    for v in rep["segments"]:
        c = v["current"] or {}
        rows.append({
            "segment_id": v["segment_id"], "speaker": v["speaker"], "start_s": v["start_s"], "end_s": v["end_s"],
            "start": fmt_timestamp(v["start_s"]), "end": fmt_timestamp(v["end_s"]), "duration_s": v["duration_s"],
            "duration": fmt_duration(v["duration_s"]), "transcript": v["transcript"],
            "confidence": c.get("confidence"), "evidence_score": c.get("evidence_score"), "decision": c.get("decision"),
            "reasoning": c.get("reasoning"), "decision_latency_s": c.get("decision_latency_s"),
            "decision_latency": fmt_duration(c.get("decision_latency_s")), "retry_count": c.get("retry_count"),
            "attempts": len(v["history"])})
    return rows


def _summary_pairs(rep: dict) -> list:
    s = rep["session"]
    return [
        ("Session ID", s["id"]), ("Original filename", s["filename"]), ("Audio format", s["audio_format"]),
        ("Audio duration", fmt_duration(s["audio_duration_s"])), ("Audio duration (s)", s["audio_duration_s"]),
        ("Status", s["status"]), ("Speakers detected", s["num_speakers"]),
        ("LAYA speakers (confirmed by LAYA)", rep["overall"]["laya_speakers"]), ("Segments", s["num_segments"]),
        ("Mode", "DEMO (synthetic output)" if s["demo_mode"] else "Live models"),
        ("Transcription model", s["transcription_model"]), ("Diarization model", s["diarization_model"]),
        ("Transcription latency", fmt_duration(s["transcription_latency_s"])),
        ("Diarization latency", fmt_duration(s["diarization_latency_s"])),
        ("Speaker detection latency", fmt_duration(s.get("speaker_detection_latency_s"))),
        ("LAYA speaker detection latency", fmt_duration(s.get("laya_speaker_latency_s"))),
        ("LAYA evaluation latency (all attempts)", fmt_duration(s["laya_latency_s"])),
        ("Retry processing latency", fmt_duration(s["retry_latency_s"])),
        ("Cumulative processing latency (sum of stages)", fmt_duration(s["cumulative_latency_s"])),
        ("End-to-end elapsed (wall clock)", fmt_duration(s["end_to_end_s"])),
        ("Real-time factor (RTF)", None if s["rtf"] is None else round(s["rtf"], 4)),
        ("LAYA decision (overall)", rep["overall"]["decision"]),
        ("LAYA mean confidence (0.0-1.0)", None if rep["overall"]["mean_confidence"] is None else round(rep["overall"]["mean_confidence"], 3)),
        ("LAYA mean evidence score (1-10)", None if rep["overall"]["mean_score"] is None else round(rep["overall"]["mean_score"], 2)),
        ("Final ACCEPT", rep["distribution"]["final"]["ACCEPT"]),
        ("Final UNRESOLVED", rep["distribution"]["final"]["UNRESOLVED"]),
        ("RETRY decisions issued (all attempts)", rep["distribution"]["all_attempts"]["RETRY"]),
        ("Created", s["created_at"]), ("LAYA version", s["laya_version"]),
    ]


# ---------- exporters ----------
def to_json(rep, path: Path):
    path.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")


def to_csv(rep, path: Path):
    rows = _flat_rows(rep)
    cols = list(rows[0]) if rows else ["segment_id"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def to_xlsx(rep, path: Path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()

    def sheet(title, header, rows, widths, first=False):
        ws = wb.active if first else wb.create_sheet()
        ws.title = title
        ws.append(header)
        for r in rows:
            ws.append(r)
        for c in ws[1]:
            c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F2A44")
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"
        return ws

    sheet("Session Summary", ["Field", "Value"], [list(p) for p in _summary_pairs(rep)] +
          [["RTF interpretation", rep["rtf_explanation"]]], [48, 80], first=True)
    sheet("Speaker Statistics",
          ["Speaker", "Total speaking (s)", "Total speaking", "Share %", "Segments", "ACCEPT", "RETRY (final)",
           "UNRESOLVED", "Mean confidence (0-1)", "Mean evidence score (1-10)", "LAYA decision"],
          [[s["label"], s["total_speaking_s"], fmt_duration(s["total_speaking_s"]), round(s["pct"], 2),
            s["segment_count"], s["decisions"]["ACCEPT"], s["decisions"]["RETRY"], s["decisions"]["UNRESOLVED"],
            s["mean_confidence"], s["mean_score"], s["laya_decision"]] for s in rep["speakers"]],
          [14, 18, 16, 10, 10, 10, 14, 12, 18, 22, 16])
    cols = ["segment_id", "speaker", "start_s", "end_s", "duration_s", "duration", "transcript", "confidence",
            "evidence_score", "decision", "reasoning", "decision_latency_s", "decision_latency", "retry_count", "attempts"]
    sheet("Segment Details", cols, [[r[c] for c in cols] for r in _flat_rows(rep)],
          [10, 12, 10, 10, 12, 12, 50, 11, 13, 13, 70, 16, 16, 11, 9])
    sheet("LAYA Decision History",
          ["Segment", "Speaker", "Attempt", "Retry count", "Decision", "Confidence", "Evidence score", "Latency (s)",
           "Latency", "Retry stage run before", "Retry stage requested", "Retry latency (s)", "Start (s)", "End (s)",
           "Error", "Reasoning", "Created"],
          [[h["segment_id"], h["speaker"], h["attempt"], h["retry_count"], h["decision"], h["confidence"],
            h["evidence_score"], h["decision_latency_s"], fmt_duration(h["decision_latency_s"]),
            h["retry_stage_applied"], h["retry_stage"], h["retry_latency_s"], h["start_s"], h["end_s"], h["error"],
            h["reasoning"], h["created_at"]] for h in rep["decision_history"]],
          [9, 11, 8, 11, 13, 11, 13, 12, 12, 18, 18, 14, 10, 10, 20, 80, 26])
    wb.save(path)


def to_pdf(rep, path: Path):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=8.5, leading=11)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=9.5, textColor=colors.HexColor("#334155"))
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=20, textColor=colors.HexColor("#0f172a"), alignment=0)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, textColor=colors.HexColor("#0f766e"), spaceBefore=10)
    P = lambda t, st=body: Paragraph(escape(str(t)), st)  # noqa: E731
    dec_col = {"ACCEPT": "#0f766e", "RETRY": "#b45309", "UNRESOLVED": "#9f3a4a"}
    s = rep["session"]
    story = [Paragraph("LAYA Speaker Diarization Report", h1),
             P(f"Generated {rep['generated_at']} | LAYA v{s['laya_version']}", small), Spacer(1, 6)]
    if s["demo_mode"]:
        story += [Paragraph("<b>DEMO MODE:</b> transcription/diarization output and latencies in this report are "
                            "synthetic and do not represent a real model.", body), Spacer(1, 4)]
    story.append(Paragraph("Session summary", h2))
    t = Table([[P(k), P("n/a" if v is None else v)] for k, v in _summary_pairs(rep) if k != "Audio duration (s)"],
              colWidths=[75 * mm, 100 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
                           ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [t, Spacer(1, 6), Paragraph("Interpreting RTF and latency", h2), P(rep["rtf_explanation"]),
              Paragraph("Decision distribution", h2),
              P("Final decisions: " + ", ".join(f"{k} {v}" for k, v in rep["distribution"]["final"].items()) +
                " | All attempts: " + ", ".join(f"{k} {v}" for k, v in rep["distribution"]["all_attempts"].items())),
              P("Confidence (0-1) is a reliability index for the segment's speaker attribution; the evidence score "
                "(1-10) summarises evidence quality. They are computed separately; see README for formulas.", small),
              Paragraph("Speaker statistics", h2)]
    rows = [["Speaker", "Speaking", "Share", "Segments", "ACCEPT", "UNRESOLVED", "Mean conf."]]
    for sp in rep["speakers"]:
        rows.append([sp["label"], fmt_duration(sp["total_speaking_s"]), f"{sp['pct']:.1f}%", sp["segment_count"],
                     sp["decisions"]["ACCEPT"], sp["decisions"]["UNRESOLVED"],
                     "n/a" if sp["mean_confidence"] is None else f"{sp['mean_confidence']:.2f}"])
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2a44")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1"))]))
    story += [t, PageBreak(), Paragraph("Segments grouped by speaker", h1)]
    for label, segs in rep["segments_by_speaker"].items():
        story.append(Paragraph(f"{escape(label)} ({len(segs)} segments)", h2))
        data, style = [["ID", "Start - End", "Dur.", "Conf.", "Score", "Decision", "Retries", "Latency"]], [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2a44")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5), ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#94a3b8"))]
        for v in segs:
            c = v["current"] or {}
            r = len(data)
            data.append([v["segment_id"], f"{fmt_timestamp(v['start_s'])} - {fmt_timestamp(v['end_s'])}",
                         fmt_duration(v["duration_s"]), "n/a" if c.get("confidence") is None else f"{c['confidence']:.2f}",
                         f"{c.get('evidence_score', 0):.1f}", c.get("decision", "n/a"), c.get("retry_count", 0),
                         fmt_duration(c.get("decision_latency_s"))])
            data.append([Paragraph(f"<b>Transcript:</b> {escape(v['transcript'] or '(empty)')}<br/>"
                                   f"<b>Reasoning:</b> {escape(c.get('reasoning') or '')}", small)] + [""] * 7)
            style += [("SPAN", (0, r + 1), (-1, r + 1)), ("TEXTCOLOR", (5, r), (5, r), colors.HexColor(dec_col.get(c.get("decision"), "#000000"))),
                      ("FONTNAME", (5, r), (5, r), "Helvetica-Bold"), ("LINEBELOW", (0, r + 1), (-1, r + 1), 0.25, colors.HexColor("#cbd5e1"))]
        t = Table(data, repeatRows=1, colWidths=[12 * mm, 40 * mm, 18 * mm, 14 * mm, 14 * mm, 28 * mm, 14 * mm, 22 * mm])
        t.setStyle(TableStyle(style))
        story.append(t)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(15 * mm, 8 * mm, f"LAYA report - session {s['id']}")
        canvas.drawRightString(195 * mm, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()

    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm,
                      bottomMargin=16 * mm, title=f"LAYA report {s['id']}").build(story, onFirstPage=footer, onLaterPages=footer)


def export(conn, session_id: str, fmt: str, out_dir: Path) -> Path:
    if fmt not in EXPORTS:
        raise ValueError(f"Unsupported export format {fmt!r}")
    rep = build_report(conn, session_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"laya_{session_id}.{fmt}"
    {"json": to_json, "csv": to_csv, "xlsx": to_xlsx, "pdf": to_pdf}[fmt](rep, path)
    return path
