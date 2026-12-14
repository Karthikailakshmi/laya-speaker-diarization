"""Timing, duration formatting and statistics helpers (shared rules for UI, DB views and reports)."""
from __future__ import annotations

import math
import time

RTF_EXPLANATION = (
    "Real-time factor (RTF) = end-to-end wall-clock time / audio duration. "
    "RTF < 1.0 means the audio was processed faster than real time; RTF = 1.0 means exactly real time; "
    "RTF > 1.0 means slower than real time. Cumulative latency is the SUM of stage latencies, while "
    "end-to-end time is wall-clock time: transcription and diarization run concurrently, so the sum can "
    "exceed the wall-clock time, and end-to-end also includes audio preparation and database writes."
)


def fmt_duration(seconds) -> str:
    """Single duration formatter. <1 s -> ms, <60 s -> s, otherwise minutes. Raw values stay in seconds."""
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return "n/a"
    s = float(seconds)
    if s < 1:
        ms = s * 1000
        return f"{ms:.1f} ms" if ms < 100 else f"{ms:.0f} ms"
    if s < 60:
        return f"{s:.2f} s"
    return f"{s / 60:.2f} min"


def fmt_timestamp(seconds) -> str:
    """Segment boundary timestamp mm:ss.mmm (keeps millisecond precision)."""
    if seconds is None:
        return "n/a"
    s = max(0.0, float(seconds))
    m, rem = divmod(s, 60)
    return f"{int(m):02d}:{rem:06.3f}"


class Stopwatch:
    """Monotonic stopwatch (time.perf_counter is never affected by system clock changes)."""

    def __init__(self):
        self._t0 = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self._t0


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0


def segment_duration(start, end):
    if start is None or end is None or end <= start:
        return None
    return float(end) - float(start)


def compute_rtf(end_to_end_s, audio_duration_s):
    if not end_to_end_s or not audio_duration_s or audio_duration_s <= 0:
        return None
    return end_to_end_s / audio_duration_s


def speaker_totals(segments) -> dict:
    """segments: iterable of dicts with 'speaker' and 'duration_s' -> {speaker: {total_s, pct, count}}"""
    totals: dict = {}
    for s in segments:
        d = totals.setdefault(s["speaker"], {"total_s": 0.0, "count": 0})
        d["total_s"] += s.get("duration_s") or 0.0
        d["count"] += 1
    grand = sum(v["total_s"] for v in totals.values())
    for v in totals.values():
        v["pct"] = (v["total_s"] / grand * 100) if grand > 0 else 0.0
    return totals


DECISION_CAUTION = ("UNRESOLVED", "RETRY", "ACCEPT")  # most cautious first: breaks ties in overall_decision


def overall_decision(decisions):
    """One LAYA decision for a group of segments: the most common FINAL decision; a tie goes to the more cautious one
    (UNRESOLVED > RETRY > ACCEPT). None if there are no decisions."""
    ds = [d for d in decisions if d]
    if not ds:
        return None
    counts = {d: ds.count(d) for d in set(ds)}
    return max(counts, key=lambda d: (counts[d], -DECISION_CAUTION.index(d)))


def latency_summary(transcription, diarization, laya, retry, end_to_end, speaker_detection=0.0, laya_speaker=0.0) -> dict:
    cumulative = sum(x or 0.0 for x in (transcription, diarization, speaker_detection, laya_speaker, laya, retry))
    return {
        "transcription_s": transcription, "diarization_s": diarization, "speaker_detection_s": speaker_detection, "laya_speaker_s": laya_speaker, "laya_s": laya,
        "retry_s": retry, "cumulative_s": cumulative, "end_to_end_s": end_to_end,
        "overlap_saved_s": cumulative - end_to_end if end_to_end is not None else None,
    }


def calibration_report(pairs, bins: int = 5) -> dict:
    """Validate LAYA confidence against labelled examples.
    pairs: [(confidence 0..1, correct: bool)]. Returns reliability bins, ECE and Brier score."""
    pairs = [(float(c), bool(y)) for c, y in pairs if c is not None]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "bins": [], "ece": None, "brier": None}
    out, ece = [], 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        items = [(c, y) for c, y in pairs if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
        if not items:
            continue
        acc = sum(y for _, y in items) / len(items)
        conf = sum(c for c, _ in items) / len(items)
        ece += len(items) / n * abs(acc - conf)
        out.append({"range": [lo, hi], "n": len(items), "mean_confidence": conf, "accuracy": acc})
    brier = sum((c - (1.0 if y else 0.0)) ** 2 for c, y in pairs) / n
    return {"n": n, "bins": out, "ece": ece, "brier": brier}
