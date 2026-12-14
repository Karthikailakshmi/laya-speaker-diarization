"""LAYA decision engine.

Pure Python: no web, database or model-provider imports. It receives the evidence features that the
pipeline derived from transcription + diarization output and returns one explicit decision per segment.

DEFINITIONS (used consistently everywhere)
------------------------------------------
confidence (0.0-1.0)  Reliability index of the segment's *speaker attribution and boundaries*:
    0.50 * (1 - overlap_ratio)     share of the segment not overlapped by another speaker's turn
  + 0.30 * boundary_quality        share of the segment's words lying fully inside its boundaries
  + 0.20 * neighbor_consistency    1.0 normally, lower for short A-B-A speaker flips
  Components that are unavailable are dropped and the remaining weights renormalised. It is a deterministic
  evidence index, NOT a calibrated probability: validate it with metrics.calibration_report on labelled data.
  When a segment cannot be evaluated (invalid timestamps / speaker) confidence is None, never invented.

evidence score (1-10)  Overall quality of the evidence behind the decision (separate from confidence):
  1 + 9 * weighted mean of: attribution 0.30, boundary 0.25, duration adequacy 0.15,
  neighbor consistency 0.15, ASR quality 0.15 (ASR component only when the ASR model supplied it).

decisions
  ACCEPT      confidence and score meet thresholds and no blocking issue exists.
  RETRY       a recoverable issue exists and retries remain; names the stage to re-run
              ("diarization" or "transcription").
  UNRESOLVED  evidence is insufficient and cannot be improved, retries are exhausted, or LAYA failed.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

from .models import LayaConfig, DECISIONS

W_CONF = {"attribution": 0.50, "boundary": 0.30, "neighbor": 0.20}
W_SCORE = {"attribution": 0.30, "boundary": 0.25, "duration": 0.15, "neighbor": 0.15, "asr": 0.15}
DIARIZATION, TRANSCRIPTION = "diarization", "transcription"


@dataclass
class SegmentInput:
    segment_id: str
    speaker_id: Optional[str]
    start: Optional[float]
    end: Optional[float]
    transcript: str
    features: dict
    retry_count: int = 0


@dataclass
class LayaDecision:
    segment_id: str
    speaker_id: Optional[str]
    start: Optional[float]
    end: Optional[float]
    duration: Optional[float]
    transcript: str
    confidence: Optional[float]
    evidence_score: float
    decision: str
    reasoning: str
    latency_s: float = 0.0
    retry_count: int = 0
    attempt: int = 0
    evidence: dict = field(default_factory=dict)
    retry_stage: Optional[str] = None          # stage to run next (only for RETRY)
    retry_stage_applied: Optional[str] = None  # stage that was run before this evaluation
    retry_latency_s: float = 0.0
    error: Optional[str] = None

    def validate(self) -> None:
        if self.decision not in DECISIONS:
            raise ValueError(f"invalid decision {self.decision!r}")
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence out of range")
        if not (1.0 <= self.evidence_score <= 10.0):
            raise ValueError("evidence score out of range")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["evidence_json"] = json.dumps(self.evidence, default=str)
        return d


def _clip(x: float, lo=0.0, hi=1.0) -> float:
    return max(lo, min(hi, x))


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _weighted(parts: dict, weights: dict) -> Optional[float]:
    num = den = 0.0
    for k, w in weights.items():
        v = parts.get(k)
        if v is not None:
            num += w * _clip(float(v))
            den += w
    return None if den == 0 else num / den


def compute_confidence(f: dict) -> Optional[float]:
    parts = {"attribution": 1.0 - f["overlap_ratio"], "boundary": f.get("boundary_quality"),
             "neighbor": f.get("neighbor_consistency")}
    v = _weighted(parts, W_CONF)
    return None if v is None else round(_clip(v), 4)


def compute_score(f: dict, duration: float, cfg: LayaConfig) -> float:
    parts = {"attribution": 1.0 - f["overlap_ratio"], "boundary": f.get("boundary_quality"),
             "duration": min(1.0, duration / cfg.full_duration_s), "neighbor": f.get("neighbor_consistency"),
             "asr": f.get("asr_quality")}
    v = _weighted(parts, W_SCORE)
    return 1.0 if v is None else round(1.0 + 9.0 * _clip(v), 2)


def _input_problems(seg: SegmentInput) -> list:
    p = []
    if not (_finite(seg.start) and _finite(seg.end)):
        p.append("missing or non-finite timestamps")
    elif seg.start < 0 or seg.end <= seg.start:
        p.append(f"invalid timestamps (start={seg.start}, end={seg.end})")
    if not seg.speaker_id or not str(seg.speaker_id).strip() or str(seg.speaker_id).startswith("?"):
        p.append("missing or invalid speaker assignment")
    o = (seg.features or {}).get("overlap_ratio")
    if not _finite(o) or not (0.0 <= o <= 1.0):
        p.append("overlap evidence missing or out of range")
    return p


def _issues(seg: SegmentInput, duration: float, cfg: LayaConfig) -> list:
    f, out = seg.features, []
    if f.get("word_count", 0) == 0:
        out.append(("empty_transcript", TRANSCRIPTION, "no words were transcribed inside this segment"))
    if f["overlap_ratio"] >= cfg.overlap_retry:
        others = ", ".join(f.get("overlapping_speakers", [])) or "another speaker"
        out.append(("overlapping_speech", DIARIZATION,
                    f"{f['overlap_ratio']:.0%} of the segment overlaps {others} (limit {cfg.overlap_retry:.0%})"))
    bq = f.get("boundary_quality")
    if bq is not None and bq < cfg.boundary_min:
        out.append(("poor_boundaries", DIARIZATION,
                    f"only {bq:.0%} of words lie fully inside the segment boundaries "
                    f"({f.get('straddling_words', 0)} straddle them; minimum {cfg.boundary_min:.0%})"))
    nc = f.get("neighbor_consistency")
    if nc is not None and nc < 0.5:
        out.append(("isolated_speaker_flip", DIARIZATION,
                    f"a {duration:.2f} s turn sits between two turns of the same other speaker (possible mislabel)"))
    aq = f.get("asr_quality")
    if aq is not None and aq < cfg.asr_min:
        out.append(("low_asr_quality", TRANSCRIPTION,
                    f"ASR quality {aq:.2f} is below {cfg.asr_min:.2f} (avg log-prob / no-speech probability)"))
    if f.get("retry_error"):
        out.append(("retry_failed", DIARIZATION, f"previous retry failed: {f['retry_error']}"))
    return out


def _evaluate(seg: SegmentInput, attempt: int, cfg: LayaConfig) -> LayaDecision:
    base = dict(segment_id=seg.segment_id, speaker_id=seg.speaker_id, start=seg.start, end=seg.end,
                transcript=seg.transcript or "", retry_count=attempt, attempt=attempt)
    problems = _input_problems(seg)
    if problems:
        return LayaDecision(duration=None, confidence=None, evidence_score=1.0, decision="UNRESOLVED",
                            reasoning="Not evaluable: " + "; ".join(problems) + ". No confidence is assigned.",
                            evidence={**(seg.features or {}), "issues": ["not_evaluable"]}, **base)

    duration = seg.end - seg.start
    f = seg.features
    conf = compute_confidence(f)
    score = compute_score(f, duration, cfg)
    issues = _issues(seg, duration, cfg)
    meets = conf is not None and conf >= cfg.accept_confidence and score >= cfg.accept_score
    summary = (f"confidence {conf:.2f}, evidence score {score:.1f}/10, overlap {f['overlap_ratio']:.0%}, "
               f"boundary quality {'n/a' if f.get('boundary_quality') is None else format(f['boundary_quality'], '.0%')}")
    ev = {**f, "issues": [i[0] for i in issues],
          "thresholds": {"accept_confidence": cfg.accept_confidence, "accept_score": cfg.accept_score}}
    common = dict(duration=duration, confidence=conf, evidence_score=score, evidence=ev, **base)

    if duration < cfg.min_segment_s:
        return LayaDecision(decision="UNRESOLVED", reasoning=(
            f"Segment is {duration:.2f} s, below the {cfg.min_segment_s:.2f} s minimum for a reliable speaker "
            f"attribution; re-running a model cannot add evidence. ({summary})"), **common)

    if not issues and meets:
        return LayaDecision(decision="ACCEPT", reasoning=(
            f"Accepted on attempt {attempt + 1}: confidence {conf:.2f} >= {cfg.accept_confidence:.2f} and evidence "
            f"score {score:.1f} >= {cfg.accept_score:.1f}; no overlap, boundary, flip or ASR issue. ({summary})"),
            **common)

    short = duration < cfg.short_segment_s
    if not issues:
        why = []
        if conf is None or conf < cfg.accept_confidence:
            why.append(f"confidence {conf} < {cfg.accept_confidence:.2f}")
        if score < cfg.accept_score:
            why.append(f"evidence score {score:.1f} < {cfg.accept_score:.1f}")
        if short:
            return LayaDecision(decision="UNRESOLVED", reasoning=(
                f"Short segment ({duration:.2f} s) with weak evidence ({'; '.join(why)}); a retry cannot add "
                f"evidence. ({summary})"), **common)
        issues = [("weak_evidence", DIARIZATION, "; ".join(why))]

    text = "; ".join(i[2] for i in issues)
    if attempt < cfg.max_retries:
        stage = DIARIZATION if any(i[1] == DIARIZATION for i in issues) else TRANSCRIPTION
        return LayaDecision(decision="RETRY", retry_stage=stage, reasoning=(
            f"Retry {attempt + 1}/{cfg.max_retries} by re-running {stage} on this segment's window because: "
            f"{text}. ({summary})"), **common)
    return LayaDecision(decision="UNRESOLVED", reasoning=(
        f"Retries exhausted ({attempt}/{cfg.max_retries}); the issue persists: {text}. ({summary})"), **common)


def evaluate(seg: SegmentInput, attempt: int, cfg: LayaConfig) -> LayaDecision:
    """Evaluate one segment. Latency is measured with a monotonic clock. Failures become an explicit
    UNRESOLVED outcome carrying the error text and no confidence; nothing is fabricated."""
    t0 = time.perf_counter()
    try:
        d = _evaluate(seg, attempt, cfg)
        d.validate()
    except Exception as exc:  # LAYA failure policy: record it, never substitute values
        d = LayaDecision(
            segment_id=getattr(seg, "segment_id", "?"), speaker_id=getattr(seg, "speaker_id", None),
            start=getattr(seg, "start", None), end=getattr(seg, "end", None), duration=None,
            transcript=getattr(seg, "transcript", "") or "", confidence=None, evidence_score=1.0,
            decision="UNRESOLVED", retry_count=attempt, attempt=attempt, error=f"{type(exc).__name__}: {exc}",
            reasoning=f"LAYA processing error ({type(exc).__name__}: {exc}). No decision could be produced.",
            evidence={"issues": ["laya_error"]})
    d.latency_s = time.perf_counter() - t0
    return d
