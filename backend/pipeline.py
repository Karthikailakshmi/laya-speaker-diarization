"""Pipeline orchestration: transcription || diarization -> segments -> LAYA -> targeted retries -> persistence.

Segments are speaker turns from the diarization stage; each segment's words come from the transcription stage
(by word mid-point). LAYA evaluates every segment individually. On RETRY only the named stage is re-run, on
that segment's padded audio window, and only that segment is re-evaluated."""
from __future__ import annotations

import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import database as db
from .laya_engine import SegmentInput, evaluate
from .metrics import compute_rtf
from .models import LAYA_VERSION, Settings, Turn, Word

log = logging.getLogger("laya.pipeline")
TOL = 0.05  # seconds of tolerance when testing whether a word lies inside a segment
SPEAKER_DETECTION_TARGET_S, SPEAKER_DETECTION_LIMIT_S = 1.0, 1.5


@dataclass
class Seg:
    seq: int
    speaker: str
    start: float
    end: float
    words: list = field(default_factory=list)
    local_asr: list | None = None
    features: dict = field(default_factory=dict)
    db_id: int | None = None

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words).strip()


# ---------- pure helpers (unit-testable) ----------
def normalize_turns(turns, merge_gap: float = 0.25):
    valid = []
    for t in turns:
        try:
            s, e = float(t.start), float(t.end)
        except (TypeError, ValueError):
            continue
        if not t.speaker or not math.isfinite(s) or not math.isfinite(e) or e <= s or s < 0:
            continue
        valid.append(Turn(str(t.speaker), s, e))
    valid.sort(key=lambda t: (t.start, t.end))
    merged: list = []
    for t in valid:
        if merged and merged[-1].speaker == t.speaker and t.start - merged[-1].end <= merge_gap:
            merged[-1] = Turn(t.speaker, merged[-1].start, max(merged[-1].end, t.end))
        else:
            merged.append(Turn(t.speaker, t.start, t.end))
    return merged, len(list(turns)) - len(valid)


def label_map(turns) -> dict:
    m: dict = {}
    for t in sorted(turns, key=lambda t: (t.start, t.end)):
        m.setdefault(t.speaker, f"Speaker {len(m) + 1}")
    return m


def _union_len(intervals) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + (cur_e - cur_s if cur_e is not None else 0.0)


def assign_words(words, segs) -> int:
    """Give every word to the shortest segment containing its mid-point; near-misses (<=0.5 s) go to the
    nearest segment. Returns the number of orphan words that could not be placed."""
    for s in segs:
        s.words = []
    orphans = 0
    for w in words:
        mid = (w.start + w.end) / 2
        inside = [s for s in segs if s.start <= mid < s.end]
        if inside:
            min(inside, key=lambda s: s.end - s.start).words.append(w)
            continue
        near = min(segs, key=lambda s: min(abs(mid - s.start), abs(mid - s.end)))
        if min(abs(mid - near.start), abs(mid - near.end)) <= 0.5:
            near.words.append(w)
        else:
            orphans += 1
    return orphans


def asr_quality(asr_segments, start, end):
    """mean over overlapping ASR segments of clip(1 + avg_logprob) * (1 - no_speech_prob); None if not supplied."""
    vals = []
    for a in asr_segments or []:
        if a.get("avg_logprob") is None or not (a["end"] > start and a["start"] < end):
            continue
        q = max(0.0, min(1.0, 1.0 + float(a["avg_logprob"]))) * (1.0 - float(a.get("no_speech_prob") or 0.0))
        vals.append(q)
    return sum(vals) / len(vals) if vals else None


def compute_features(seg: Seg, ordered: list, turns: list, asr_segments) -> dict:
    dur = seg.end - seg.start
    others = [(max(t.start, seg.start), min(t.end, seg.end)) for t in turns
              if t.speaker != seg.speaker and t.end > seg.start and t.start < seg.end]
    overlap = _union_len(others) / dur if dur > 0 else 0.0
    overl_spk = sorted({t.speaker for t in turns if t.speaker != seg.speaker and t.end > seg.start and t.start < seg.end})
    straddle = [w for w in seg.words if w.start < seg.start - TOL or w.end > seg.end + TOL]
    bq = None if not seg.words else (len(seg.words) - len(straddle)) / len(seg.words)
    nc, i = 1.0, next((k for k, s in enumerate(ordered) if s is seg), None)
    if i is not None and 0 < i < len(ordered) - 1:
        p, n = ordered[i - 1], ordered[i + 1]
        if p.speaker == n.speaker != seg.speaker:
            nc = 0.0 if dur < 1.0 else 0.5 if dur < 2.0 else 1.0
    return {"duration_s": dur, "word_count": len(seg.words), "overlap_ratio": min(1.0, overlap),
            "overlapping_speakers": overl_spk, "boundary_quality": bq, "straddling_words": len(straddle),
            "neighbor_consistency": nc,
            "asr_quality": asr_quality(seg.local_asr if seg.local_asr is not None else asr_segments, seg.start, seg.end)}


def build_segments(turns, words, asr_segments):
    segs = [Seg(i + 1, t.speaker, t.start, t.end) for i, t in enumerate(sorted(turns, key=lambda t: (t.start, t.end)))]
    orphans = assign_words(words, segs)
    for s in segs:
        s.features = compute_features(s, segs, turns, asr_segments)
    return segs, orphans


def _ov(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


# ---------- orchestration ----------
class PipelineRun:
    def __init__(self, settings: Settings, session_id: str, audio_path, duration_s: float, transcriber, diarizer):
        self.settings, self.cfg = settings, settings.laya
        self.sid, self.audio_path, self.duration = session_id, str(audio_path), float(duration_s)
        self.transcriber, self.diarizer = transcriber, diarizer
        self.words, self.asr, self.turns, self.segs = [], [], [], []

    # --- retry stages ---
    def _map_labels(self, local, excl) -> dict:
        def matrix(exclude):
            m: dict = {}
            for lt in local:
                for gt in self.turns:
                    i0, i1 = max(lt.start, gt.start), min(lt.end, gt.end)
                    if i1 <= i0:
                        continue
                    o = (i1 - i0) - (_ov(i0, i1, *excl) if exclude else 0.0)
                    if o > 1e-6:
                        m[(lt.speaker, gt.speaker)] = m.get((lt.speaker, gt.speaker), 0.0) + o
            return m
        m1, m2 = matrix(True), matrix(False)
        have = {k[0] for k in m1}
        m = dict(m1)
        m.update({k: v for k, v in m2.items() if k[0] not in have})
        mapping, used = {}, set()
        for (l, g), _ in sorted(m.items(), key=lambda kv: -kv[1]):
            if l not in mapping and g not in used:
                mapping[l] = g
                used.add(g)
        return mapping

    def _retry_diarization(self, seg: Seg, attempt: int) -> None:
        w0 = max(0.0, seg.start - self.cfg.retry_pad_s)
        w1 = min(self.duration, seg.end + self.cfg.retry_pad_s)
        res = self.diarizer.diarize_window(self.audio_path, w0, w1, attempt, self.duration)
        local, _ = normalize_turns(res.turns)
        if not local:
            raise RuntimeError("re-diarization returned no valid turns")
        mapping = self._map_labels(local, (seg.start, seg.end))
        mapped = [Turn(mapping.get(t.speaker, "?" + t.speaker), t.start, t.end) for t in local]
        kept = []
        for t in self.turns:
            if t.end <= w0 or t.start >= w1:
                kept.append(t)
                continue
            if t.start < w0:
                kept.append(Turn(t.speaker, t.start, w0))
            if t.end > w1:
                kept.append(Turn(t.speaker, w1, t.end))
        self.turns = sorted(kept + mapped, key=lambda t: (t.start, t.end))
        cands = [(_ov(t.start, t.end, seg.start, seg.end), t) for t in mapped if t.speaker == seg.speaker]
        cands = [c for c in cands if c[0] > 0]
        note = None
        if cands:
            best = max(cands, key=lambda c: c[0])[1]
            seg.start, seg.end = max(w0, best.start), min(w1, best.end)
            seg.words = [w for w in self.words if seg.start <= (w.start + w.end) / 2 < seg.end]
        else:
            note = f"re-diarization found no turn for {seg.speaker} in the retry window"
        seg.features = compute_features(seg, self.segs, self.turns, self.asr)
        if note:
            seg.features["retry_note"] = note

    def _retry_transcription(self, seg: Seg, attempt: int) -> None:
        w0, w1 = max(0.0, seg.start - 0.3), min(self.duration, seg.end + 0.3)
        res = self.transcriber.transcribe_window(self.audio_path, w0, w1, attempt, self.duration)
        inside = lambda w: seg.start <= (w.start + w.end) / 2 < seg.end  # noqa: E731
        new = [w for w in res.words if inside(w)]
        self.words = sorted([w for w in self.words if not inside(w)] + new, key=lambda w: w.start)
        seg.words, seg.local_asr = new, res.asr_segments
        seg.features = compute_features(seg, self.segs, self.turns, self.asr)
        if not new:
            seg.features["retry_note"] = "re-transcription still returned no words for this segment"

    # --- persistence ---
    def _save_segment(self, conn, seg: Seg) -> None:
        db.update_segment(conn, seg.db_id, seg.text, seg.start, seg.end, seg.end - seg.start,
                          json.dumps(seg.features, default=str))

    def _evaluate_and_store(self, conn, seg, attempt, retry_latency, applied):
        d = evaluate(SegmentInput(f"{seg.seq:03d}", seg.speaker, seg.start, seg.end, seg.text, dict(seg.features),
                                  attempt), attempt, self.cfg)
        d.retry_latency_s, d.retry_stage_applied = retry_latency, applied
        with db.transaction(conn):
            self._save_segment(conn, seg)
            db.insert_decision(conn, seg.db_id, d.to_dict())
        return d

    def _fail(self, conn, message, tr=None, dr=None, wall0=None):
        log.error("Session %s failed: %s", self.sid, message)
        db.update_session(
            conn, self.sid, status="failed", stage="Failed", error_message=message,
            transcription_latency_s=getattr(tr, "latency_s", None), diarization_latency_s=getattr(dr, "latency_s", None),
            end_to_end_s=(time.perf_counter() - wall0) if wall0 else None, completed_at=db.now_iso())

    def run(self) -> None:
        conn = db.connect(self.settings.db_path)
        wall0 = time.perf_counter()
        tr = dr = None
        try:
            sid, cfg = self.sid, self.cfg
            db.update_session(conn, sid, status="processing", stage="Transcription and diarization (concurrent)",
                              transcription_model=self.transcriber.name, transcription_demo=int(self.transcriber.demo),
                              diarization_model=self.diarizer.name, diarization_demo=int(self.diarizer.demo),
                              demo_mode=int(self.transcriber.demo or self.diarizer.demo),
                              laya_version=LAYA_VERSION, config_json=json.dumps(cfg.to_dict()))

            def job(fn):
                try:
                    return fn(self.audio_path, self.duration), None
                except Exception as exc:  # model/API errors are reported, not hidden
                    return None, exc
            with ThreadPoolExecutor(max_workers=2) as ex:
                ft, fd = ex.submit(job, self.transcriber.transcribe), ex.submit(job, self.diarizer.diarize)
                (tr, terr), (dr, derr) = ft.result(), fd.result()
            if terr or derr:
                msgs = ([f"Transcription failed: {terr}"] if terr else []) + ([f"Diarization failed: {derr}"] if derr else [])
                return self._fail(conn, " | ".join(msgs), tr, dr, wall0)
            if not tr.words:
                return self._fail(conn, "Empty transcription result (no words with timestamps were returned).", tr, dr, wall0)
            sd0 = time.perf_counter()  # "speaker detection" = turning diarization output into speaker segments
            turns, dropped = normalize_turns(dr.turns)
            if not turns:
                return self._fail(conn, "No speakers detected (diarization returned no valid turns).", tr, dr, wall0)

            db.update_session(conn, sid, stage="Building segments")
            lm = label_map(turns)
            self.turns = [Turn(lm[t.speaker], t.start, t.end) for t in turns]
            self.words, self.asr = sorted(tr.words, key=lambda w: w.start), tr.asr_segments
            self.segs, orphans = build_segments(self.turns, self.words, self.asr)
            speaker_detection_s = time.perf_counter() - sd0
            warnings = []
            if speaker_detection_s > SPEAKER_DETECTION_LIMIT_S:
                warnings.append(f"Speaker detection took {speaker_detection_s:.2f} s, over the "
                                f"{SPEAKER_DETECTION_LIMIT_S:.1f} s limit.")
            if dropped:
                warnings.append(f"{dropped} diarization turn(s) with invalid timestamps/speakers were dropped.")
            if orphans:
                warnings.append(f"{orphans} word(s) fell outside every speaker turn and were not assigned.")
            with db.transaction(conn):
                spk_ids = {lab: db.insert_speaker(conn, sid, lab, raw) for raw, lab in lm.items()}
                for s in self.segs:
                    s.db_id = db.insert_segment(conn, sid, s.seq, spk_ids[s.speaker], s.text, s.start, s.end,
                                                s.end - s.start, json.dumps(s.features, default=str))

            db.update_session(conn, sid, stage="LAYA evaluation")
            laya_total = retry_total = 0.0
            last: dict = {}
            for s in self.segs:
                d = self._evaluate_and_store(conn, s, 0, 0.0, None)
                last[s.seq] = d
                laya_total += d.latency_s
            for rnd in range(1, cfg.max_retries + 1):
                pending = [s for s in self.segs if last[s.seq].decision == "RETRY"]
                if not pending:
                    break
                db.update_session(conn, sid, stage=f"LAYA retry round {rnd}/{cfg.max_retries} ({len(pending)} segments)")
                for s in pending:
                    stage = last[s.seq].retry_stage
                    t0 = time.perf_counter()
                    try:
                        (self._retry_diarization if stage == "diarization" else self._retry_transcription)(s, rnd)
                        s.features.pop("retry_error", None)
                    except Exception as exc:  # failed retry: recorded as evidence, LAYA decides again
                        log.warning("Retry failed for segment %s: %s", s.seq, exc)
                        s.features["retry_error"] = f"{stage}: {exc}"
                    lat = time.perf_counter() - t0
                    retry_total += lat
                    d = self._evaluate_and_store(conn, s, rnd, lat, stage)
                    last[s.seq] = d
                    laya_total += d.latency_s

            ls0 = time.perf_counter()  # LAYA speaker detection = deriving the confirmed-speaker count from final decisions
            laya_speakers = len({s.speaker for s in self.segs if last[s.seq].decision == "ACCEPT"})
            laya_speaker_s = time.perf_counter() - ls0
            log.info("Session %s: LAYA confirmed %d of %d speakers in %.6f s", sid, laya_speakers, len(lm), laya_speaker_s)

            totals: dict = {}
            for s in self.segs:
                t = totals.setdefault(s.speaker, [0.0, 0])
                t[0] += s.end - s.start
                t[1] += 1
            with db.transaction(conn):
                for sp in db.get_speakers(conn, sid):
                    t = totals.get(sp["label"], [0.0, 0])
                    db.update_speaker_totals(conn, sp["id"], t[0], t[1])
            unresolved_err = sum(1 for d in last.values() if d.error)
            if unresolved_err:
                warnings.append(f"LAYA failed on {unresolved_err} segment(s); recorded as UNRESOLVED with an error.")
            cumulative = tr.latency_s + dr.latency_s + speaker_detection_s + laya_speaker_s + laya_total + retry_total
            e2e = time.perf_counter() - wall0
            db.update_session(
                conn, sid, status="completed", stage="Done", num_speakers=len(lm), num_segments=len(self.segs),
                transcription_latency_s=tr.latency_s, diarization_latency_s=dr.latency_s, speaker_detection_latency_s=speaker_detection_s, laya_speaker_latency_s=laya_speaker_s,
                laya_latency_s=laya_total, retry_latency_s=retry_total, cumulative_latency_s=cumulative, end_to_end_s=e2e,
                rtf=compute_rtf(e2e, self.duration), warnings_json=json.dumps(warnings), completed_at=db.now_iso())
        except Exception as exc:  # SQLite failures and anything unexpected
            log.exception("Pipeline crashed for session %s", self.sid)
            try:
                self._fail(conn, f"Processing error: {type(exc).__name__}: {exc}", tr, dr, wall0)
            except Exception:  # pragma: no cover
                log.exception("Could not record failure")
        finally:
            conn.close()
