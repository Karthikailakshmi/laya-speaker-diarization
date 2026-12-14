"""Diarization stage adapters (separate from transcription).
 - gemini:   `gemini-3.5-transcribe` word-level speaker labels (diarization_mode="speaker"), grouped into turns.
             When transcription also uses Gemini with the same model, the single API response is reused.
 - pyannote: local model (requirements-local.txt, Hugging Face authentication, accepted model terms).
 - demo:     synthetic output, clearly labelled."""
from __future__ import annotations

import time
from pathlib import Path

from . import local_models
from .demo import DemoDiarizer
from .models import DiarizationResult, Settings, Turn
from .gemini_client import GeminiError, GeminiService, get_service, group_runs

TURN_GAP_S = 1.5  # same-speaker words separated by more than this start a new turn


class GeminiDiarizer:
    """Speaker turns derived from Gemini's per-word speaker labels (Gemini has no separate diarization endpoint).
    A turn = consecutive words by the same speaker; it also ends after a silence longer than `turn_gap_s`.
    Turn start/end are the first word's start and last word's end, so boundaries are word-derived (not acoustic VAD)
    and Gemini never reports overlapping speech. Speaker ids are Gemini's own (e.g. 'spk_1'); none are invented."""
    demo = False

    def __init__(self, service: GeminiService, share_call: bool = False, turn_gap_s: float = TURN_GAP_S):
        self.service, self.share_call, self.turn_gap_s = service, share_call, turn_gap_s
        self.model = self.name = service.model

    def _result(self, g, latency: float, extra: dict) -> DiarizationResult:
        turns = [Turn(spk, ws[0].start, ws[-1].end) for spk, ws in group_runs(g.words, g.speakers, self.turn_gap_s)]
        meta = dict(g.meta, **extra)
        meta["turn_gap_s"] = self.turn_gap_s
        meta["derived_from"] = "word-level speaker labels"
        return DiarizationResult(turns, self.model, latency, False, meta)

    def diarize(self, path, duration, attempt: int = 0, window=None) -> DiarizationResult:
        if window is not None:
            return self.diarize_window(path, window[0], window[1], attempt, duration)
        if self.share_call:  # reuse the transcription request: same API call, so no latency is counted twice
            g, owns = self.service.shared_full_file(Path(path), duration, "diarization")
            return self._result(g, g.latency_s if owns else 0.0,
                                {"shared_call": True, "shared_call_latency_s": g.latency_s})
        g = self.service.call(Path(path), duration=duration)
        return self._result(g, g.latency_s, {})

    def diarize_window(self, path, w0, w1, attempt, duration) -> DiarizationResult:
        # Speaker ids are local to this window; the pipeline maps them back to global labels by overlap.
        g = self.service.call(Path(path), w0, w1, duration)
        return self._result(g, g.latency_s, {})


class PyannoteDiarizer:
    """Local pyannote.audio pipeline. Loaded once per process (see local_models) and fed audio from memory.
    Uses the regular (not 'exclusive') diarization so overlapping speech stays visible to LAYA."""
    demo = False

    def __init__(self, model: str, hf_token: str = "", device: str = "auto"):
        self.pipe, self.lock, self.device = local_models.get_pyannote(model, hf_token, device)
        self.model = self.name = model

    def _run(self, src: Path, start=None, end=None) -> DiarizationResult:
        import torch
        t_prep = time.perf_counter()
        audio = local_models.load_audio(src, start, end)
        waveform = torch.from_numpy(audio).unsqueeze(0)
        prep_s = time.perf_counter() - t_prep
        with self.lock:
            t0 = time.perf_counter()
            out = self.pipe({"waveform": waveform, "sample_rate": local_models.SAMPLE_RATE})
            latency = time.perf_counter() - t0
        ann = getattr(out, "speaker_diarization", out)
        off = start or 0.0
        turns = [Turn(str(spk), seg.start + off, seg.end + off) for seg, _, spk in ann.itertracks(yield_label=True)]
        return DiarizationResult(turns, self.name, latency, False, {"audio_prep_s": prep_s, "device": self.device})

    def diarize(self, path, duration, attempt: int = 0, window=None):
        if window is not None:
            return self.diarize_window(path, window[0], window[1], attempt, duration)
        return self._run(Path(path))

    def diarize_window(self, path, w0, w1, attempt, duration):
        return self._run(Path(path), w0, w1)


def get_diarizer(settings: Settings):
    p = settings.diarization_provider
    if p == "gemini":
        if not settings.gemini_api_key:
            raise GeminiError("DIARIZATION_PROVIDER=gemini requires GEMINI_API_KEY (set it in .env).")
        svc = get_service(settings.gemini_api_key, settings.diarization_model)
        share = settings.transcription_provider == "gemini" and settings.transcription_model == settings.diarization_model
        return GeminiDiarizer(svc, share_call=share)
    if p in ("pyannote", "local"):
        return PyannoteDiarizer(settings.pyannote_model, settings.hf_token, settings.device)
    if p == "demo":
        return DemoDiarizer()
    raise RuntimeError(f"Unknown DIARIZATION_PROVIDER {p!r} (supported: pyannote, gemini, demo). "
                       "OpenAI support was removed from this project.")
