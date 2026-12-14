"""Transcription stage adapters.
 - gemini: `gemini-3.5-transcribe` via the Interactions API (see gemini_client.py). Returns word-level timestamps and
           transcript text. Gemini returns NO per-segment confidence (avg_logprob / no_speech_prob), so
           `asr_segments` carry timestamps and text only and LAYA's ASR-quality evidence is simply absent.
 - local:  faster-whisper on this machine. Supplies word timestamps AND per-segment avg_logprob / no_speech_prob,
           so LAYA's ASR-quality evidence is available.
 - demo:   synthetic output, clearly labelled."""
from __future__ import annotations

import time
from pathlib import Path

from . import local_models
from .demo import DemoTranscriber
from .gemini_client import GeminiError, GeminiService, get_service, group_runs
from .models import Settings, TranscriptionResult, Word

SEGMENT_GAP_S = 1.0  # a pause longer than this ends an ASR segment


def _g(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class GeminiTranscriber:
    demo = False

    def __init__(self, service: GeminiService, share_call: bool = False):
        self.service, self.share_call = service, share_call
        self.model = self.name = service.model

    def _result(self, g, latency: float, extra: dict) -> TranscriptionResult:
        runs = group_runs(g.words, g.speakers, SEGMENT_GAP_S, skip_unlabelled=False)
        segs = [{"start": ws[0].start, "end": ws[-1].end, "text": " ".join(w.text for w in ws),
                 "avg_logprob": None, "no_speech_prob": None} for _, ws in runs]
        meta = dict(g.meta, **extra)
        meta["asr_confidence_available"] = False
        return TranscriptionResult(list(g.words), segs, g.text, self.model, latency, False, meta)

    def transcribe(self, path, duration, attempt: int = 0, window=None) -> TranscriptionResult:
        if window is not None:
            return self.transcribe_window(path, window[0], window[1], attempt, duration)
        if self.share_call:
            g, owns = self.service.shared_full_file(Path(path), duration, "transcription")
            return self._result(g, g.latency_s if owns else 0.0, {"shared_call": True})
        g = self.service.call(Path(path), duration=duration)
        return self._result(g, g.latency_s, {})

    def transcribe_window(self, path, w0, w1, attempt, duration) -> TranscriptionResult:
        # Timestamps are offset by w0 inside the service, so they lie on the original audio timeline.
        g = self.service.call(Path(path), w0, w1, duration)
        return self._result(g, g.latency_s, {})


class FasterWhisperTranscriber:
    demo = False

    def __init__(self, model: str = "auto", device: str = "auto", compute_type: str = "auto",
                 language: str = "", beam_size: int = 5):
        self.whisper, self.lock, size, self.device, self.compute_type = local_models.get_whisper(
            model, device, compute_type)
        self.model = self.name = f"faster-whisper-{size}"
        self.language, self.beam_size = language or None, beam_size

    def _run(self, path, start=None, end=None) -> TranscriptionResult:
        t_prep = time.perf_counter()
        audio = local_models.load_audio(path, start, end)
        prep_s = time.perf_counter() - t_prep
        offset = start or 0.0
        with self.lock:  # timed inside the lock: latency is inference only, not queueing
            t0 = time.perf_counter()
            segments, info = self.whisper.transcribe(
                audio, language=self.language, beam_size=self.beam_size, word_timestamps=True,
                vad_filter=True, condition_on_previous_text=False)
            segments = list(segments)  # a generator: inference happens here
            latency = time.perf_counter() - t0
        words, asr = [], []
        for s in segments:
            asr.append({"start": s.start + offset, "end": s.end + offset, "text": s.text.strip(),
                        "avg_logprob": s.avg_logprob, "no_speech_prob": s.no_speech_prob})
            for w in s.words or []:
                if w.word.strip():
                    words.append(Word(w.start + offset, max(w.start, w.end) + offset, w.word.strip()))
        meta = {"audio_prep_s": prep_s, "device": self.device, "compute_type": self.compute_type,
                "language": info.language, "asr_confidence_available": True}
        return TranscriptionResult(words, asr, " ".join(a["text"] for a in asr), self.model, latency, False, meta)

    def transcribe(self, path, duration, attempt: int = 0, window=None) -> TranscriptionResult:
        if window is not None:
            return self.transcribe_window(path, window[0], window[1], attempt, duration)
        return self._run(path)

    def transcribe_window(self, path, w0, w1, attempt, duration) -> TranscriptionResult:
        return self._run(path, w0, w1)


def get_transcriber(settings: Settings):
    p = settings.transcription_provider
    if p == "gemini":
        if not settings.gemini_api_key:
            raise GeminiError("TRANSCRIPTION_PROVIDER=gemini requires GEMINI_API_KEY (set it in .env).")
        svc = get_service(settings.gemini_api_key, settings.transcription_model)
        share = settings.diarization_provider == "gemini" and settings.diarization_model == settings.transcription_model
        return GeminiTranscriber(svc, share_call=share)
    if p in ("local", "faster-whisper"):
        return FasterWhisperTranscriber(settings.whisper_model, settings.device, settings.whisper_compute_type,
                                        settings.whisper_language, settings.whisper_beam_size)
    if p == "demo":
        return DemoTranscriber()
    raise RuntimeError(f"Unknown TRANSCRIPTION_PROVIDER {p!r} (supported: local, gemini, demo). "
                       "OpenAI support was removed from this project.")
