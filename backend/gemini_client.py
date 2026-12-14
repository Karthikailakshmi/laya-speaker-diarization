"""Google Gemini transcription + speaker diarization (shared by the transcription and diarization adapters).

Verified against Google's docs (ai.google.dev/gemini-api/docs/transcribe and .../models/gemini-3.5-transcribe):
 - Model `gemini-3.5-transcribe` is called through the **Interactions API** (`client.interactions.create`), with audio
   uploaded through the Files API. It is NOT a generateContent model.
 - `generation_config.transcription_config.mode = {"type": "verbatim", "diarization_mode": "speaker",
   "timestamp_granularities": ["word"]}` returns, per word, a `word_info` annotation with `text`, `speaker`
   (e.g. "spk_1"), `start_offset` and `end_offset` (strings such as "0.100s"). One call therefore yields
   transcription AND diarization; this module makes that single call and both adapters reuse it.
 - Limits: unary audio up to 1 h, but only 30 min when diarization or word timestamps are enabled; up to 8 speakers
   (attribution for 3+ is documented as experimental); word timestamps "may degrade transcription accuracy".
 - NOT returned: per-segment avg log-prob / no-speech probability. LAYA's ASR-quality component is therefore
   absent for Gemini (it is dropped and the remaining weights renormalised; never invented).
 - Not returned: overlapping speech. Every word has exactly one speaker, so Gemini turns never overlap.
The Interactions API is documented as Beta; the parser accepts both the current `steps[].content[].annotations[]`
layout and the older `outputs[].annotations[]` layout.
"""
from __future__ import annotations

import re
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from . import audio_utils
from .models import Word

MAX_DIARIZED_AUDIO_S = 30 * 60   # documented limit when diarization / word timestamps are enabled
UPLOAD_MIME = "audio/mp3"        # audio_utils.prepare_for_api always produces MP3
TRANSIENT_CODES = {429, 500, 502, 503, 504}


class GeminiError(RuntimeError):
    """Any failure talking to Gemini; the message is safe to show to the user (never contains the API key)."""


@dataclass
class GeminiResult:
    words: list                      # Word, offset to the ORIGINAL audio timeline
    speakers: list                   # speaker id per word (None if the model gave none); same order as words
    text: str
    latency_s: float                 # interactions.create call only (monotonic clock)
    meta: dict = field(default_factory=dict)


# ---------- pure helpers (unit-tested) ----------
def parse_offset(value) -> float:
    """'0.100s' | 0.1 | '0.1' | timedelta-like -> seconds as float."""
    if value is None:
        raise GeminiError("Gemini returned a word without a timestamp.")
    if hasattr(value, "total_seconds"):
        return float(value.total_seconds())
    if isinstance(value, (int, float)):
        return float(value)
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*s?\s*", str(value))
    if not m:
        raise GeminiError(f"Unrecognised Gemini timestamp format: {value!r}")
    return float(m.group(1))


def _g(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def iter_word_annotations(interaction):
    """Yield every `word_info` annotation, in order, from either response layout."""
    containers = _g(interaction, "steps", None)
    if containers:
        for step in containers:
            for content in _g(step, "content", None) or []:
                yield from _annotations(content)
        return
    for out in _g(interaction, "outputs", None) or []:  # older (pre May 2026) layout
        yield from _annotations(out)


def _annotations(content):
    for ann in _g(content, "annotations", None) or []:
        if _g(ann, "type") == "word_info":
            yield ann


def parse_interaction(interaction, offset: float = 0.0):
    """Return (words, speakers, text). `offset` maps clip-relative times onto the original audio timeline."""
    words, speakers = [], []
    for ann in iter_word_annotations(interaction):
        txt = str(_g(ann, "text", "") or "").strip()
        if not txt:
            continue
        s, e = parse_offset(_g(ann, "start_offset")), parse_offset(_g(ann, "end_offset"))
        if e < s:
            raise GeminiError(f"Gemini returned a word with end before start ({s}s > {e}s).")
        words.append(Word(s + offset, e + offset, txt))
        spk = _g(ann, "speaker")
        speakers.append(str(spk) if spk not in (None, "") else None)
    text = _g(interaction, "output_text", None) or " ".join(w.text for w in words)
    return words, speakers, str(text)


def group_runs(words, speakers, gap_s: float, skip_unlabelled: bool = True):
    """Consecutive words by the same speaker form a run; a silence longer than `gap_s` also ends a run.
    Returns [(speaker, [Word, ...]), ...]. Words without a speaker are skipped (never given an invented label)
    unless `skip_unlabelled` is False (used only for transcript segments, where the speaker is irrelevant)."""
    runs: list = []
    for w, spk in zip(words, speakers):
        if spk is None and skip_unlabelled:
            continue
        if runs and runs[-1][0] == spk and w.start - runs[-1][1][-1].end <= gap_s:
            runs[-1][1].append(w)
        else:
            runs.append((spk, [w]))
    return runs


def map_error(exc: Exception, model: str, secret: str = "") -> GeminiError:
    """Translate SDK/network exceptions into actionable messages."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    detail = str(getattr(exc, "message", None) or exc)
    if secret:
        detail = detail.replace(secret, "***")
    detail = detail[:300]
    if code in (401, 403):
        msg = "Gemini rejected the credentials or access was denied. Check GEMINI_API_KEY and that it may use this model."
    elif code == 404:
        msg = (f"Gemini returned 404 (not found) for model '{model}': the model may not be available to this API key/"
               f"project, or the installed google-genai SDK may be too old for the Interactions API. "
               f"Run `python check_gemini.py` to diagnose. Google said: {detail}")
    elif code == 400:
        msg = f"Gemini rejected the request (unsupported audio, unsupported options or invalid input): {detail}"
    elif code == 429:
        msg = f"Gemini rate limit or quota exceeded: {detail}"
    elif code in TRANSIENT_CODES:
        msg = f"Gemini service error ({code}): {detail}"
    else:
        msg = f"Gemini request failed ({type(exc).__name__}): {detail}"
    return GeminiError(msg)


def _build_client(api_key: str):
    try:
        from google import genai  # lazily imported so demo mode and the unit tests need no SDK
    except ImportError as exc:
        raise GeminiError("The Google GenAI SDK is not installed. Run: pip install -r requirements.txt "
                          "(needs google-genai>=2.5.0).") from exc
    # gemini-3.5-transcribe / the Interactions API are served on v1beta only (Google's 404: "only available in
    # v1beta"). Override with GEMINI_API_VERSION if Google promotes it to another version.
    import os
    return genai.Client(api_key=api_key, http_options={"api_version": os.environ.get("GEMINI_API_VERSION", "v1beta")})


# ---------- service ----------
class _Entry:
    __slots__ = ("event", "result", "error", "consumed", "owner")

    def __init__(self, owner):
        self.event, self.result, self.error, self.consumed, self.owner = threading.Event(), None, None, set(), owner


class GeminiService:
    """One Gemini connection. `call()` runs a real API request; `shared_full_file()` lets the transcription and
    diarization stages (which run concurrently on the same full file) share ONE request instead of two.
    Window (retry) calls are never shared or cached: a retry must produce fresh evidence."""

    def __init__(self, api_key: str, model: str, client=None, sleep=time.sleep, max_attempts: int = 3,
                 upload_poll_s: float = 1.0, upload_timeout_s: float = 120.0):
        if not api_key:
            raise GeminiError("GEMINI_API_KEY is missing. Set it in .env (see .env.example).")
        if not model:
            raise GeminiError("No Gemini model configured (TRANSCRIPTION_MODEL / DIARIZATION_MODEL).")
        self.api_key, self.model = api_key, model
        self._client = client
        self._sleep, self.max_attempts = sleep, max_attempts
        self._poll_s, self._timeout_s = upload_poll_s, upload_timeout_s
        self._lock = threading.Lock()
        self._entries: "OrderedDict[tuple, _Entry]" = OrderedDict()

    @property
    def client(self):
        if self._client is None:
            self._client = _build_client(self.api_key)
        return self._client

    # -- the real call --
    def call(self, src, start=None, end=None, duration=None) -> GeminiResult:
        src = Path(src)
        clip_s = (end - start) if (start is not None and end is not None) else duration
        if clip_s is not None and clip_s > MAX_DIARIZED_AUDIO_S:
            raise GeminiError(
                f"Audio is {clip_s / 60:.1f} min; {self.model} supports at most {MAX_DIARIZED_AUDIO_S // 60} min per "
                "request when speaker diarization and word timestamps are enabled. Split the file into shorter parts.")
        with tempfile.TemporaryDirectory() as tmp:
            t_prep = time.perf_counter()
            try:
                clip = audio_utils.prepare_for_api(src, Path(tmp) / "in.mp3", start, end)
            except audio_utils.AudioError as exc:
                raise GeminiError(f"Unsupported or unreadable audio: {exc}") from exc
            prep_s = time.perf_counter() - t_prep
            uploaded = None
            try:
                t_up = time.perf_counter()
                uploaded = self._upload(clip)
                upload_s = time.perf_counter() - t_up
                interaction, latency, attempts = self._interact(uploaded)
            finally:
                self._cleanup(uploaded)
        words, speakers, text = parse_interaction(interaction, start or 0.0)
        if clip_s and words and words[-1].end > (start or 0.0) + clip_s + 5.0:
            raise GeminiError("Gemini returned timestamps beyond the end of the submitted audio; refusing to use them.")
        return GeminiResult(words, speakers, text, latency,
                            {"audio_prep_s": prep_s, "upload_s": upload_s, "api_attempts": attempts,
                             "speakers_returned": sorted({s for s in speakers if s}),
                             "words_without_speaker": sum(1 for s in speakers if s is None),
                             "api": "interactions"})

    def _upload(self, clip: Path):
        try:
            f = self.client.files.upload(file=str(clip), config={"mime_type": UPLOAD_MIME})
            deadline = time.monotonic() + self._timeout_s
            while str(getattr(getattr(f, "state", None), "name", getattr(f, "state", "")) or "").upper() == "PROCESSING":
                if time.monotonic() > deadline:
                    raise GeminiError("Timed out waiting for Gemini to process the uploaded audio.")
                self._sleep(self._poll_s)
                f = self.client.files.get(name=f.name)
            if str(getattr(getattr(f, "state", None), "name", "") or "").upper() == "FAILED":
                raise GeminiError("Gemini could not process the uploaded audio (unsupported or corrupt format).")
            return f
        except GeminiError:
            raise
        except Exception as exc:
            raise map_error(exc, self.model, self.api_key) from None

    def _interact(self, uploaded):
        cfg = {"transcription_config": {"mode": {"type": "verbatim", "diarization_mode": "speaker",
                                                  "timestamp_granularities": ["word"]}}}
        inp = [{"type": "audio", "uri": uploaded.uri, "mime_type": UPLOAD_MIME}]
        last: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                t0 = time.perf_counter()  # monotonic: model call only
                it = self.client.interactions.create(model=self.model, input=inp, generation_config=cfg)
                return it, time.perf_counter() - t0, attempt
            except Exception as exc:
                last = exc
                code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                if code in TRANSIENT_CODES and attempt < self.max_attempts:
                    self._sleep(2.0 * attempt)
                    continue
                break
        raise map_error(last, self.model, self.api_key) from None

    def _cleanup(self, uploaded) -> None:
        if uploaded is None:
            return
        try:  # best effort: do not leave user audio in the Files API longer than needed
            self.client.files.delete(name=uploaded.name)
        except Exception:
            pass

    # -- single shared call for the two concurrent full-file stages --
    def shared_full_file(self, src, duration, role: str) -> tuple:
        """Returns (GeminiResult, owns_latency). Exactly one API request serves both roles ('transcription' and
        'diarization'); the transcription role owns the latency so cumulative latency counts the call once."""
        key = (str(src), self.model)
        with self._lock:
            ent = self._entries.get(key)
            if ent is None or role in ent.consumed:
                ent = _Entry(owner=role)
                self._entries[key] = ent
                self._entries.move_to_end(key)
                while len(self._entries) > 16:
                    self._entries.popitem(last=False)
                runner = True
            else:
                runner = False
            ent.consumed.add(role)
            if len(ent.consumed) == 2:
                self._entries.pop(key, None)  # both roles served: the next request is a fresh call
        if runner:
            try:
                ent.result = self.call(src, duration=duration)
            except Exception as exc:
                ent.error = exc
            finally:
                ent.event.set()
        else:
            ent.event.wait()
        if ent.error is not None:
            raise ent.error
        return ent.result, role == "transcription"


_services: dict = {}
_services_lock = threading.Lock()


def get_service(api_key: str, model: str) -> GeminiService:
    """One service per (key, model) so concurrent stages in the same process share requests."""
    k = (api_key, model)
    with _services_lock:
        if k not in _services:
            _services[k] = GeminiService(api_key, model)
        return _services[k]
