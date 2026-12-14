"""Shared data structures and environment-based configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

ROOT = Path(__file__).resolve().parent.parent
if load_dotenv:
    load_dotenv(ROOT / ".env")

DECISIONS = ("ACCEPT", "RETRY", "UNRESOLVED")
LAYA_VERSION = "1.0"


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Turn:
    speaker: str
    start: float
    end: float


@dataclass
class TranscriptionResult:
    words: list
    asr_segments: list  # dicts: start, end, text, avg_logprob?, no_speech_prob?
    text: str
    model: str
    latency_s: float  # model call only, monotonic clock
    demo: bool = False
    meta: dict = field(default_factory=dict)


@dataclass
class DiarizationResult:
    turns: list
    model: str
    latency_s: float
    demo: bool = False
    meta: dict = field(default_factory=dict)


@dataclass
class LayaConfig:
    accept_confidence: float = 0.75
    accept_score: float = 6.0
    max_retries: int = 2
    min_segment_s: float = 0.4      # below this: never reliable, UNRESOLVED
    short_segment_s: float = 1.0    # below this: weak evidence, flagged
    full_duration_s: float = 2.0    # duration at which the duration component saturates
    overlap_retry: float = 0.25
    boundary_min: float = 0.8
    asr_min: float = 0.4
    retry_pad_s: float = 2.0

    @classmethod
    def from_env(cls) -> "LayaConfig":
        e = os.environ.get
        d = cls()
        return cls(
            accept_confidence=float(e("LAYA_ACCEPT_CONFIDENCE", d.accept_confidence)),
            accept_score=float(e("LAYA_ACCEPT_SCORE", d.accept_score)),
            max_retries=int(e("LAYA_MAX_RETRIES", d.max_retries)),
            min_segment_s=float(e("LAYA_MIN_SEGMENT_S", d.min_segment_s)),
            short_segment_s=float(e("LAYA_SHORT_SEGMENT_S", d.short_segment_s)),
            overlap_retry=float(e("LAYA_OVERLAP_RETRY", d.overlap_retry)),
            boundary_min=float(e("LAYA_BOUNDARY_MIN", d.boundary_min)),
            asr_min=float(e("LAYA_ASR_MIN", d.asr_min)),
            retry_pad_s=float(e("LAYA_RETRY_PAD_S", d.retry_pad_s)),
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Settings:
    data_dir: Path
    max_upload_mb: int = 100
    transcription_provider: str = "demo"
    diarization_provider: str = "demo"
    transcription_model: str = "gemini-3.5-transcribe"
    diarization_model: str = "gemini-3.5-transcribe"
    pyannote_model: str = "pyannote/speaker-diarization-community-1"
    gemini_api_key: str = ""
    hf_token: str = ""
    device: str = "auto"              # local models: auto | cpu | cuda
    whisper_model: str = "auto"       # auto = large-v3 on GPU, small on CPU
    whisper_compute_type: str = "auto"
    whisper_language: str = ""        # empty = detect
    whisper_beam_size: int = 5
    laya: LayaConfig = field(default_factory=LayaConfig)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "laya.db"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def report_dir(self) -> Path:
        return self.data_dir / "reports"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.upload_dir, self.report_dir):
            p.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ.get
        key = e("GEMINI_API_KEY", "").strip()
        if key.lower().startswith(("your-", "your_")):  # untouched .env.example placeholder = no key
            key = ""
        hf = e("HF_TOKEN", "").strip()
        if hf.startswith("your-"):
            hf = ""
        tp = e("TRANSCRIPTION_PROVIDER", "auto").lower()
        dp = e("DIARIZATION_PROVIDER", "auto").lower()
        # "auto" picks Gemini when a key exists, otherwise the explicitly labelled DEMO adapters. An explicit
        # "gemini" never falls back to demo: a missing/invalid key fails the session with a clear error.
        if tp == "auto":
            tp = "gemini" if key else "demo"
        if dp == "auto":
            dp = "gemini" if key else "demo"
        data = Path(e("DATA_DIR", "data"))
        if not data.is_absolute():
            data = ROOT / data
        return cls(
            data_dir=data,
            max_upload_mb=int(e("MAX_UPLOAD_MB", 100)),
            transcription_provider=tp,
            diarization_provider=dp,
            transcription_model=e("TRANSCRIPTION_MODEL", "gemini-3.5-transcribe"),
            diarization_model=e("DIARIZATION_MODEL", "gemini-3.5-transcribe"),
            pyannote_model=e("PYANNOTE_MODEL", "pyannote/speaker-diarization-community-1"),
            gemini_api_key=key,
            hf_token=hf,
            device=e("LOCAL_DEVICE", "auto").strip().lower(),
            whisper_model=e("WHISPER_MODEL", "auto").strip(),
            whisper_compute_type=e("WHISPER_COMPUTE_TYPE", "auto").strip(),
            whisper_language=e("WHISPER_LANGUAGE", "").strip(),
            whisper_beam_size=int(e("WHISPER_BEAM_SIZE", 5)),
            laya=LayaConfig.from_env(),
        )
