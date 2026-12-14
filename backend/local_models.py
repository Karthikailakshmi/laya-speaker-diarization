"""Local model loading and reuse for faster-whisper and pyannote.audio.

Each model is loaded once per process and reused by every session and every LAYA retry. Heavy libraries are
imported lazily, so demo and Gemini modes (and the unit tests) do not need them installed."""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000

_cache: dict = {}
_load_lock = threading.Lock()


def load_audio(path, start: float | None = None, end: float | None = None) -> np.ndarray:
    """Decode (optionally a window of) any supported file to 16 kHz mono float32 with ffmpeg, in memory."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(Path(path))]
    if end is not None:
        cmd += ["-t", f"{max(0.1, end - (start or 0.0)):.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=600)
    except FileNotFoundError:
        raise RuntimeError("ffmpeg is not installed or not on PATH.")
    except subprocess.TimeoutExpired:
        raise RuntimeError("Audio decoding timed out.")
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"Audio decoding failed: {r.stderr.decode(errors='replace')[:300]}")
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def _cached(key, factory):
    """Return (model, inference_lock), creating the model at most once. A failed load is not cached."""
    with _load_lock:
        if key not in _cache:
            _cache[key] = (factory(), threading.Lock())
        return _cache[key]


def get_whisper(model: str, device: str, compute_type: str):
    """Return (WhisperModel, lock, model_name, device, compute_type). 'auto' picks the GPU when one is usable."""
    try:
        import ctranslate2
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("faster-whisper is not installed. Run: pip install -r requirements-local.txt") from exc
    if device == "auto":
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    if model == "auto":
        model = "large-v3" if device == "cuda" else "small"
    m, lock = _cached(("whisper", model, device, compute_type),
                      lambda: WhisperModel(model, device=device, compute_type=compute_type))
    return m, lock, model, device, compute_type


def get_pyannote(model: str, hf_token: str, device: str):
    """Return (Pipeline, lock, device). Without HF_TOKEN the saved `hf auth login` token / local cache is used."""
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError("pyannote.audio is not installed. Run: pip install -r requirements-local.txt") from exc
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    def load():
        token = hf_token or None  # None = huggingface_hub's own saved authentication
        try:
            try:
                pipe = Pipeline.from_pretrained(model, token=token)
            except TypeError:  # pyannote.audio 3.x names the argument differently
                pipe = Pipeline.from_pretrained(model, use_auth_token=token)
        except Exception as exc:
            detail = str(exc).replace(hf_token, "***") if hf_token else str(exc)
            raise RuntimeError(f"Could not load {model}. Accept its terms on Hugging Face and check your token "
                               f"(HF_TOKEN or `hf auth login`). {type(exc).__name__}: {detail[:300]}") from None
        if pipe is None:
            raise RuntimeError(f"Could not load {model}: accept its terms on Hugging Face and check your token.")
        pipe.to(torch.device(device))
        return pipe

    pipe, lock = _cached(("pyannote", model, device), load)
    return pipe, lock, device
