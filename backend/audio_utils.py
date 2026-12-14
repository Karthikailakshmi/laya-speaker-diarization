"""Audio validation and preparation (ffmpeg/ffprobe). A .wav fallback uses the stdlib if ffprobe is absent."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import wave
from pathlib import Path

ALLOWED_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".opus", ".webm"}
ALLOWED_MIME = {
    "audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave", "audio/mpeg", "audio/mp3", "audio/mp4",
    "audio/x-m4a", "audio/m4a", "audio/flac", "audio/x-flac", "audio/ogg", "application/ogg",
    "audio/aac", "audio/x-aac", "audio/opus", "audio/webm", "video/webm", "video/mp4",
    "application/octet-stream", "",
}


class AudioError(Exception):
    pass


def clean_filename(name: str | None) -> str:
    """Never trust user-supplied names: strip paths, control chars and odd symbols."""
    base = Path((name or "audio").replace("\\", "/")).name
    base = re.sub(r"[^\w.\- ]+", "_", base).strip(" .") or "audio"
    return base[:120]


def _run(cmd, timeout=300):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise AudioError(f"{cmd[0]} is not installed. Install ffmpeg (includes ffprobe) and retry.")
    except subprocess.TimeoutExpired:
        raise AudioError("Audio processing timed out.")


def probe_and_validate(path: Path) -> dict:
    """Return {duration_s, format, codec, sample_rate, channels}; raise AudioError if not decodable audio."""
    path = Path(path)
    ext = path.suffix.lower()
    if shutil.which("ffprobe") is None:
        if ext == ".wav":
            try:
                with wave.open(str(path), "rb") as w:
                    dur = w.getnframes() / float(w.getframerate())
                    if dur <= 0:
                        raise AudioError("Audio file contains no samples.")
                    return {"duration_s": dur, "format": "wav", "codec": "pcm",
                            "sample_rate": w.getframerate(), "channels": w.getnchannels()}
            except (wave.Error, EOFError) as exc:
                raise AudioError(f"Corrupt or unreadable WAV file: {exc}")
        raise AudioError("ffprobe/ffmpeg not found. Install ffmpeg to validate non-WAV formats.")
    r = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)], 60)
    if r.returncode != 0:
        raise AudioError("File is not decodable audio (ffprobe failed).")
    info = json.loads(r.stdout or "{}")
    streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise AudioError("No audio stream found in file.")
    d = _run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "null", "-"], 600)
    if d.returncode != 0 or d.stderr.strip():
        raise AudioError("Audio is corrupt or cannot be fully decoded.")
    fmt = info.get("format", {})
    dur = float(fmt.get("duration") or streams[0].get("duration") or 0)
    if dur <= 0:
        raise AudioError("Could not determine a positive audio duration.")
    return {"duration_s": dur, "format": (fmt.get("format_name") or ext.strip(".")).split(",")[0],
            "codec": streams[0].get("codec_name"), "sample_rate": int(streams[0].get("sample_rate") or 0),
            "channels": int(streams[0].get("channels") or 0)}


def prepare_for_api(src: Path, dst: Path, start: float | None = None, end: float | None = None) -> Path:
    """Convert (optionally a window of) audio to 16 kHz mono MP3 so uploads stay far below API size limits."""
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if end is not None:
        cmd += ["-to", f"{end:.3f}"] if start is None else ["-t", f"{max(0.1, end - start):.3f}"]
    cmd += ["-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", str(dst)]
    r = _run(cmd, 600)
    if r.returncode != 0:
        raise AudioError(f"Audio preparation failed: {r.stderr.strip()[:300]}")
    return dst
