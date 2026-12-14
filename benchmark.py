"""Benchmark the local pipeline on one audio file:  python benchmark.py path/to/audio.mp3

Runs the real pipeline (transcription, diarization, LAYA, retries) with faster-whisper and pyannote and prints the
measured timings. Results go to a temporary database, so your session history is not touched."""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
import time
from pathlib import Path

from backend import audio_utils, database as db
from backend.diarization import get_diarizer
from backend.models import Settings
from backend.pipeline import SPEAKER_DETECTION_LIMIT_S, SPEAKER_DETECTION_TARGET_S, PipelineRun
from backend.transcription import get_transcriber


def verdict(seconds: float) -> str:
    if seconds <= SPEAKER_DETECTION_TARGET_S:
        return "within target"
    return "within hard limit, over target" if seconds <= SPEAKER_DETECTION_LIMIT_S else "OVER HARD LIMIT"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--out", type=Path, default=Path("benchmark_results.json"))
    args = ap.parse_args()
    duration = audio_utils.probe_and_validate(args.audio)["duration_s"]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = dataclasses.replace(Settings.from_env(), data_dir=Path(tmp),
                                transcription_provider="local", diarization_provider="pyannote")
        s.ensure_dirs()
        db.init_db(s.db_path)
        t0 = time.perf_counter()
        tr, dg = get_transcriber(s), get_diarizer(s)
        load_s = time.perf_counter() - t0
        conn = db.connect(s.db_path)
        try:
            db.create_session(conn, "bench", args.audio.name, audio_duration_s=duration, audio_format="audio")
            PipelineRun(s, "bench", args.audio, duration, tr, dg).run()
            r = dict(db.get_session(conn, "bench"))
        finally:
            conn.close()

    if r["status"] != "completed":
        print(f"FAILED: {r['error_message']}")
        return 2

    result = {
        "file": args.audio.name, "audio_duration_s": duration,
        "transcription_model": tr.name, "transcription_device": f"{tr.device}/{tr.compute_type}",
        "diarization_model": dg.name, "diarization_device": dg.device, "model_load_s": load_s,
        "speaker_detection_s": r["speaker_detection_latency_s"], "diarization_s": r["diarization_latency_s"],
        "transcription_s": r["transcription_latency_s"], "laya_s": r["laya_latency_s"],
        "retry_s": r["retry_latency_s"], "total_processing_s": r["end_to_end_s"], "rtf": r["rtf"],
        "speakers": r["num_speakers"], "segments": r["num_segments"],
    }
    result["diarization_plus_speaker_detection_s"] = result["diarization_s"] + result["speaker_detection_s"]
    for k, v in result.items():
        print(f"{k:38s} {v:.3f}" if isinstance(v, float) else f"{k:38s} {v}")
    print(f"\nSpeaker detection (app metric):          {verdict(result['speaker_detection_s'])}")
    print(f"Diarization + speaker detection (full):  {verdict(result['diarization_plus_speaker_detection_s'])}")
    print("Total processing excludes model loading. Transcription and diarization run concurrently.")
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result["diarization_plus_speaker_detection_s"] <= SPEAKER_DETECTION_LIMIT_S else 1


if __name__ == "__main__":
    sys.exit(main())
