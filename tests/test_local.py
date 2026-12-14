"""Local adapters and benchmark with fake models: no downloads, no faster-whisper / pyannote / torch needed."""
import sys
import threading
import types

import numpy as np
import pytest

import benchmark
from backend import local_models
from backend.diarization import PyannoteDiarizer, get_diarizer
from backend.models import Settings
from backend.transcription import FasterWhisperTranscriber, get_transcriber

NS = types.SimpleNamespace


class FakeWhisper:
    def transcribe(self, audio, **kw):
        assert kw["word_timestamps"]
        words = [NS(start=0.1, end=0.5, word=" hello"), NS(start=0.6, end=0.9, word=" there")]
        seg = NS(start=0.1, end=0.9, text=" hello there", avg_logprob=-0.2, no_speech_prob=0.01, words=words)
        return iter([seg]), NS(language="ta")


class FakeAnnotation:
    def itertracks(self, yield_label):
        yield NS(start=0.0, end=1.0), "A", "SPEAKER_00"


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr(local_models, "load_audio", lambda *a, **k: np.zeros(16000, dtype=np.float32))
    monkeypatch.setattr(local_models, "get_whisper",
                        lambda *a: (FakeWhisper(), threading.Lock(), "small", "cpu", "int8"))
    monkeypatch.setattr(local_models, "get_pyannote",
                        lambda *a: (lambda x: NS(speaker_diarization=FakeAnnotation()), threading.Lock(), "cpu"))
    monkeypatch.setitem(sys.modules, "torch", NS(from_numpy=lambda a: NS(unsqueeze=lambda d: a)))


def test_factories(tmp_path):
    s = Settings(data_dir=tmp_path, transcription_provider="local", diarization_provider="pyannote")
    assert isinstance(get_transcriber(s), FasterWhisperTranscriber)
    assert isinstance(get_diarizer(s), PyannoteDiarizer)


def test_window_timestamps_are_offset_and_asr_confidence_kept():
    r = FasterWhisperTranscriber().transcribe_window("x.mp3", 10.0, 12.0, 1, 60.0)
    assert [w.text for w in r.words] == ["hello", "there"] and r.words[0].start == pytest.approx(10.1)
    assert r.asr_segments[0]["avg_logprob"] == -0.2
    d = PyannoteDiarizer("m").diarize_window("x.mp3", 10.0, 12.0, 1, 60.0)
    assert d.turns[0].start == 10.0 and d.turns[0].end == 11.0


def test_model_is_loaded_once():
    made = []
    key = ("test-model",)
    local_models._cache.pop(key, None)
    for _ in range(2):
        local_models._cached(key, lambda: made.append(1))
    assert len(made) == 1


def test_benchmark_runs_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(benchmark.audio_utils, "probe_and_validate", lambda p: {"duration_s": 1.0})
    out = tmp_path / "r.json"
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "x.mp3", "--out", str(out)])
    assert benchmark.main() == 0 and out.exists()
    assert "total_processing_s" in capsys.readouterr().out


@pytest.mark.parametrize("seconds,expected", [(0.9, "within target"), (1.2, "within hard limit, over target"),
                                              (1.6, "OVER HARD LIMIT")])
def test_limit_verdict(seconds, expected):
    assert benchmark.verdict(seconds) == expected
