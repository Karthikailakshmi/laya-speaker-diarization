"""DEMO MODE adapters. Output is SYNTHETIC: it is not real transcription, real diarization or real model
latency. It exists so the whole pipeline (including LAYA retries) can run without provider credentials.
A scripted scenario injects known defects that disappear on later attempts so LAYA's logic is exercised."""
from __future__ import annotations

import random
import time

from .models import DiarizationResult, Turn, TranscriptionResult, Word

DEMO_MODEL = "demo-synthetic (NOT a real model)"
SPEAKER_PATTERN = [0, 1, 0, 2, 1, 0, 1, 2, 0, 1, 2, 1]
LINES = [
    "thanks everyone for joining the review today", "happy to walk through the quarterly numbers first",
    "can you share the latest figures for the launch", "the figures look stronger than we expected",
    "i think the timeline needs another week", "that works for the design team as well",
    "let us confirm the owners for each action item", "i will send the summary after the meeting",
]
# index -> (kind, attempt at which the defect disappears). 99 = never fixed.
DEFECTS = {2: ("overlap", 1), 4: ("boundary", 1), 5: ("empty", 1), 7: ("overlap", 99),
           9: ("lowasr", 1), 10: ("flip", 99)}


class DemoScenario:
    def __init__(self, duration: float):
        rng = random.Random(7)
        n = max(6, min(24, int(duration // 3)))
        usable = duration * 0.94 - 0.15 * n
        fixed = {10: 0.5} if n > 10 else {}
        raw = [rng.uniform(0.8, 1.6) for _ in range(n)]
        free = [i for i in range(n) if i not in fixed]
        pool = max(0.3 * len(free), usable - sum(fixed.values()))
        total = sum(raw[i] for i in free)
        t = duration * 0.02
        self.turns, self.words = [], []  # truth: (speaker, start, end); words per turn
        for i in range(n):
            length = fixed.get(i, raw[i] / total * pool if total else 1.0)
            spk = f"SPK_{'ABC'[SPEAKER_PATTERN[i % len(SPEAKER_PATTERN)]]}"
            self.turns.append((spk, t, t + length))
            k = max(3, int(length * 2.4))
            vocab = (LINES[i % len(LINES)].split() * 4)[:k]
            slot = length / k
            self.words.append([(t + j * slot, t + j * slot + slot * 0.8, w) for j, w in enumerate(vocab)])
            t += length + 0.15
        self.defects = {i: d for i, d in DEFECTS.items() if i < n}

    def _active(self, i, attempt):
        d = self.defects.get(i)
        return d[0] if d and attempt < d[1] else None

    def observed_turns(self, attempt: int):
        out = [[s, a, b] for s, a, b in self.turns]
        for i, (s, a, b) in enumerate(self.turns):
            kind = self._active(i, attempt)
            slot = (b - a) / len(self.words[i])
            if kind == "boundary":
                out[i][1], out[i][2] = a + 0.3 * slot, b - 0.5 * slot
            elif kind == "overlap" and i > 0:
                out[i - 1][2] = max(out[i - 1][2], a + 0.4 * (b - a))
        return [Turn(s, a, b) for s, a, b in out]

    def observed_words(self, attempt: int):
        res = []
        for i, ws in enumerate(self.words):
            if self._active(i, attempt) == "empty":
                continue
            res += [Word(a, b, w) for a, b, w in ws]
        return res

    def asr_segments(self, attempt: int):
        out = []
        for i, (s, a, b) in enumerate(self.turns):
            bad = self._active(i, attempt) == "lowasr"
            out.append({"start": a, "end": b, "text": " ".join(w for *_, w in self.words[i]),
                        "avg_logprob": -1.3 if bad else -0.25, "no_speech_prob": 0.3 if bad else 0.02})
        return out


class DemoTranscriber:
    name, demo = DEMO_MODEL, True

    def transcribe(self, path, duration, attempt: int = 0, window=None) -> TranscriptionResult:
        t0 = time.perf_counter()
        sc = DemoScenario(duration)
        words, segs = sc.observed_words(attempt), sc.asr_segments(attempt)
        if window:
            w0, w1 = window
            words = [w for w in words if w0 <= (w.start + w.end) / 2 < w1]
            segs = [s for s in segs if s["end"] > w0 and s["start"] < w1]
        text = " ".join(w.text for w in words)
        return TranscriptionResult(words, segs, text, DEMO_MODEL, time.perf_counter() - t0, True,
                                   {"note": "synthetic demo output"})

    def transcribe_window(self, path, w0, w1, attempt, duration):
        return self.transcribe(path, duration, attempt, (w0, w1))


class DemoDiarizer:
    name, demo = DEMO_MODEL, True

    def diarize(self, path, duration, attempt: int = 0, window=None) -> DiarizationResult:
        t0 = time.perf_counter()
        turns = DemoScenario(duration).observed_turns(attempt)
        if window:
            w0, w1 = window
            turns = [Turn(t.speaker, max(t.start, w0), min(t.end, w1)) for t in turns if t.end > w0 and t.start < w1]
        return DiarizationResult(turns, DEMO_MODEL, time.perf_counter() - t0, True,
                                 {"note": "synthetic demo output"})

    def diarize_window(self, path, w0, w1, attempt, duration):
        return self.diarize(path, duration, attempt, (w0, w1))
