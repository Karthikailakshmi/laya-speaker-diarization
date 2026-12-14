import random

import pytest

from backend.laya_engine import SegmentInput, compute_confidence, compute_score, evaluate
from backend.models import LayaConfig

CFG = LayaConfig()


def feats(**kw):
    f = {"overlap_ratio": 0.0, "boundary_quality": 1.0, "neighbor_consistency": 1.0, "asr_quality": 0.8,
         "word_count": 8, "straddling_words": 0, "overlapping_speakers": []}
    f.update(kw)
    return f


def seg(features=None, start=1.0, end=4.0, speaker="Speaker 1", text="hello there"):
    return SegmentInput("001", speaker, start, end, text, features if features is not None else feats())


def test_accept_clean_segment():
    d = evaluate(seg(), 0, CFG)
    assert d.decision == "ACCEPT" and d.retry_stage is None
    assert 0.0 <= d.confidence <= 1.0 and 1.0 <= d.evidence_score <= 10.0
    assert d.reasoning and d.latency_s >= 0 and d.duration == pytest.approx(3.0)


@pytest.mark.parametrize("kw,stage", [({"overlap_ratio": 0.5}, "diarization"), ({"boundary_quality": 0.4, "straddling_words": 3}, "diarization"),
                                      ({"word_count": 0}, "transcription"), ({"asr_quality": 0.1}, "transcription")])
def test_retry_names_stage(kw, stage):
    d = evaluate(seg(feats(**kw)), 0, CFG)
    assert d.decision == "RETRY" and d.retry_stage == stage and "Retry 1/" in d.reasoning


def test_retry_limit_returns_unresolved():
    s = seg(feats(overlap_ratio=0.6))
    decisions = [evaluate(s, a, CFG).decision for a in range(CFG.max_retries + 1)]
    assert decisions == ["RETRY"] * CFG.max_retries + ["UNRESOLVED"]
    assert "exhausted" in evaluate(s, CFG.max_retries, CFG).reasoning


def test_zero_retries_configured():
    d = evaluate(seg(feats(overlap_ratio=0.6)), 0, LayaConfig(max_retries=0))
    assert d.decision == "UNRESOLVED"


@pytest.mark.parametrize("start,end,speaker", [(None, 2.0, "Speaker 1"), (3.0, 2.0, "Speaker 1"), (-1.0, 2.0, "Speaker 1"),
                                               (float("nan"), 2.0, "Speaker 1"), (1.0, 2.0, ""), (1.0, 2.0, None), (1.0, 2.0, "?SPK_9")])
def test_invalid_input_unresolved_without_fabricated_confidence(start, end, speaker):
    d = evaluate(seg(start=start, end=end, speaker=speaker), 0, CFG)
    assert d.decision == "UNRESOLVED" and d.confidence is None and d.evidence_score == 1.0 and "Not evaluable" in d.reasoning


def test_missing_overlap_evidence_is_not_evaluable():
    d = evaluate(seg({"word_count": 3}), 0, CFG)
    assert d.decision == "UNRESOLVED" and d.confidence is None


def test_too_short_segment_unresolved():
    d = evaluate(seg(start=1.0, end=1.2), 0, CFG)
    assert d.decision == "UNRESOLVED" and "minimum" in d.reasoning


def test_isolated_short_flip_triggers_retry_then_unresolved():
    s = seg(feats(neighbor_consistency=0.0), start=1.0, end=1.6)
    assert evaluate(s, 0, CFG).decision == "RETRY"
    assert evaluate(s, 2, CFG).decision == "UNRESOLVED"


def test_laya_failure_is_recorded_not_substituted():
    bad = SegmentInput("009", "Speaker 1", 0.0, 2.0, "x", {"overlap_ratio": 0.0, "word_count": 3, "boundary_quality": "not-a-number"})
    d = evaluate(bad, 0, CFG)
    assert d.decision == "UNRESOLVED" and d.confidence is None and d.error and "LAYA processing error" in d.reasoning


def test_confidence_and_score_always_in_range():
    rng = random.Random(1)
    for _ in range(500):
        f = feats(overlap_ratio=rng.random(), boundary_quality=rng.choice([None, rng.random()]),
                  neighbor_consistency=rng.choice([0.0, 0.5, 1.0]), asr_quality=rng.choice([None, rng.random()]),
                  word_count=rng.randint(0, 20))
        d = evaluate(seg(f, start=0.0, end=rng.uniform(0.1, 10)), rng.randint(0, 3), CFG)
        assert d.decision in ("ACCEPT", "RETRY", "UNRESOLVED")
        assert d.confidence is None or 0.0 <= d.confidence <= 1.0
        assert 1.0 <= d.evidence_score <= 10.0


def test_confidence_and_score_are_distinct_metrics():
    f = feats(asr_quality=0.0)
    assert compute_confidence(f) == 1.0            # ASR quality does not enter confidence
    assert compute_score(f, 3.0, CFG) < 10.0       # but it lowers the evidence score
    assert compute_score(feats(), 0.2, CFG) < compute_score(feats(), 3.0, CFG)  # short duration lowers score


def test_missing_components_renormalise():
    assert compute_confidence(feats(boundary_quality=None, neighbor_consistency=None)) == 1.0
