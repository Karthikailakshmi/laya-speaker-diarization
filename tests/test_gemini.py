"""Gemini adapters, tested with a fake client: no network, no API key, no paid calls, no ffmpeg required."""
import pathlib
import re
import sys
import threading
import types

import pytest

from backend import audio_utils, database as db, gemini_client as gc
from backend.diarization import GeminiDiarizer, get_diarizer
from backend.models import Settings
from backend.pipeline import PipelineRun
from backend.transcription import GeminiTranscriber, get_transcriber

# Ground truth on the ORIGINAL timeline: (speaker, start, end, text)
TRUTH = [("spk_1", 0.0 + 0.5 * i, 0.4 + 0.5 * i, f"a{i}") for i in range(8)] + \
        [("spk_2", 4.6 + 0.5 * i, 5.0 + 0.5 * i, f"b{i}") for i in range(8)]


class APIError(Exception):
    def __init__(self, code, message="boom"):
        super().__init__(message)
        self.code, self.message = code, message


class FakeClient:
    """Mimics client.files / client.interactions. The 'uploaded file' carries its window so that the response
    contains clip-RELATIVE offsets, exactly like the real API for a clipped file."""

    def __init__(self, fail_with=None, fail_times=0, layout="steps", no_speaker=False):
        self.calls, self.deleted, self.configs = 0, [], []
        self.fail_with, self.fail_times, self.layout, self.no_speaker = fail_with, fail_times, layout, no_speaker
        self._lock = threading.Lock()
        self.files = types.SimpleNamespace(upload=self._upload, get=lambda name: None, delete=self._delete)
        self.interactions = types.SimpleNamespace(create=self._create)

    def _upload(self, file, config=None):
        start, end = pathlib.Path(file).read_text().split("|")
        return types.SimpleNamespace(name="files/x", uri=f"uri://{start}|{end}", mime_type="audio/mp3",
                                     state=types.SimpleNamespace(name="ACTIVE"))

    def _delete(self, name):
        self.deleted.append(name)

    def _create(self, model, input, generation_config):
        with self._lock:
            self.calls += 1
            n = self.calls
        self.configs.append((model, generation_config))
        if self.fail_with is not None and n <= self.fail_times:
            raise APIError(self.fail_with, "upstream said no")
        s, e = (float(x) for x in input[0]["uri"][6:].split("|"))
        anns = []
        for spk, a, b, txt in TRUTH:
            if (a + b) / 2 >= s and (a + b) / 2 < e:
                anns.append({"type": "word_info", "text": txt, "speaker": None if self.no_speaker else spk,
                             "start_offset": f"{a - s:.3f}s", "end_offset": f"{b - s:.3f}s"})
        text = " ".join(x["text"] for x in anns)
        if self.layout == "steps":
            return types.SimpleNamespace(output_text=text, steps=[types.SimpleNamespace(
                type="model_output", content=[types.SimpleNamespace(annotations=[types.SimpleNamespace(**a) for a in anns])])])
        return {"output_text": text, "outputs": [{"annotations": anns}]}


@pytest.fixture(autouse=True)
def no_ffmpeg(monkeypatch):
    def fake_prepare(src, dst, start=None, end=None):
        pathlib.Path(dst).write_text(f"{0.0 if start is None else start}|{1e9 if end is None else end}")
        return dst
    monkeypatch.setattr(audio_utils, "prepare_for_api", fake_prepare)


def svc(client, **kw):
    return gc.GeminiService("k-secret-123", "gemini-3.5-transcribe", client=client, sleep=lambda s: None, **kw)


# ---------- parsing ----------
@pytest.mark.parametrize("v,exp", [("0.100s", 0.1), ("12s", 12.0), (1.5, 1.5), ("2.25", 2.25), (types.SimpleNamespace(total_seconds=lambda: 3.0), 3.0)])
def test_parse_offset(v, exp):
    assert gc.parse_offset(v) == pytest.approx(exp)


@pytest.mark.parametrize("bad", [None, "abc", "1m"])
def test_parse_offset_rejects_garbage(bad):
    with pytest.raises(gc.GeminiError):
        gc.parse_offset(bad)


@pytest.mark.parametrize("layout", ["steps", "outputs"])
def test_both_response_layouts_parse(layout):
    t = GeminiTranscriber(svc(FakeClient(layout=layout))).transcribe("x.wav", 10.0)
    assert len(t.words) == 16 and t.words[0].text == "a0" and t.text.startswith("a0 a1")


def test_group_runs_speaker_change_gap_and_unlabelled():
    from backend.models import Word
    w = [Word(0, 1, "a"), Word(1, 2, "b"), Word(5, 6, "c"), Word(6, 7, "d"), Word(7, 8, "e")]
    runs = gc.group_runs(w, ["s1", "s1", "s1", "s2", None], gap_s=1.5)
    assert [(s, [x.text for x in ws]) for s, ws in runs] == [("s1", ["a", "b"]), ("s1", ["c"]), ("s2", ["d"])]  # gap split; None skipped
    assert len(gc.group_runs(w, ["s1"] * 5, 1.5, skip_unlabelled=False)) == 2


# ---------- transcription ----------
def test_transcribe_full_file_words_segments_latency_meta():
    c = FakeClient()
    r = GeminiTranscriber(svc(c)).transcribe("x.wav", 10.0)
    assert r.demo is False and r.model == "gemini-3.5-transcribe" and r.latency_s >= 0
    assert [(w.text, round(w.start, 3), round(w.end, 3)) for w in r.words[:2]] == [("a0", 0.0, 0.4), ("a1", 0.5, 0.9)]
    assert r.asr_segments and all(s["avg_logprob"] is None and s["no_speech_prob"] is None for s in r.asr_segments)
    assert all(s["start"] < s["end"] for s in r.asr_segments)
    assert r.meta["asr_confidence_available"] is False and r.meta["api_attempts"] == 1 and "upload_s" in r.meta
    cfg = c.configs[0][1]["transcription_config"]["mode"]
    assert c.configs[0][0] == "gemini-3.5-transcribe" and cfg["diarization_mode"] == "speaker" and cfg["timestamp_granularities"] == ["word"]
    assert c.deleted == ["files/x"]  # uploaded audio is removed


def test_transcribe_window_offsets_to_original_timeline():
    r = GeminiTranscriber(svc(FakeClient())).transcribe_window("x.wav", 3.0, 6.0, 1, 10.0)
    got = {w.text: (round(w.start, 3), round(w.end, 3)) for w in r.words}
    for spk, a, b, txt in TRUTH:
        if 3.0 <= (a + b) / 2 < 6.0:
            assert got[txt] == (a, b)
    assert set(got) == {t for _, a, b, t in TRUTH if 3.0 <= (a + b) / 2 < 6.0}
    assert all(s["start"] >= 3.0 for s in r.asr_segments)


# ---------- diarization ----------
def test_diarize_turns_speakers_and_timestamps():
    r = GeminiDiarizer(svc(FakeClient())).diarize("x.wav", 10.0)
    assert [(t.speaker, round(t.start, 3), round(t.end, 3)) for t in r.turns] == [("spk_1", 0.0, 3.9), ("spk_2", 4.6, 8.5)]
    assert r.model == "gemini-3.5-transcribe" and r.demo is False and r.meta["derived_from"] == "word-level speaker labels"


def test_diarize_window_offsets_and_local_labels():
    r = GeminiDiarizer(svc(FakeClient())).diarize_window("x.wav", 3.0, 6.0, 1, 10.0)
    assert [t.speaker for t in r.turns] == ["spk_1", "spk_2"]
    assert r.turns[0].start == pytest.approx(3.0) and r.turns[-1].end == pytest.approx(6.0 - 0.0, abs=0.51)
    assert all(3.0 <= t.start < t.end <= 6.5 for t in r.turns)


def test_no_invented_speakers_when_model_returns_none():
    r = GeminiDiarizer(svc(FakeClient(no_speaker=True))).diarize("x.wav", 10.0)
    assert r.turns == [] and r.meta["words_without_speaker"] == 16  # pipeline then fails with "No speakers detected"


# ---------- shared call ----------
def test_one_api_call_serves_both_stages_and_latency_counted_once():
    c = FakeClient()
    s = svc(c)
    t, d = GeminiTranscriber(s, share_call=True), GeminiDiarizer(s, share_call=True)
    out = {}
    th = [threading.Thread(target=lambda: out.update(t=t.transcribe("x.wav", 10.0))),
          threading.Thread(target=lambda: out.update(d=d.diarize("x.wav", 10.0)))]
    [x.start() for x in th]; [x.join() for x in th]
    assert c.calls == 1
    assert out["t"].latency_s > 0 and out["d"].latency_s == 0.0 and out["d"].meta["shared_call"] is True
    assert out["t"].words and out["d"].turns


def test_window_calls_are_never_shared_or_cached():
    c = FakeClient()
    s = svc(c)
    t, d = GeminiTranscriber(s, share_call=True), GeminiDiarizer(s, share_call=True)
    t.transcribe_window("x.wav", 1, 5, 1, 10); t.transcribe_window("x.wav", 1, 5, 2, 10); d.diarize_window("x.wav", 1, 5, 1, 10)
    assert c.calls == 3  # a retry must create fresh evidence


def test_shared_failure_reaches_both_stages():
    c = FakeClient(fail_with=401, fail_times=9)
    s = svc(c)
    errs = []
    def run(fn):
        try: fn()
        except Exception as e: errs.append(str(e))
    t, d = GeminiTranscriber(s, share_call=True), GeminiDiarizer(s, share_call=True)
    th = [threading.Thread(target=run, args=(lambda: t.transcribe("x.wav", 10.0),)),
          threading.Thread(target=run, args=(lambda: d.diarize("x.wav", 10.0),))]
    [x.start() for x in th]; [x.join() for x in th]
    assert len(errs) == 2 and all("credentials" in e for e in errs) and c.calls == 1


# ---------- errors ----------
@pytest.mark.parametrize("code,needle", [(401, "credentials"), (403, "credentials"), (404, "not found"),
                                         (400, "unsupported"), (429, "rate limit")])
def test_error_mapping_is_clear_and_never_leaks_key(code, needle):
    with pytest.raises(gc.GeminiError) as ei:
        GeminiTranscriber(svc(FakeClient(fail_with=code, fail_times=99))).transcribe("x.wav", 10.0)
    assert needle in str(ei.value).lower() and "k-secret-123" not in str(ei.value)


def test_key_is_scrubbed_from_sdk_messages():
    e = gc.map_error(APIError(400, "bad key k-secret-123 here"), "m", "k-secret-123")
    assert "k-secret-123" not in str(e) and "***" in str(e)


def test_transient_errors_are_retried_then_succeed():
    c = FakeClient(fail_with=503, fail_times=2)
    r = GeminiTranscriber(svc(c)).transcribe("x.wav", 10.0)
    assert c.calls == 3 and r.meta["api_attempts"] == 3 and r.words


def test_transient_errors_give_up_after_max_attempts():
    c = FakeClient(fail_with=503, fail_times=99)
    with pytest.raises(gc.GeminiError, match="service error"):
        GeminiTranscriber(svc(c)).transcribe("x.wav", 10.0)
    assert c.calls == 3 and c.deleted == ["files/x"]


def test_auth_errors_are_not_retried():
    c = FakeClient(fail_with=401, fail_times=99)
    with pytest.raises(gc.GeminiError):
        GeminiTranscriber(svc(c)).transcribe("x.wav", 10.0)
    assert c.calls == 1


def test_duration_limit_error_before_any_api_call():
    c = FakeClient()
    with pytest.raises(gc.GeminiError, match="at most 30 min"):
        GeminiTranscriber(svc(c)).transcribe("x.wav", 31 * 60.0)
    assert c.calls == 0


def test_unreadable_audio_is_reported(monkeypatch):
    def boom(*a, **k): raise audio_utils.AudioError("ffmpeg failed")
    monkeypatch.setattr(audio_utils, "prepare_for_api", boom)
    with pytest.raises(gc.GeminiError, match="Unsupported or unreadable audio"):
        GeminiDiarizer(svc(FakeClient())).diarize("x.wav", 10.0)


def test_timestamps_beyond_audio_are_rejected():
    c = FakeClient()
    with pytest.raises(gc.GeminiError, match="beyond the end"):
        GeminiTranscriber(svc(c)).transcribe("x.wav", 3.0)  # the fake returns words up to 8.5 s


def test_missing_key_and_model():
    with pytest.raises(gc.GeminiError, match="GEMINI_API_KEY is missing"):
        gc.GeminiService("", "gemini-3.5-transcribe")
    with pytest.raises(gc.GeminiError, match="No Gemini model"):
        gc.GeminiService("k", "")


def test_missing_sdk_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "google", None)  # makes `from google import genai` fail
    with pytest.raises(gc.GeminiError, match="pip install"):
        gc._build_client("k")


# ---------- provider selection / settings ----------
def _env(monkeypatch, **kv):
    for k in ("GEMINI_API_KEY", "TRANSCRIPTION_PROVIDER", "DIARIZATION_PROVIDER", "TRANSCRIPTION_MODEL", "DIARIZATION_MODEL"):
        monkeypatch.delenv(k, raising=False)
    for k, v in kv.items():
        monkeypatch.setenv(k, v)


def test_settings_from_env_gemini(monkeypatch):
    _env(monkeypatch, GEMINI_API_KEY="real-key", TRANSCRIPTION_PROVIDER="gemini", DIARIZATION_PROVIDER="gemini")
    s = Settings.from_env()
    assert (s.transcription_provider, s.diarization_provider) == ("gemini", "gemini")
    assert s.gemini_api_key == "real-key" and s.transcription_model == s.diarization_model == "gemini-3.5-transcribe"


@pytest.mark.parametrize("placeholder", ["your_gemini_api_key", "your-gemini-api-key-here", ""])
def test_placeholder_key_is_no_key_and_gemini_never_falls_back_to_demo(monkeypatch, placeholder):
    _env(monkeypatch, GEMINI_API_KEY=placeholder, TRANSCRIPTION_PROVIDER="gemini", DIARIZATION_PROVIDER="gemini")
    s = Settings.from_env()
    assert s.gemini_api_key == "" and s.transcription_provider == "gemini"  # NOT silently demo
    with pytest.raises(RuntimeError, match="requires GEMINI_API_KEY"):
        get_transcriber(s)
    with pytest.raises(RuntimeError, match="requires GEMINI_API_KEY"):
        get_diarizer(s)


def test_auto_provider(monkeypatch):
    _env(monkeypatch, GEMINI_API_KEY="real-key")
    assert Settings.from_env().transcription_provider == "gemini"
    _env(monkeypatch)
    s = Settings.from_env()
    assert (s.transcription_provider, s.diarization_provider) == ("demo", "demo")  # explicit, labelled demo only


def test_openai_provider_is_rejected_clearly(tmp_path):
    s = Settings(data_dir=tmp_path, transcription_provider="openai", diarization_provider="openai")
    with pytest.raises(RuntimeError, match="OpenAI support was removed"):
        get_transcriber(s)
    with pytest.raises(RuntimeError, match="OpenAI support was removed"):
        get_diarizer(s)


def test_factories_share_one_service_and_no_openai_is_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(gc, "_build_client", lambda key: FakeClient())
    s = Settings(data_dir=tmp_path, transcription_provider="gemini", diarization_provider="gemini", gemini_api_key="k1")
    t, d = get_transcriber(s), get_diarizer(s)
    assert isinstance(t, GeminiTranscriber) and isinstance(d, GeminiDiarizer)
    assert t.service is d.service and t.share_call and d.share_call
    assert "openai" not in sys.modules


def test_not_shared_when_models_differ_or_other_provider(tmp_path):
    s = Settings(data_dir=tmp_path, transcription_provider="gemini", diarization_provider="gemini", gemini_api_key="k2",
                 diarization_model="other-model")
    assert not get_transcriber(s).share_call and not get_diarizer(s).share_call


def test_no_openai_references_in_code_paths():
    root = pathlib.Path(__file__).resolve().parent.parent
    for f in list((root / "backend").glob("*.py")) + [root / "run.py", root / "requirements.txt"]:
        src = f.read_text()
        assert not re.search(r"(?i)\bimport openai|from openai|OPENAI_API_KEY|api\.openai", src), f.name
    assert not re.search(r"(?im)^openai", (root / "requirements.txt").read_text())


# ---------- full pipeline with Gemini adapters (fake API) ----------
def test_pipeline_runs_on_gemini_adapters_with_single_call(tmp_path):
    s = Settings(data_dir=tmp_path)
    s.ensure_dirs(); db.init_db(s.db_path)
    c = FakeClient()
    service = svc(c)
    conn = db.connect(s.db_path)
    db.create_session(conn, "g1", "g.wav", audio_duration_s=10.0, audio_format="wav")
    PipelineRun(s, "g1", "g.wav", 10.0, GeminiTranscriber(service, True), GeminiDiarizer(service, True)).run()
    ses = db.get_session(conn, "g1")
    assert ses["status"] == "completed", ses["error_message"]
    assert ses["demo_mode"] == 0 and ses["transcription_model"] == "gemini-3.5-transcribe"
    assert ses["num_speakers"] == 2 and ses["num_segments"] == 2
    assert c.calls == 1  # no duplicate API call for transcription + diarization
    assert ses["diarization_latency_s"] == 0.0 and ses["cumulative_latency_s"] >= ses["transcription_latency_s"]
    conn.close()


def test_pipeline_surfaces_gemini_failure_not_demo(tmp_path):
    s = Settings(data_dir=tmp_path)
    s.ensure_dirs(); db.init_db(s.db_path)
    service = svc(FakeClient(fail_with=401, fail_times=99))
    conn = db.connect(s.db_path)
    db.create_session(conn, "g2", "g.wav", audio_duration_s=10.0)
    PipelineRun(s, "g2", "g.wav", 10.0, GeminiTranscriber(service, True), GeminiDiarizer(service, True)).run()
    ses = db.get_session(conn, "g2")
    assert ses["status"] == "failed" and "credentials" in ses["error_message"] and ses["demo_mode"] == 0
    conn.close()
