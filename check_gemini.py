"""Diagnose Gemini access:  python check_gemini.py   (reads GEMINI_API_KEY and TRANSCRIPTION_MODEL from .env).
Makes ONE tiny real API call (2 s of silence, so almost no cost). Never prints the API key."""
import io, os, sys, wave

from backend.models import Settings  # loads .env


def main() -> int:
    s = Settings.from_env()
    if not s.gemini_api_key:
        print("GEMINI_API_KEY is missing or still the placeholder in .env"); return 1
    try:
        import google.genai as genai
        from importlib.metadata import version
    except ImportError:
        print("google-genai is not installed: pip install -r requirements.txt"); return 1
    print("google-genai SDK version:", version("google-genai"), "(need >= 2.5.0)")
    client = genai.Client(api_key=s.gemini_api_key)
    model = s.transcription_model
    print("Configured model:", model)
    try:
        names = [m.name for m in client.models.list()]
        hits = [n for n in names if "transcribe" in n.lower()]
        print("Models visible to this key that contain 'transcribe':", hits or "NONE")
        print("Total models visible:", len(names))
    except Exception as exc:
        print("models.list failed:", getattr(exc, "code", ""), str(exc)[:300])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\x00\x00" * 32000)
    path = "_check_silence.wav"
    open(path, "wb").write(buf.getvalue())
    up = None
    try:
        up = client.files.upload(file=path, config={"mime_type": "audio/wav"})
        print("Files API upload: OK")
        it = client.interactions.create(
            model=model, input=[{"type": "audio", "uri": up.uri, "mime_type": "audio/wav"}],
            generation_config={"transcription_config": {"mode": {"type": "verbatim", "diarization_mode": "speaker",
                                                                 "timestamp_granularities": ["word"]}}})
        print("Interactions call: OK. output_text =", repr(getattr(it, "output_text", None)))
        return 0
    except Exception as exc:
        print("FAILED:", type(exc).__name__, "code =", getattr(exc, "code", None))
        print("Google said:", str(getattr(exc, "message", None) or exc)[:600])
        return 2
    finally:
        try:
            if up: client.files.delete(name=up.name)
        except Exception:
            pass
        try: os.remove(path)
        except OSError: pass


if __name__ == "__main__":
    sys.exit(main())
