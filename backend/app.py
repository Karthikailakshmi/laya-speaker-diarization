"""FastAPI application: upload, processing status, results API, exports and the static frontend."""
from __future__ import annotations

import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import audio_utils, database as db, reports
from .diarization import get_diarizer
from .metrics import RTF_EXPLANATION
from .models import ROOT, Settings
from .pipeline import PipelineRun
from .transcription import get_transcriber

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("laya.app")


def _session_json(row) -> dict:
    d = dict(row)
    d["warnings"] = json.loads(d.pop("warnings_json") or "[]")
    d["config"] = json.loads(d.pop("config_json") or "{}")
    d.pop("stored_path", None)
    return d


def _hist(values, edges, key):
    n = len(edges) - 1
    out = {k: [0] * n for k in reports.DECISION_ORDER}
    for dec, v in values:
        i = min(n - 1, max(0, int((v - edges[0]) / (edges[-1] - edges[0]) * n)))
        out[dec][i] += 1
    return out


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.ensure_dirs()
    db.init_db(settings.db_path)
    app = FastAPI(title="LAYA Speaker Diarization & Decision Intelligence")
    pool = ThreadPoolExecutor(max_workers=2)

    def preload():  # load local models at startup so the first upload does not pay for it
        for provider, names, factory in (
                (settings.transcription_provider, ("local", "faster-whisper"), get_transcriber),
                (settings.diarization_provider, ("local", "pyannote"), get_diarizer)):
            if provider in names:
                try:
                    factory(settings)
                    log.info("Local model ready (%s)", provider)
                except Exception as exc:  # the session reports the same error when a file is uploaded
                    log.warning("Could not preload local model: %s", exc)

    pool.submit(preload)

    def get_conn():
        conn = db.connect(settings.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def need_session(conn, sid):
        row = db.get_session(conn, sid)
        if row is None:
            raise HTTPException(404, "Session not found")
        return row

    @app.get("/api/config")
    def config():
        local_asr = settings.transcription_provider in ("local", "faster-whisper")
        return {"transcription": {"provider": settings.transcription_provider, "model":
                                  f"faster-whisper ({settings.whisper_model})" if local_asr else settings.transcription_model
                                  if settings.transcription_provider != "demo" else "demo-synthetic"},
                "diarization": {"provider": settings.diarization_provider, "model": settings.diarization_model
                                if settings.diarization_provider == "gemini" else
                                settings.pyannote_model if settings.diarization_provider in ("pyannote", "local") else "demo-synthetic"},
                "demo_mode": "demo" in (settings.transcription_provider, settings.diarization_provider),
                "laya": settings.laya.to_dict(), "max_upload_mb": settings.max_upload_mb,
                "extensions": sorted(audio_utils.ALLOWED_EXT), "rtf_explanation": RTF_EXPLANATION}

    def _job(session_id: str, path: Path, duration: float):
        conn = db.connect(settings.db_path)
        try:
            tr, dg = get_transcriber(settings), get_diarizer(settings)
            PipelineRun(settings, session_id, path, duration, tr, dg).run()
        except Exception as exc:
            log.exception("Could not start pipeline")
            db.update_session(conn, session_id, status="failed", stage="Failed",
                              error_message=f"Provider setup error: {exc}", completed_at=db.now_iso())
        finally:
            conn.close()

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...), conn=Depends(get_conn)):
        name = audio_utils.clean_filename(file.filename)
        ext = Path(name).suffix.lower()
        if ext not in audio_utils.ALLOWED_EXT:
            raise HTTPException(415, f"Unsupported extension '{ext}'. Allowed: {', '.join(sorted(audio_utils.ALLOWED_EXT))}")
        ctype = (file.content_type or "").lower().split(";")[0]
        if ctype not in audio_utils.ALLOWED_MIME and not ctype.startswith("audio/"):
            raise HTTPException(415, f"Unsupported MIME type '{ctype}'.")
        stored = settings.upload_dir / f"{uuid.uuid4().hex}{ext}"  # user-supplied name is never used on disk
        size, limit = 0, settings.max_upload_mb * 1024 * 1024
        try:
            with open(stored, "wb") as out:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"File exceeds the {settings.max_upload_mb} MB limit.")
                    out.write(chunk)
            if size == 0:
                raise HTTPException(400, "File is empty.")
            try:
                info = audio_utils.probe_and_validate(stored)
            except audio_utils.AudioError as exc:
                raise HTTPException(422, str(exc))
        except Exception:
            stored.unlink(missing_ok=True)
            raise
        sid = uuid.uuid4().hex[:12]
        try:
            db.create_session(conn, sid, name, stored_path=str(stored), audio_format=info["format"], file_size_bytes=size,
                              audio_duration_s=info["duration_s"], status="queued", stage="Queued")
        except Exception as exc:
            stored.unlink(missing_ok=True)
            log.exception("DB failure")
            raise HTTPException(500, f"Database error: {exc}")
        pool.submit(_job, sid, stored, info["duration_s"])
        return {"session_id": sid, "filename": name, "size_bytes": size, "duration_s": info["duration_s"], "format": info["format"]}

    @app.get("/api/sessions")
    def sessions(conn=Depends(get_conn)):
        return [_session_json(r) for r in db.list_sessions(conn)]

    @app.get("/api/sessions/{sid}")
    def session(sid: str, conn=Depends(get_conn)):
        out = _session_json(need_session(conn, sid))
        out["speakers"] = [dict(s) for s in db.get_speakers(conn, sid)]
        return out

    @app.delete("/api/sessions/{sid}")
    def delete(sid: str, conn=Depends(get_conn)):
        row = need_session(conn, sid)
        db.delete_session(conn, sid)
        if row["stored_path"]:
            Path(row["stored_path"]).unlink(missing_ok=True)
        return {"deleted": sid}

    @app.get("/api/sessions/{sid}/segments")
    def segments(sid: str, conn=Depends(get_conn)):
        need_session(conn, sid)
        return reports.load_segment_views(conn, sid)

    @app.get("/api/sessions/{sid}/analytics")
    def analytics(sid: str, conn=Depends(get_conn)):
        need_session(conn, sid)
        rep = reports.build_report(conn, sid)
        cur = [(v["current"]["decision"], v["current"]) for v in rep["segments"] if v["current"]]
        conf = [(d, c["confidence"]) for d, c in cur if c["confidence"] is not None]
        score = [(d, c["evidence_score"]) for d, c in cur]
        means = {}
        for k in reports.DECISION_ORDER:
            cs = [c for d, c in cur if d == k]
            confs = [c["confidence"] for c in cs if c["confidence"] is not None]
            means[k] = {"n": len(cs), "confidence": sum(confs) / len(confs) if confs else None,
                        "score": sum(c["evidence_score"] for c in cs) / len(cs) if cs else None}
        return {"distribution": rep["distribution"], "speakers": rep["speakers"], "overall": rep["overall"], "means": means,
                "confidence_hist": {"bins": [f"{i / 10:.1f}-{(i + 1) / 10:.1f}" for i in range(10)],
                                    **_hist(conf, [0.0, 1.0], "c")},
                "score_hist": {"bins": [f"{i}-{i + 1}" for i in range(1, 10)], **_hist(score, [1.0, 10.0], "s")},
                "confidence_unavailable": sum(1 for _, c in cur if c["confidence"] is None)}

    @app.get("/api/sessions/{sid}/report")
    def report(sid: str, conn=Depends(get_conn)):
        need_session(conn, sid)
        return reports.build_report(conn, sid)

    @app.get("/api/sessions/{sid}/export/{fmt}")
    def export(sid: str, fmt: str, conn=Depends(get_conn)):
        if fmt not in reports.EXPORTS:
            raise HTTPException(404, "Unknown export format")
        if need_session(conn, sid)["status"] != "completed":
            raise HTTPException(409, "Session is not completed; there is nothing to export yet.")
        try:
            path = reports.export(conn, sid, fmt, settings.report_dir)
        except Exception as exc:
            log.exception("Export failed")
            raise HTTPException(500, f"Export failed: {exc}")
        return FileResponse(path, media_type=reports.EXPORTS[fmt], filename=path.name)

    app.mount("/", StaticFiles(directory=str(ROOT / "frontend"), html=True), name="frontend")
    return app


app = create_app()
