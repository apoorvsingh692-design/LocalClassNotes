"""LocalClassNotes local web server (FastAPI).

Serves the offline UI and exposes endpoints for:
- Live class recording (system audio + optional mic + auto slide capture)
- Recorded video/audio import (runs vendor/lecture-to-notes scripts)
- Ollama structured notes generation & regeneration
- Session browsing, slide image serving, and Markdown export
"""
from __future__ import annotations

import json
import re
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.categories import build_combined_category_notes, cluster_sessions
from app.live_capture import LiveSessionRecorder
from app.notes_generator import generate_notes, list_ollama_models
from app.pipeline import load_session_data, process_session

ROOT_DIR = Path(__file__).resolve().parent.parent
SESSIONS_DIR = ROOT_DIR / "sessions"
STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}

app = FastAPI(title="LocalClassNotes", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def same_origin_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD") and origin and origin != f"http://{request.headers.get('host')}":
        return JSONResponse({"detail": "Cross-origin request blocked"}, status_code=403)
    return await call_next(request)


class _State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.recorder: LiveSessionRecorder | None = None
        self.active_session_id: str | None = None
        self.active_options: dict[str, Any] = {}
        self.job_running = False
        self.job_session_id: str | None = None
        self.job_logs: list[str] = []
        self.job_error: str | None = None

    def append_log(self, line: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self.lock:
            self.job_logs.append(f"[{ts}] {line}")
            if len(self.job_logs) > 400:
                self.job_logs = self.job_logs[-400:]


state = _State()


def _safe_id(raw: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw.strip()).strip("-").lower()
    return slug[:48] or "class"


def _make_session_dir(title: str) -> tuple[str, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sid = f"{stamp}_{_safe_id(title)}"
    sdir = SESSIONS_DIR / sid
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "slides").mkdir(exist_ok=True)
    return sid, sdir


def _run_bg_process(
    sid: str,
    sdir: Path,
    media_path: Path | None,
    is_video: bool,
    title: str,
    lang: str,
    whisper_model: str,
    ollama_model: str | None,
    slide_interval: int,
    preset_category: str = "",
    auto_filter: bool = True,
) -> None:
    with state.lock:
        state.job_running = True
        state.job_session_id = sid
        state.job_logs = []
        state.job_error = None
    try:
        process_session(
            session_dir=sdir,
            media_path=media_path,
            is_video=is_video,
            title=title,
            lang=lang,
            whisper_model=whisper_model,
            ollama_model=ollama_model,
            slide_interval=slide_interval,
            preset_category=preset_category,
            auto_filter=auto_filter,
            log=state.append_log,
        )
    except Exception as exc:
        with state.lock:
            state.job_error = str(exc)
        state.append_log(f"ERROR: {exc}")
        meta_path = sdir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        meta["status"] = "error"
        meta["error"] = str(exc)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    finally:
        with state.lock:
            state.job_running = False


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    ollama_models = list_ollama_models()
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    return {
        "ok": True,
        "root_dir": str(ROOT_DIR),
        "ffmpeg": ffmpeg_ok,
        "ollama_online": len(ollama_models) > 0,
        "ollama_models": ollama_models,
        "whisper_models": ["tiny", "base", "small", "medium", "large-v3"],
    }


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    with state.lock:
        rec = state.recorder
        rec_status = rec.status() if rec else {"running": False, "elapsed_sec": 0, "slide_count": 0, "slides": []}
        return {
            "recording": rec_status,
            "active_session_id": state.active_session_id,
            "job": {
                "running": state.job_running,
                "session_id": state.job_session_id,
                "logs": list(state.job_logs[-120:]),
                "error": state.job_error,
            },
        }


class StartLiveRequest(BaseModel):
    title: str = "Live Class"
    capture_mic: bool = False
    slide_interval: float = 4.0
    hash_threshold: int = 8
    lang: str = "en"
    whisper_model: str = "small"
    ollama_model: str | None = None
    category: str = ""
    auto_filter: bool = True


@app.post("/api/live/start")
def live_start(req: StartLiveRequest) -> dict[str, Any]:
    with state.lock:
        if state.recorder and state.recorder.running:
            raise HTTPException(status_code=409, detail="A live class recording is already running.")
        if state.job_running:
            raise HTTPException(status_code=409, detail="Another session is currently processing.")

    sid, sdir = _make_session_dir(req.title)
    meta = {
        "title": req.title.strip() or "Live Class",
        "source": "live",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "recording",
        "lang": req.lang,
        "whisper_model": req.whisper_model,
        "ollama_model": req.ollama_model,
    }
    (sdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rec = LiveSessionRecorder(
        session_dir=sdir,
        capture_mic=req.capture_mic,
        slide_interval_s=req.slide_interval,
        hash_threshold=req.hash_threshold,
    )
    rec.start()
    with state.lock:
        state.recorder = rec
        state.active_session_id = sid
        state.active_options = req.model_dump()
    return {"session_id": sid, "status": rec.status()}


@app.post("/api/live/stop")
def live_stop() -> dict[str, Any]:
    with state.lock:
        rec = state.recorder
        sid = state.active_session_id
        opts = dict(state.active_options)
        if not rec or not sid:
            raise HTTPException(status_code=400, detail="No active recording to stop.")
        state.recorder = None

    final_status = rec.stop()
    sdir = SESSIONS_DIR / sid
    t = threading.Thread(
        target=_run_bg_process,
        kwargs={
            "sid": sid,
            "sdir": sdir,
            "media_path": sdir / "audio.wav",
            "is_video": False,
            "title": opts.get("title", "Live Class"),
            "lang": opts.get("lang", "en"),
            "whisper_model": opts.get("whisper_model", "small"),
            "ollama_model": opts.get("ollama_model"),
            "slide_interval": int(opts.get("slide_interval", 4)),
            "preset_category": opts.get("category", ""),
            "auto_filter": bool(opts.get("auto_filter", True)),
        },
        daemon=True,
    )
    t.start()
    return {"session_id": sid, "recording": final_status, "processing_started": True}


@app.post("/api/import")
async def import_media(
    file: UploadFile = File(...),
    title: str = Form("Imported Lecture"),
    lang: str = Form("en"),
    whisper_model: str = Form("small"),
    ollama_model: str = Form(""),
    slide_interval: int = Form(5),
    category: str = Form(""),
    auto_filter: bool = Form(True),
) -> dict[str, Any]:
    with state.lock:
        if state.recorder:
            raise HTTPException(status_code=409, detail="Stop the live recording first.")
        if state.job_running:
            raise HTTPException(status_code=409, detail="Another session is currently processing.")

    clean_title = title.strip() or Path(file.filename or "lecture").stem
    sid, sdir = _make_session_dir(clean_title)
    ext = Path(file.filename or "recording.mp4").suffix.lower() or ".mp4"
    dest = sdir / f"source{ext}"

    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            out.write(chunk)

    is_video = ext in VIDEO_EXTS
    meta = {
        "title": clean_title,
        "source": "import",
        "original_filename": file.filename,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "processing",
        "lang": lang,
        "whisper_model": whisper_model,
        "ollama_model": ollama_model or None,
    }
    (sdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    t = threading.Thread(
        target=_run_bg_process,
        kwargs={
            "sid": sid,
            "sdir": sdir,
            "media_path": dest,
            "is_video": is_video,
            "title": clean_title,
            "lang": lang,
            "whisper_model": whisper_model,
            "ollama_model": ollama_model or None,
            "slide_interval": slide_interval,
            "preset_category": category,
            "auto_filter": auto_filter,
        },
        daemon=True,
    )
    t.start()
    return {"session_id": sid, "processing_started": True}


@app.get("/api/sessions")
def list_sessions() -> list[dict[str, Any]]:
    items = []
    for p in sorted(SESSIONS_DIR.iterdir(), reverse=True):
        if not p.is_dir() or p.name.startswith("_"):
            continue
        meta_path = p / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"title": p.name}
        items.append({"id": p.name, "meta": meta})
    return items


@app.get("/api/categories")
def get_categories() -> list[dict[str, Any]]:
    return cluster_sessions(SESSIONS_DIR)


@app.get("/api/categories/{slug}/notes")
def get_combined_notes(slug: str) -> dict[str, Any]:
    res = build_combined_category_notes(SESSIONS_DIR, slug)
    if res is None:
        raise HTTPException(status_code=404, detail="Category not found")
    return res


@app.get("/api/categories/{slug}/notes.md", response_class=PlainTextResponse)
def download_combined_notes(slug: str) -> PlainTextResponse:
    res = build_combined_category_notes(SESSIONS_DIR, slug)
    if res is None:
        raise HTTPException(status_code=404, detail="Category not found")
    return PlainTextResponse(
        content=res["notes"],
        headers={"Content-Disposition": f'attachment; filename="{slug}_combined_notes.md"'},
    )


@app.get("/api/sessions/{sid}")
def get_session(sid: str) -> dict[str, Any]:
    sdir = (SESSIONS_DIR / sid).resolve()
    if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
        raise HTTPException(status_code=404, detail="Session not found")
    return load_session_data(sdir)


@app.get("/api/sessions/{sid}/slides/{filename}")
def get_slide_image(sid: str, filename: str) -> FileResponse:
    sdir = (SESSIONS_DIR / sid / "slides").resolve()
    target = (sdir / filename).resolve()
    if sdir not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Slide not found")
    return FileResponse(str(target))


@app.post("/api/sessions/{sid}/process")
def reprocess_session(sid: str) -> dict[str, Any]:
    sdir = (SESSIONS_DIR / sid).resolve()
    if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
        raise HTTPException(status_code=404, detail="Session not found")
    media = next((p for p in [sdir / "audio.wav", *sdir.glob("source.*")] if p.is_file()), None)
    if media is None:
        raise HTTPException(status_code=400, detail="No recording saved for this class.")
    meta_path = sdir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    with state.lock:
        if state.job_running or state.recorder:
            raise HTTPException(status_code=409, detail="Busy recording or processing.")
        state.job_running = True
    threading.Thread(
        target=_run_bg_process,
        kwargs={
            "sid": sdir.name, "sdir": sdir, "media_path": media,
            "is_video": media.suffix.lower() in VIDEO_EXTS,
            "title": meta.get("title", sid), "lang": meta.get("lang", "en"),
            "whisper_model": meta.get("whisper_model", "small"),
            "ollama_model": None, "slide_interval": 5,
            "preset_category": meta.get("category", ""), "auto_filter": False,
        },
        daemon=True,
    ).start()
    return {"session_id": sid}


class RegenNotesRequest(BaseModel):
    ollama_model: str | None = None
    extra_instructions: str = ""


@app.post("/api/sessions/{sid}/regenerate-notes")
def regenerate_notes(sid: str, req: RegenNotesRequest) -> dict[str, Any]:
    sdir = (SESSIONS_DIR / sid).resolve()
    if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
        raise HTTPException(status_code=404, detail="Session not found")
    data = load_session_data(sdir)
    title = data["meta"].get("title", sid)
    res = generate_notes(
        title=title,
        transcript=data["transcript"],
        slides=data["slides"],
        model=req.ollama_model,
        extra_instructions=req.extra_instructions,
    )
    (sdir / "notes.md").write_text(res["markdown"], encoding="utf-8")
    return res


@app.get("/api/sessions/{sid}/notes.md", response_class=PlainTextResponse)
def download_notes(sid: str) -> PlainTextResponse:
    sdir = (SESSIONS_DIR / sid).resolve()
    target = (sdir / "notes.md").resolve()
    if SESSIONS_DIR.resolve() not in sdir.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Notes not found")
    return PlainTextResponse(
        content=target.read_text(encoding="utf-8"),
        headers={"Content-Disposition": f'attachment; filename="{sid}_notes.md"'},
    )


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str) -> dict[str, Any]:
    sdir = (SESSIONS_DIR / sid).resolve()
    if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
        raise HTTPException(status_code=404, detail="Session not found")
    with state.lock:
        if (state.job_running and state.job_session_id == sdir.name) or (state.recorder and state.active_session_id == sdir.name):
            raise HTTPException(status_code=409, detail="This class is still in use.")
    shutil.rmtree(sdir)
    return {"deleted": sid}
