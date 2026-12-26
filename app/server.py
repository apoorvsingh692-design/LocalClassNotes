"""LocalClassNotes local web server (FastAPI)."""
from __future__ import annotations

import json
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.categories import build_combined_category_notes, cluster_sessions, slugify_category
from app.live_capture import LiveSessionRecorder, list_monitors
from app.notes_generator import (
    generate_notes,
    generate_notes_hierarchical,
    list_ollama_models,
    notes_to_anki_tsv,
)
from app.pipeline import load_session_data, process_session
from app.settings import (
    ROOT_DIR,
    SESSIONS_DIR,
    TRASH_DIR,
    load_settings,
    pin_env_caches,
    save_settings,
)

pin_env_caches()
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
TRASH_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = Path(__file__).resolve().parent / "static"

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}

app = FastAPI(title="LocalClassNotes", version="0.2.0")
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
        self.job_discarded: str | None = None
        self.job_cancel = threading.Event()
        self.job_thread: threading.Thread | None = None

    def append_log(self, line: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self.lock:
            self.job_logs.append(f"[{ts}] {line}")
            if len(self.job_logs) > 400:
                self.job_logs = self.job_logs[-400:]

    def persist_job(self, sid: str | None) -> None:
        if not sid:
            return
        sdir = SESSIONS_DIR / sid
        if not sdir.is_dir():
            return
        with self.lock:
            payload = {
                "running": self.job_running,
                "session_id": self.job_session_id,
                "error": self.job_error,
                "discarded": self.job_discarded,
                "logs": list(self.job_logs[-80:]),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
        try:
            (sdir / "job.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass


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
        state.job_discarded = None
        state.job_cancel.clear()
    state.persist_job(sid)

    def log(line: str) -> None:
        state.append_log(line)
        state.persist_job(sid)
        if state.job_cancel.is_set():
            raise RuntimeError("Job cancelled by user")

    try:
        res = process_session(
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
            log=log,
        )
        if isinstance(res, dict) and res.get("discarded"):
            with state.lock:
                state.job_session_id = None
                state.job_discarded = res.get("reason") or "Not a class or meeting."
    except Exception as exc:
        with state.lock:
            state.job_error = str(exc)
        state.append_log(f"ERROR: {exc}")
        meta_path = sdir / "meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
            meta["status"] = "error" if "cancel" not in str(exc).lower() else "cancelled"
            meta["error"] = str(exc)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    finally:
        with state.lock:
            state.job_running = False
        state.persist_job(sid)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    ollama_models = list_ollama_models()
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    settings = load_settings()
    monitors = list_monitors()
    checks = {
        "ffmpeg": ffmpeg_ok,
        "ollama_online": len(ollama_models) > 0,
        "ollama_models": ollama_models,
        "sessions_dir": str(SESSIONS_DIR),
        "root_dir": str(ROOT_DIR),
        "monitors": monitors,
        "settings": settings,
        "whisper_models": ["tiny", "base", "small", "medium", "large-v3"],
        "platform_audio": "Windows WASAPI (PyAudioWPatch)",
    }
    missing = []
    if not ffmpeg_ok:
        missing.append("ffmpeg not found on PATH (needed for video import slide extraction)")
    if not ollama_models:
        missing.append("Ollama offline or no models — install Ollama and run: ollama pull qwen2.5:7b")
    return {"ok": True, "missing": missing, **checks}


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    return load_settings()


class SettingsUpdate(BaseModel):
    monitor_index: int | None = None
    capture_region: dict[str, int] | None = None
    slide_interval_s: float | None = None
    whisper_model: str | None = None
    lang: str | None = None
    ollama_model: str | None = None
    capture_mic: bool | None = None
    auto_filter: bool | None = None
    slide_preset: str | None = None


@app.post("/api/settings")
def update_settings(req: SettingsUpdate) -> dict[str, Any]:
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    # allow explicitly clearing region with empty dict -> None
    if "capture_region" in req.model_dump(exclude_unset=True):
        updates["capture_region"] = req.capture_region
    return save_settings(updates)


@app.get("/api/monitors")
def monitors() -> list[dict[str, Any]]:
    return list_monitors()


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    with state.lock:
        rec = state.recorder
        rec_status = (
            rec.status()
            if rec
            else {"running": False, "paused": False, "elapsed_sec": 0, "slide_count": 0, "slides": []}
        )
        return {
            "recording": rec_status,
            "active_session_id": state.active_session_id,
            "job": {
                "running": state.job_running,
                "session_id": state.job_session_id,
                "logs": list(state.job_logs[-120:]),
                "error": state.job_error,
                "discarded": state.job_discarded,
            },
        }


class StartLiveRequest(BaseModel):
    title: str = "Live Class"
    capture_mic: bool = False
    slide_interval: float = 2.0
    hash_threshold: int = 8
    lang: str = "en"
    whisper_model: str = "small"
    ollama_model: str | None = None
    category: str = ""
    auto_filter: bool = True
    monitor_index: int | None = None
    capture_region: dict[str, int] | None = None
    slide_preset: str = "auto"


@app.post("/api/live/start")
def live_start(req: StartLiveRequest) -> dict[str, Any]:
    with state.lock:
        if state.recorder and state.recorder.running:
            raise HTTPException(status_code=409, detail="A live class recording is already running.")
        if state.job_running:
            raise HTTPException(status_code=409, detail="Another session is currently processing.")

    settings = load_settings()
    mon = req.monitor_index if req.monitor_index is not None else int(settings.get("monitor_index") or 1)
    region = req.capture_region if req.capture_region is not None else settings.get("capture_region")
    preset = req.slide_preset or settings.get("slide_preset") or "auto"

    sid, sdir = _make_session_dir(req.title)
    meta = {
        "title": req.title.strip() or "Live Class",
        "source": "live",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "recording",
        "lang": req.lang,
        "whisper_model": req.whisper_model,
        "ollama_model": req.ollama_model,
        "monitor_index": mon,
        "slide_preset": preset,
    }
    (sdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rec = LiveSessionRecorder(
        session_dir=sdir,
        capture_mic=req.capture_mic,
        slide_interval_s=req.slide_interval,
        hash_threshold=req.hash_threshold,
        monitor_index=mon,
        capture_region=region if isinstance(region, dict) else None,
        slide_preset=preset,
    )
    rec.start()
    with state.lock:
        state.recorder = rec
        state.active_session_id = sid
        state.active_options = req.model_dump()
    return {"session_id": sid, "status": rec.status()}


@app.post("/api/live/pause")
def live_pause() -> dict[str, Any]:
    with state.lock:
        rec = state.recorder
    if not rec or not rec.running:
        raise HTTPException(status_code=400, detail="No active recording.")
    return rec.pause()


@app.post("/api/live/resume")
def live_resume() -> dict[str, Any]:
    with state.lock:
        rec = state.recorder
    if not rec or not rec.running:
        raise HTTPException(status_code=400, detail="No active recording.")
    return rec.resume()


@app.post("/api/live/snapshot")
def live_snapshot() -> dict[str, Any]:
    with state.lock:
        rec = state.recorder
        sid = state.active_session_id
    if not rec or not rec.running:
        raise HTTPException(status_code=400, detail="No active recording.")
    st = rec.snapshot()
    return {"session_id": sid, "status": st}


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
    with state.lock:
        state.job_thread = t
    t.start()
    return {"session_id": sid, "recording": final_status, "processing_started": True}


@app.post("/api/live/discard")
def live_discard() -> dict[str, Any]:
    """Stop recording and move session to trash without processing."""
    with state.lock:
        rec = state.recorder
        sid = state.active_session_id
        if not rec or not sid:
            raise HTTPException(status_code=400, detail="No active recording.")
        state.recorder = None
        state.active_session_id = None
    rec.stop()
    sdir = SESSIONS_DIR / sid
    TRASH_DIR.mkdir(parents=True, exist_ok=True)
    dest = TRASH_DIR / f"{sid}__discarded"
    try:
        if sdir.exists():
            shutil.move(str(sdir), str(dest))
    except Exception as exc:
        shutil.rmtree(sdir, ignore_errors=True)
        return {"discarded": sid, "warning": str(exc)}
    return {"discarded": sid, "trash": str(dest)}


@app.post("/api/job/cancel")
def job_cancel() -> dict[str, Any]:
    with state.lock:
        if not state.job_running:
            raise HTTPException(status_code=400, detail="No job running.")
        state.job_cancel.set()
        sid = state.job_session_id
    state.append_log("Cancel requested…")
    return {"cancel_requested": True, "session_id": sid}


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
        if state.job_running:
            raise HTTPException(status_code=409, detail="Another session is currently processing.")

    clean_title = title.strip() or Path(file.filename or "lecture").stem
    sid, sdir = _make_session_dir(clean_title)
    ext = Path(file.filename or "recording.mp4").suffix.lower() or ".mp4"
    if len(ext) > 8:
        ext = ".mp4"
    dest = sdir / f"source{ext}"

    max_bytes = 4 * 1024 * 1024 * 1024  # 4GB
    written = 0
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                out.close()
                shutil.rmtree(sdir, ignore_errors=True)
                raise HTTPException(status_code=413, detail="File too large (max 4GB).")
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
    with state.lock:
        state.job_thread = t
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


@app.get("/api/search")
def search_sessions(q: str = "") -> list[dict[str, Any]]:
    qn = (q or "").strip().lower()
    if not qn:
        return []
    hits: list[dict[str, Any]] = []
    for p in sorted(SESSIONS_DIR.iterdir(), reverse=True):
        if not p.is_dir() or p.name.startswith("_"):
            continue
        meta_path = p / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"title": p.name}
        title = str(meta.get("title") or p.name)
        notes = (p / "notes.md").read_text(encoding="utf-8") if (p / "notes.md").exists() else ""
        tr = ""
        if (p / "transcript.json").exists():
            try:
                segs = json.loads((p / "transcript.json").read_text(encoding="utf-8"))
                tr = " ".join((s.get("text") or "") for s in segs[:200])
            except Exception:
                pass
        blob = f"{title}\n{notes[:8000]}\n{tr[:4000]}".lower()
        if qn in blob:
            # snippet
            idx = blob.find(qn)
            start = max(0, idx - 40)
            snippet = blob[start : start + 120].replace("\n", " ")
            hits.append({"id": p.name, "meta": meta, "snippet": snippet})
        if len(hits) >= 40:
            break
    return hits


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


@app.get("/api/sessions/{sid}/audio")
def get_audio(sid: str) -> FileResponse:
    sdir = (SESSIONS_DIR / sid).resolve()
    if SESSIONS_DIR.resolve() not in sdir.parents:
        raise HTTPException(status_code=404, detail="Session not found")
    media = next((p for p in [sdir / "audio.wav", *sdir.glob("source.*")] if p.is_file()), None)
    if media is None:
        raise HTTPException(status_code=404, detail="No recording saved")
    return FileResponse(str(media))


@app.get("/api/sessions/{sid}/slides/{filename:path}")
def get_slide_image(sid: str, filename: str) -> FileResponse:
    sdir = (SESSIONS_DIR / sid / "slides").resolve()
    target = (sdir / filename).resolve()
    if sdir not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Slide not found")
    return FileResponse(str(target))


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
    res = generate_notes_hierarchical(
        title=title,
        transcript=data["transcript"],
        slides=data["slides"],
        model=req.ollama_model,
        extra_instructions=req.extra_instructions,
        slides_dir=sdir / "slides",
    )
    (sdir / "notes.md").write_text(res["markdown"], encoding="utf-8")
    meta_path = sdir / "meta.json"
    meta = data["meta"]
    meta["notes_ok"] = res.get("ok", False)
    meta["ollama_model"] = res.get("model")
    suggested = (res.get("suggested_title") or "").strip()
    if suggested and res.get("ok"):
        meta["title"] = suggested
    meta["graph_log"] = res.get("graph_log", [])
    meta["arithmetic_fixes"] = res.get("arithmetic_fixes", [])
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    cat = (meta.get("category") or "").strip()
    if cat:
        build_combined_category_notes(SESSIONS_DIR, slugify_category(cat))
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


@app.get("/api/sessions/{sid}/anki.tsv", response_class=PlainTextResponse)
def download_anki(sid: str) -> PlainTextResponse:
    sdir = (SESSIONS_DIR / sid).resolve()
    target = (sdir / "notes.md").resolve()
    if SESSIONS_DIR.resolve() not in sdir.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Notes not found")
    tsv = notes_to_anki_tsv(target.read_text(encoding="utf-8"))
    return PlainTextResponse(
        content=tsv,
        media_type="text/tab-separated-values",
        headers={"Content-Disposition": f'attachment; filename="{sid}_anki.tsv"'},
    )


@app.post("/api/sessions/{sid}/notes")
def save_notes(sid: str, body: dict[str, Any]) -> dict[str, Any]:
    """Allow in-app note edits."""
    sdir = (SESSIONS_DIR / sid).resolve()
    if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
        raise HTTPException(status_code=404, detail="Session not found")
    md = body.get("markdown")
    if not isinstance(md, str):
        raise HTTPException(status_code=400, detail="markdown string required")
    (sdir / "notes.md").write_text(md, encoding="utf-8")
    meta_path = sdir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cat = (meta.get("category") or "").strip()
        if cat:
            build_combined_category_notes(SESSIONS_DIR, slugify_category(cat))
    return {"ok": True}


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str) -> dict[str, Any]:
    sdir = (SESSIONS_DIR / sid).resolve()
    if not sdir.is_dir() or SESSIONS_DIR.resolve() not in sdir.parents:
        raise HTTPException(status_code=404, detail="Session not found")
    TRASH_DIR.mkdir(parents=True, exist_ok=True)
    dest = TRASH_DIR / f"{sid}__{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    try:
        shutil.move(str(sdir), str(dest))
        return {"deleted": sid, "trash": str(dest)}
    except Exception:
        shutil.rmtree(sdir)
        return {"deleted": sid}


@app.get("/api/trash")
def list_trash() -> list[dict[str, Any]]:
    TRASH_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for p in sorted(TRASH_DIR.iterdir(), reverse=True):
        if not p.is_dir():
            continue
        reason = ""
        rp = p / "discard_reason.txt"
        if rp.exists():
            reason = rp.read_text(encoding="utf-8").strip()
        items.append({"id": p.name, "reason": reason})
    return items


@app.post("/api/trash/{tid}/restore")
def restore_trash(tid: str) -> dict[str, Any]:
    src = (TRASH_DIR / tid).resolve()
    if not src.is_dir() or TRASH_DIR.resolve() not in src.parents:
        raise HTTPException(status_code=404, detail="Trash item not found")
    # strip __suffix for session id when possible
    base = tid.split("__")[0]
    dest = SESSIONS_DIR / base
    if dest.exists():
        dest = SESSIONS_DIR / f"{base}_restored_{datetime.now().strftime('%H%M%S')}"
    shutil.move(str(src), str(dest))
    return {"restored": dest.name}
