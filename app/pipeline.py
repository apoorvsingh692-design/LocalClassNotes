"""Orchestrates reused vendor/lecture-to-notes scripts + RapidOCR + Ollama notes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from app.categories import build_combined_category_notes, classify_category, is_class_or_meeting
from app.notes_generator import fmt_ts, generate_notes, generate_notes_hierarchical, generate_notes_vlm, unload_ollama_models, generate_notes_hierarchical
from app.slide_selector import filter_extracted_slides_dir

ROOT_DIR = Path(__file__).resolve().parent.parent
VENDOR_SCRIPTS = ROOT_DIR / "vendor" / "lecture-to-notes" / "scripts"
CACHE_DIR = ROOT_DIR / ".cache"


def _d_drive_env() -> dict[str, str]:
    """Ensure every subprocess writes caches and temp files on D: drive."""
    env = os.environ.copy()
    (CACHE_DIR / "tmp").mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "huggingface").mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / "pip").mkdir(parents=True, exist_ok=True)
    env["TMP"] = str(CACHE_DIR / "tmp")
    env["TEMP"] = str(CACHE_DIR / "tmp")
    env["HF_HOME"] = str(CACHE_DIR / "huggingface")
    env["HUGGINGFACE_HUB_CACHE"] = str(CACHE_DIR / "huggingface" / "hub")
    env["TORCH_HOME"] = str(CACHE_DIR / "torch")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # Ensure pip-installed NVIDIA CUDA DLLs (e.g. cublas64_12.dll) are discoverable on Windows
    nvidia_root = ROOT_DIR / ".venv" / "Lib" / "site-packages" / "nvidia"
    if nvidia_root.is_dir():
        bin_dirs = [str(p) for p in nvidia_root.glob("*/bin") if p.is_dir()]
        if bin_dirs:
            env["PATH"] = os.pathsep.join(bin_dirs + [env.get("PATH", "")])
    return env


def _run_script(cmd: list[str], log: Callable[[str], None]) -> int:
    log(f"$ {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        env=_d_drive_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            log(line)
    return proc.wait()


def extract_slides_from_video(
    video_path: Path,
    session_dir: Path,
    interval: int = 5,
    log: Callable[[str], None] = print,
) -> bool:
    """Reuse vendor/lecture-to-notes/scripts/extract_slides.py (FFmpeg + pHash dedup)."""
    script = VENDOR_SCRIPTS / "extract_slides.py"
    cmd = [
        sys.executable,
        str(script),
        str(video_path),
        "--output-dir",
        str(session_dir),
        "--interval",
        str(interval),
    ]
    code = _run_script(cmd, log)
    return code == 0


def transcribe_media(
    media_path: Path,
    session_dir: Path,
    lang: str = "en",
    model: str = "small",
    log: Callable[[str], None] = print,
) -> bool:
    """Reuse vendor/lecture-to-notes/scripts/transcribe_video.py (faster-whisper)."""
    script = VENDOR_SCRIPTS / "transcribe_video.py"
    cmd = [
        sys.executable,
        str(script),
        str(media_path),
        "--output-dir",
        str(session_dir),
        "--lang",
        lang,
        "--model",
        model,
    ]
    code = _run_script(cmd, log)
    return code == 0


def run_slide_ocr(session_dir: Path, log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Extract text from slides/frame_NNNN.jpg into slides_raw.json using RapidOCR (Py 3.13 compatible)."""
    slides_dir = session_dir / "slides"
    ts_file = slides_dir / "timestamps.json"
    if not ts_file.exists():
        # Build basic timestamps list from any jpgs present
        imgs = sorted(slides_dir.glob("*.jpg")) + sorted(slides_dir.glob("*.png"))
        ts_list = [
            {"slide": i + 1, "filename": p.name, "first_ts": 0, "timestamp": 0, "ts_unknown": True}
            for i, p in enumerate(imgs)
        ]
    else:
        ts_list = json.loads(ts_file.read_text(encoding="utf-8"))

    if not ts_list:
        (session_dir / "slides_raw.json").write_text("[]", encoding="utf-8")
        return []

    ocr_engine = None
    ocr_backend = None
    try:
        from rapidocr import RapidOCR
        ocr_engine = RapidOCR()
        ocr_backend = "rapidocr"
        log("Loaded RapidOCR engine for slide text extraction.")
    except Exception as e1:
        try:
            from rapidocr_onnxruntime import RapidOCR as RapidOCROnnx
            ocr_engine = RapidOCROnnx()
            ocr_backend = "rapidocr_onnxruntime"
            log("Loaded rapidocr_onnxruntime engine.")
        except Exception as e2:
            log(f"OCR unavailable (continuing without OCR): {e1} | {e2}")

    results: list[dict[str, Any]] = []
    for idx, entry in enumerate(ts_list, start=1):
        fname = entry.get("filename") or f"frame_{idx:04d}.jpg"
        fpath = slides_dir / fname
        t_start = int(entry.get("first_ts", entry.get("timestamp", 0)) or 0)
        t_end = int(entry.get("timestamp", t_start) or t_start)
        quick_text = ""
        title_guess = ""
        parse_valid = True
        ocr_error = None

        if fpath.exists() and ocr_engine is not None:
            try:
                out = ocr_engine(str(fpath))
                lines: list[str] = []
                if ocr_backend == "rapidocr":
                    # rapidocr 3.x returns RapidOCROutput with .txts
                    txts = getattr(out, "txts", None)
                    if txts:
                        lines = [str(t).strip() for t in txts if str(t).strip()]
                    elif isinstance(out, tuple) and out[0]:
                        lines = [str(item[1]).strip() for item in out[0] if len(item) >= 2]
                else:
                    res = out[0] if isinstance(out, tuple) else out
                    if res:
                        lines = [str(item[1]).strip() for item in res if len(item) >= 2]
                quick_text = "\n".join(lines)
                title_guess = lines[0][:120] if lines else ""
            except Exception as exc:
                parse_valid = False
                ocr_error = str(exc)

        results.append(
            {
                "slide_id": int(entry.get("slide", idx)),
                "pipeline_stage": "raw",
                "filename": fname,
                "timestamp_start": t_start,
                "timestamp_end": t_end,
                "time_str": f"{fmt_ts(t_start)}-{fmt_ts(t_end)}",
                "missing_frame": not fpath.exists(),
                "ocr": {
                    "quick_text": quick_text,
                    "quick_title_guess": title_guess,
                    "parse_valid": parse_valid,
                    "ocr_error": ocr_error,
                },
            }
        )
        if idx % 5 == 0 or idx == len(ts_list):
            log(f"OCR progress: {idx}/{len(ts_list)} slides")

    (session_dir / "slides_raw.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return results


def load_session_data(session_dir: Path) -> dict[str, Any]:
    meta_path = session_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    tr_path = session_dir / "transcript.json"
    transcript = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.exists() else []
    sl_path = session_dir / "slides_raw.json"
    if sl_path.exists():
        slides = json.loads(sl_path.read_text(encoding="utf-8"))
    else:
        ts_path = session_dir / "slides" / "timestamps.json"
        if ts_path.exists():
            raw_ts = json.loads(ts_path.read_text(encoding="utf-8"))
            slides = [
                {
                    "slide_id": int(e.get("slide", i + 1)),
                    "filename": e.get("filename", f"frame_{i+1:04d}.jpg"),
                    "timestamp_start": int(e.get("first_ts", e.get("timestamp", 0)) or 0),
                    "timestamp_end": int(e.get("timestamp", 0) or 0),
                    "time_str": fmt_ts(e.get("first_ts", e.get("timestamp", 0))),
                    "ocr": {"quick_text": "", "quick_title_guess": ""},
                }
                for i, e in enumerate(raw_ts)
            ]
        else:
            slides = []
    notes_path = session_dir / "notes.md"
    notes = notes_path.read_text(encoding="utf-8") if notes_path.exists() else ""
    return {
        "id": session_dir.name,
        "meta": meta,
        "transcript": transcript,
        "slides": slides,
        "notes": notes,
    }


def process_session(
    session_dir: Path,
    media_path: Path | None,
    is_video: bool,
    title: str,
    lang: str = "en",
    whisper_model: str = "small",
    ollama_model: str | None = None,
    slide_interval: int = 5,
    preset_category: str = "",
    auto_filter: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run full local pipeline: (optional slide extraction) -> OCR -> Whisper -> Ollama notes."""
    meta_path = session_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update({"title": title, "status": "processing", "lang": lang, "whisper_model": whisper_model})
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1) Slide extraction for recorded video
    if is_video and media_path and media_path.exists():
        log("Step 1/4: Extracting unique slides (lecture-to-notes extract_slides.py)...")
        ok_slides = extract_slides_from_video(media_path, session_dir, interval=slide_interval, log=log)
        if not ok_slides:
            log("Warning: slide extraction returned non-zero; continuing.")
        else:
            filter_extracted_slides_dir(session_dir, log=log)
    else:
        log("Step 1/4: Using final slides captured during live class.")

    # 2) OCR on slides
    log("Step 2/4: Extracting text from slides with RapidOCR...")
    slides = run_slide_ocr(session_dir, log=log)

    # 3) Local Whisper transcription
    transcript: list[dict[str, Any]] = []
    unload_ollama_models()  # free GPU VRAM before Whisper runs
    if media_path and media_path.exists() and media_path.stat().st_size > 1000:
        log(f"Step 3/4: Transcribing locally with faster-whisper ({whisper_model}, lang={lang})...")
        ok_tr = transcribe_media(media_path, session_dir, lang=lang, model=whisper_model, log=log)
        if not ok_tr:
            log("Warning: transcription returned non-zero. Check logs above.")
        tr_path = session_dir / "transcript.json"
        if tr_path.exists():
            transcript = json.loads(tr_path.read_text(encoding="utf-8"))
    else:
        log("Step 3/4: No audio file found or file is empty; skipping transcription.")

    # Smart gatekeeper: only keep actual classes, workshops, lectures, or meetings
    if auto_filter and transcript:  # never judge a failed transcription
        keep, reason = is_class_or_meeting(transcript, slides, model=ollama_model)
        log(f"Content check: {'KEEP' if keep else 'DISCARD'} — {reason}")
        if not keep:
            from app.settings import TRASH_DIR
            import shutil
            from datetime import datetime
            TRASH_DIR.mkdir(parents=True, exist_ok=True)
            dest = TRASH_DIR / f"{session_dir.name}__{datetime.now().strftime('%H%M%S')}"
            try:
                shutil.move(str(session_dir), str(dest))
                reason_file = dest / "discard_reason.txt"
                reason_file.write_text(reason, encoding="utf-8")
            except Exception as move_exc:
                log(f"Trash move failed ({move_exc}); keeping the session.")
            log(f"Moved to trash (recoverable): {reason}")
            return {"id": session_dir.name, "discarded": True, "reason": reason}

    # 4) Local Ollama structured notes (tailored to selected category/type if chosen)
    clean_preset = (preset_category or "").strip()
    extra = ""
    if clean_preset and clean_preset.lower() != "auto":
        if "workshop" in clean_preset.lower():
            extra = "This is a hands-on Workshop — emphasize actionable steps, commands, configs, and practical takeaways."
        elif "meeting" in clean_preset.lower():
            extra = "This is a Meeting — emphasize key decisions, action items, owners, and open questions."
        else:
            extra = f"Focus area / subject: {clean_preset}. Preserve domain-specific terminology and equations accurately."

    pipeline_mode = os.environ.get("LCN_PIPELINE", "vlm").strip().lower()
    log(f"Step 4/4: Generating structured study notes (pipeline={pipeline_mode})...")
    if pipeline_mode == "legacy":
        note_res = generate_notes_hierarchical(
            title, transcript, slides,
            model=ollama_model,
            extra_instructions=extra,
            slides_dir=session_dir / "slides",
        )
    else:
        has_audio = bool(media_path and media_path.exists() and media_path.stat().st_size > 1000)
        note_res = generate_notes_vlm(
            title, transcript, slides,
            model=ollama_model,
            extra_instructions=extra,
            slides_dir=session_dir / "slides",
            session_dir=session_dir,
            has_original_audio=has_audio,
            log=log,
        )
    (session_dir / "notes.md").write_text(note_res["markdown"], encoding="utf-8")
    if note_res["ok"]:
        log(f"Notes generated using Ollama model: {note_res['model']}")
        if note_res.get("arithmetic_fixes"):
            log(f"Arithmetic auto-corrected: {note_res['arithmetic_fixes']}")
        if note_res.get("graph_log"):
            log(f"Graphs: {' | '.join(note_res['graph_log'])}")
        sr = note_res.get("slide_report") or {}
        if sr:
            log(f"Slides curated: kept {sr.get('kept', 0)}/{sr.get('input', 0)}")
            for kr in sr.get("kept_reasons", []):
                log(f"  KEEP {kr['filename']}: {kr['reason']}")
        if note_res.get("added_helpers"):
            log(f"Added labelled missing helper(s): {note_res['added_helpers']}")
        if not note_res.get("coverage_ok", True):
            missing = note_res.get("missing_topics") or []
            log(f"COVERAGE CHECK FAILED — missing: {', '.join(missing)}")
            meta["coverage_ok"] = False
            meta["missing_topics"] = missing
        else:
            meta["coverage_ok"] = True
            meta["missing_topics"] = []
        meta["slide_kept_reasons"] = sr.get("kept_reasons", [])
        suggested = (note_res.get("suggested_title") or "").strip()
        if suggested and suggested != title:
            title = suggested
            meta["title"] = title
    else:
        log(f"Notes fell back to raw outline: {note_res['error']}")

    # Use pre-selected category if provided, otherwise auto-assign for clustering
    if clean_preset and clean_preset.lower() != "auto":
        category = clean_preset
    else:
        existing_cats: list[str] = []
        for p in session_dir.parent.iterdir():
            if p.is_dir() and not p.name.startswith("_") and p != session_dir:
                mp = p / "meta.json"
                if mp.exists():
                    try:
                        c = json.loads(mp.read_text(encoding="utf-8")).get("category")
                        if c:
                            existing_cats.append(c)
                    except Exception:
                        pass
        category = classify_category(title, note_res["markdown"], existing_cats, model=note_res["model"])

    meta.update({
        "status": "done",
        "ollama_model": note_res["model"],
        "category": category,
        "slide_count": len(slides),
        "segment_count": len(transcript),
        "notes_ok": note_res["ok"],
    })
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    # Automatically refresh the combined study guide for this category
    from app.categories import slugify_category
    build_combined_category_notes(session_dir.parent, slugify_category(category))
    log(f"Category assigned & organized: {category}")
    log("Pipeline complete.")
    return load_session_data(session_dir)
