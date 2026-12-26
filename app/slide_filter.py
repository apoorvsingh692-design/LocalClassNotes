"""Smart slide filtering, chrome cropping, and deduplication.

Crops out browser tabs/address bars, Windows taskbar, and player overlays where
detected; rejects blank frames, self-captures (LocalClassNotes UI), Coursera quiz
pop-ups, player end-cards, and talking-head shots; merges build-up sequences to
keep only the final, fullest slide; and caps output to 5-10 best slides per lecture.
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
from PIL import Image

# OCR phrases that mark non-slide junk frames
SELF_APP_MARKERS = ("localclassnotes", "local notes & final slides", "waiting for first final slide")
QUIZ_MARKERS = (
    "please type in the number below",
    "enter answer here",
    "in the training set below, what is",
    "practice quiz",
)
UI_JUNK_MARKERS = (
    "dive deeper on this topic",
    "give me practice questions",
    "explain this topic in simple terms",
    "go to next item",
    "login · instagram",
    "login·instagram",
    "we've made it easy",
)
ENDCARD_RE = re.compile(r"video\s*\(\d+\s*min\).*start", re.I | re.S)
BROWSER_BAR_RE = re.compile(r"(coursera\.org|to exit full screen|last checkpoint:)", re.I)

_FACE_CASCADE: cv2.CascadeClassifier | None = None


def _get_face_cascade() -> cv2.CascadeClassifier | None:
    global _FACE_CASCADE
    if _FACE_CASCADE is not None:
        return _FACE_CASCADE
    try:
        xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if xml.exists():
            _FACE_CASCADE = cv2.CascadeClassifier(str(xml))
    except Exception:
        _FACE_CASCADE = None
    return _FACE_CASCADE


def _has_large_face(img_bgr: np.ndarray, min_area_frac: float = 0.03) -> bool:
    cascade = _get_face_cascade()
    if cascade is None:
        return False
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(int(w * 0.1), int(h * 0.12)))
    return any((fw * fh) / float(w * h) >= min_area_frac for (_, _, fw, fh) in faces)


def _ocr_text(slide: dict[str, Any]) -> str:
    return (slide.get("ocr", {}).get("quick_text") or "").strip()


def _is_quiz_popup(text_low: str, img_bgr: np.ndarray) -> bool:
    if any(m in text_low for m in QUIZ_MARKERS):
        return True
    # Multiple-choice or numeric Coursera pop-up modals (often lack the word "answer")
    if "submit" in text_low and "skip" in text_low and ("question" in text_low or "which of the following" in text_low):
        return True
    if "question" in text_low and ("submit" in text_low or "skip" in text_low) and "answer" in text_low:
        return True
    if "continue" in text_low and "skip" in text_low and "question" in text_low:
        return True
    return False


def _has_center_pause_overlay(img_bgr: np.ndarray) -> bool:
    """Detect a dark circular video-player pause button (||) centered over a slide."""
    h, w = img_bgr.shape[:2]
    cy1, cy2 = int(h * 0.36), int(h * 0.64)
    cx1, cx2 = int(w * 0.42), int(w * 0.58)
    roi = cv2.cvtColor(img_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2GRAY)
    # Dark circular button with high contrast against surrounding bright slide
    dark_mask = (roi < 85).astype(np.uint8)
    dark_frac = float(np.mean(dark_mask))
    if not (0.04 < dark_frac < 0.35):
        return False
    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (roi.size * 0.03):
            continue
        (_, _), radius = cv2.minEnclosingCircle(cnt)
        circle_area = np.pi * radius * radius
        if circle_area > 0 and (area / circle_area) > 0.72:
            # Verify bright || bars inside the dark circle
            x, y, bw, bh = cv2.boundingRect(cnt)
            inner = roi[y + bh // 4 : y + 3 * bh // 4, x + bw // 4 : x + 3 * bw // 4]
            if inner.size > 0 and float(np.mean(inner > 150)) > 0.12:
                return True
    return False


def _is_browser_chrome_heavy(text_low: str) -> bool:
    hits = sum(1 for m in UI_JUNK_MARKERS if m in text_low)
    if hits >= 2:
        return True
    if ENDCARD_RE.search(text_low):
        return True
    if "login" in text_low and "instagram" in text_low:
        return True
    return False


def classify_slide(slide: dict[str, Any], slides_dir: Path) -> tuple[bool, str]:
    """Return (keep, reason) for a single slide frame."""
    fname = slide.get("filename") or ""
    fpath = slides_dir / fname
    if not fname or not fpath.is_file():
        return False, "missing file"

    try:
        img_bgr = cv2.imread(str(fpath))
        if img_bgr is None or img_bgr.size == 0:
            return False, "unreadable image"
    except Exception:
        return False, "unreadable image"

    # Blank / near-flat frame
    if float(np.std(img_bgr)) < 8.0:
        return False, "blank/flat frame"

    text = _ocr_text(slide)
    text_low = text.lower()

    if any(m in text_low for m in SELF_APP_MARKERS):
        return False, "self-app capture (LocalClassNotes)"

    if _is_quiz_popup(text_low, img_bgr):
        return False, "quiz pop-up"

    if _is_browser_chrome_heavy(text_low):
        return False, "browser/player overlay"

    # Full-page Coursera wrapper (not fullscreen video, tiny slide embedded inside tabs/sidebar)
    if "supervised machine learning:" in text_low and "today's goal" in text_low:
        return False, "coursera navigation page"

    # Talking-head shot: large face dominating frame with very little technical text
    if _has_large_face(img_bgr, min_area_frac=0.025):
        words = re.findall(r"[A-Za-z]{3,}", text)
        if len(words) < 35:
            return False, "talking-head shot"

    # Very sparse OCR (title-only splash or transition frame)
    if len(text.strip()) < 15:
        return False, "insufficient content"

    return True, "ok"


def crop_slide_image(src_path: Path, dst_path: Path, ocr_text: str = "") -> Path:
    """Crop away top browser chrome / bottom Windows taskbar / video player bar when detected."""
    img = cv2.imread(str(src_path))
    if img is None:
        return src_path

    h, w = img.shape[:2]
    top, bottom, left, right = 0, h, 0, w
    text_low = ocr_text.lower()

    # Detect dark Windows taskbar at the bottom (handles Windows 11 bright Search pill too)
    strip_h = max(24, int(h * 0.055))
    bottom_strip = img[h - strip_h : h, :]
    gray_bot = cv2.cvtColor(bottom_strip, cv2.COLOR_BGR2GRAY)
    dark_frac_bot = float(np.mean(gray_bot < 50))
    taskbar_ocr = bool(re.search(r"\bsearch\b.*\beng\b|\d{1,2}:\d{2}\s*\d{2}-\d{2}-\d{4}|\d{1,2}℃|\d{1,2}°c", text_low, re.S))
    if taskbar_ocr or (dark_frac_bot > 0.42 and float(np.mean(cv2.cvtColor(img[: h - strip_h, :], cv2.COLOR_BGR2GRAY))) > 85.0):
        bottom = min(bottom, h - int(h * 0.048))

    # Detect Coursera fullscreen exit banner or browser tab/address bar at top
    if "to exit full screen" in text_low:
        top = max(top, int(h * 0.055))
    elif "coursera.org" in text_low and "jupyter" not in text_low:
        top = max(top, int(h * 0.115))
    elif "jupyter" in text_low and "last checkpoint" in text_low:
        # Remove only the top browser tab strip if present, keep Jupyter title/code
        if "coursera" in text_low and "navigate" in text_low:
            top = max(top, int(h * 0.04))

    # Detect thin blue/grey video player control bar right above bottom edge
    if bottom - top > int(h * 0.6):
        bar_h = int(h * 0.055)
        bar_region = img[bottom - bar_h : bottom, :]
        # Stanford/DeepLearning.AI blue bottom bar has high B relative to R
        b_mean, g_mean, r_mean = [float(np.mean(bar_region[:, :, i])) for i in range(3)]
        if b_mean - r_mean > 45 and b_mean > 100:
            bottom = bottom - int(h * 0.055)

    # Trim outer uniform sidebars (black letterboxing)
    gray_all = cv2.cvtColor(img[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    col_std = np.std(gray_all, axis=0)
    non_flat_cols = np.where(col_std > 4.0)[0]
    if non_flat_cols.size > w * 0.5:
        left = int(non_flat_cols[0])
        right = int(non_flat_cols[-1]) + 1

    # Ensure we don't over-crop
    if (bottom - top) < int(h * 0.45) or (right - left) < int(w * 0.45):
        dst_path.write_bytes(src_path.read_bytes())
        return dst_path

    cropped = img[top:bottom, left:right]
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_path), cropped, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return dst_path


def _ocr_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def filter_and_dedupe_slides(
    slides: list[dict[str, Any]],
    slides_dir: Path,
    max_slides: int = 10,
    write_cropped: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter junk frames, merge build-up slides (keeping the final fullest one), and cap to max_slides.

    Returns (kept_slides, rejected_log). Each kept slide includes `keep_reason` explaining why it passed.
    """
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for sl in sorted(slides, key=lambda x: x.get("timestamp_start", 0)):
        keep, reason = classify_slide(sl, slides_dir)
        if not keep:
            rejected.append({"filename": sl.get("filename"), "ts": sl.get("timestamp_start", 0), "reason": reason})
            continue
        # Check centered pause overlay; drop it when another clean slide exists nearby
        fpath = slides_dir / sl["filename"]
        img_bgr = cv2.imread(str(fpath))
        if img_bgr is not None and _has_center_pause_overlay(img_bgr):
            sl_copy = dict(sl)
            sl_copy["_pause_overlay"] = True
            candidates.append(sl_copy)
        else:
            sl_copy = dict(sl)
            sl_copy["_pause_overlay"] = False
            candidates.append(sl_copy)

    # Group consecutive near-duplicate / build-up slides using pHash + OCR similarity,
    # keeping the fullest (longest OCR / latest) version from each group.
    deduped: list[dict[str, Any]] = []
    hashes: list[Any] = []
    for sl in candidates:
        fpath = slides_dir / sl["filename"]
        try:
            with Image.open(fpath) as im:
                h = imagehash.phash(im.convert("RGB"))
        except Exception:
            rejected.append({"filename": sl.get("filename"), "ts": sl.get("timestamp_start", 0), "reason": "hash error"})
            continue

        txt = _ocr_text(sl)
        matched_idx = None
        for idx in range(len(deduped) - 1, max(-1, len(deduped) - 4), -1):
            prev_txt = _ocr_text(deduped[idx])
            dist = int(h - hashes[idx])
            sim = _ocr_similarity(txt, prev_txt)
            # Build-up detection: same base slide (close hash or high OCR overlap)
            if dist <= 10 or sim >= 0.68:
                matched_idx = idx
                break

        if matched_idx is not None:
            prev = deduped[matched_idx]
            prev_len = len(_ocr_text(prev))
            # Prefer the later/fuller frame (more content on screen)
            if len(txt) >= prev_len * 0.9:
                rejected.append({"filename": prev.get("filename"), "ts": prev.get("timestamp_start", 0), "reason": "earlier build-up/duplicate"})
                deduped[matched_idx] = sl
                hashes[matched_idx] = h
            else:
                rejected.append({"filename": sl.get("filename"), "ts": sl.get("timestamp_start", 0), "reason": "duplicate/less complete"})
        else:
            deduped.append(sl)
            hashes.append(h)

    # If still above max_slides, bucket across the lecture timeline so one scrolling
    # Jupyter notebook doesn't crowd out the earlier lecture slides.
    if len(deduped) > max_slides:
        def _score(s: dict[str, Any]) -> float:
            t = _ocr_text(s)
            low = t.lower()
            bonus = 0.0
            for tok in ("=", "def ", "import ", "np.", "vector", "matrix", "dot", "table", "algorithm", "function"):
                if tok in low:
                    bonus += 25.0
            # Penalize frames that were barely on screen (<3s) when a longer-held slide exists in the same bucket
            dur = max(0, int(s.get("timestamp_end", s.get("timestamp_start", 0))) - int(s.get("timestamp_start", 0)))
            dwell_bonus = min(dur, 60) * 6.0
            return min(len(t), 600) + bonus + dwell_bonus

        t_min = int(deduped[0].get("timestamp_start", 0))
        t_max = max(t_min + 1, int(deduped[-1].get("timestamp_start", t_min + 1)))
        buckets: list[list[dict[str, Any]]] = [[] for _ in range(max_slides)]
        for s in deduped:
            ts = int(s.get("timestamp_start", t_min))
            b = min(max_slides - 1, int((ts - t_min) / (t_max - t_min) * max_slides))
            buckets[b].append(s)

        chosen: list[dict[str, Any]] = []
        for b_items in buckets:
            if b_items:
                chosen.append(max(b_items, key=_score))

        # Fill any unused slots (empty buckets) with highest-scoring remaining slides
        chosen_names = {s["filename"] for s in chosen}
        if len(chosen) < max_slides:
            remaining = [s for s in deduped if s["filename"] not in chosen_names]
            remaining.sort(key=_score, reverse=True)
            for s in remaining[: max_slides - len(chosen)]:
                chosen.append(s)
                chosen_names.add(s["filename"])

        for s in deduped:
            if s["filename"] not in chosen_names:
                rejected.append({"filename": s.get("filename"), "ts": s.get("timestamp_start", 0), "reason": f"capped to top {max_slides} slides"})
        deduped = sorted(chosen, key=lambda x: x.get("timestamp_start", 0))

    # Drop pause-overlay frames whenever at least one clean slide survives (or log explicitly if kept)
    clean_candidates = [s for s in deduped if not s.get("_pause_overlay")]
    for s in deduped:
        if s.get("_pause_overlay"):
            rejected.append({"filename": s.get("filename"), "ts": s.get("timestamp_start", 0), "reason": "pause button overlay"})
    if clean_candidates:
        deduped = clean_candidates

    # Attach human-readable keep_reason to every kept slide
    for s in deduped:
        dur = max(0, int(s.get("timestamp_end", s.get("timestamp_start", 0))) - int(s.get("timestamp_start", 0)))
        s["keep_reason"] = (
            f"passed filter (no quiz/self-app/talking-head/pause overlay); "
            f"dwell={dur}s; ocr={len(_ocr_text(s))} chars; final frame of group"
        )
        s.pop("_pause_overlay", None)

    # Optionally write cleanly cropped copies under slides/curated/
    if write_cropped and deduped:
        curated_dir = slides_dir / "curated"
        curated_dir.mkdir(parents=True, exist_ok=True)
        out: list[dict[str, Any]] = []
        for sl in deduped:
            src = slides_dir / sl["filename"]
            dst = curated_dir / sl["filename"]
            crop_slide_image(src, dst, _ocr_text(sl))
            sl_copy = dict(sl)
            sl_copy["filename"] = f"curated/{sl['filename']}"
            sl_copy["original_filename"] = sl["filename"]
            out.append(sl_copy)
        return out, rejected

    return deduped, rejected
