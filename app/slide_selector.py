"""Smart final-slide detector for live classes and recorded lectures.

Goal:
  Do NOT save intermediate screenshots while the teacher is still writing or
  revealing bullets on a slide. Keep updating the current `pending` slide frame
  in place, and only COMMIT that final completed slide when:
    1. The teacher erases/rubs off a meaningful portion of what was written
    2. The teacher changes to a different slide
    3. The recording/video ends (`flush()`)

Works on both light backgrounds (whiteboards/slides) and dark backgrounds
(blackboards/dark slides) by extracting a background-relative ink/content mask.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
from PIL import Image


@dataclass
class SlideAnalysis:
    gray: np.ndarray        # downscaled center-cropped grayscale (for fast diff)
    ink_mask: np.ndarray    # bool mask of foreground ink/text/diagram pixels
    ink_count: int
    bg_median: float
    phash: Any


def _center_crop_pil(img: Image.Image, frac: float = 0.85) -> Image.Image:
    w, h = img.size
    dx = int(w * (1 - frac) / 2)
    dy = int(h * (1 - frac) / 2)
    return img.crop((dx, dy, w - dx, h - dy))


def analyze_frame(img: Image.Image, crop_frac: float = 0.85, size: tuple[int, int] = (480, 270)) -> SlideAnalysis:
    """Compute center-cropped grayscale, ink/content mask, and perceptual hash."""
    cropped = _center_crop_pil(img.convert("RGB"), crop_frac)
    ph = imagehash.phash(cropped)

    small = cropped.resize(size, Image.Resampling.BILINEAR)
    gray = np.asarray(small.convert("L"), dtype=np.uint8)
    bg_median = float(np.median(gray))

    # Extract content (text/ink/diagrams) relative to local background so both
    # dark-on-light (whiteboard) and light-on-dark (blackboard) work identically.
    blur = cv2.GaussianBlur(gray, (31, 31), 0)
    local_diff = cv2.absdiff(gray, blur)
    ink_mask = local_diff > 20

    # Slight dilation is only used during comparison for stroke-width jitter tolerance;
    # store the clean binary mask (remove tiny 1-pixel noise).
    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(ink_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    mask = cleaned > 0
    return SlideAnalysis(
        gray=gray,
        ink_mask=mask,
        ink_count=int(mask.sum()),
        bg_median=bg_median,
        phash=ph,
    )


def _compare(prev: SlideAnalysis, curr: SlideAnalysis) -> dict[str, float]:
    """Compare previous slide state against the new frame."""
    # Allow a 3px stroke/anti-aliasing tolerance when checking if ink disappeared
    dilate_k = np.ones((3, 3), np.uint8)
    curr_dilated = cv2.dilate(curr.ink_mask.astype(np.uint8), dilate_k, iterations=1) > 0
    prev_dilated = cv2.dilate(prev.ink_mask.astype(np.uint8), dilate_k, iterations=1) > 0

    removed_pixels = int((prev.ink_mask & ~curr_dilated).sum())
    added_pixels = int((curr.ink_mask & ~prev_dilated).sum())
    total_pixels = prev.gray.size

    removed_frac = removed_pixels / max(prev.ink_count, 1)
    added_frac = added_pixels / max(curr.ink_count, 1)
    removed_area_ratio = removed_pixels / total_pixels
    added_area_ratio = added_pixels / total_pixels
    global_mae = float(np.mean(cv2.absdiff(prev.gray, curr.gray)))
    bg_shift = abs(curr.bg_median - prev.bg_median)
    phash_dist = int(curr.phash - prev.phash)

    return {
        "removed_pixels": float(removed_pixels),
        "added_pixels": float(added_pixels),
        "removed_frac": removed_frac,
        "added_frac": added_frac,
        "removed_area_ratio": removed_area_ratio,
        "added_area_ratio": added_area_ratio,
        "global_mae": global_mae,
        "bg_shift": bg_shift,
        "phash_dist": float(phash_dist),
    }


@dataclass
class PendingSlide:
    image: Image.Image
    analysis: SlideAnalysis
    first_ts: int
    last_ts: int
    has_new_content: bool = True  # False right after an erase until teacher writes again
    payload: Any = None           # Optional metadata (e.g. source Path when filtering video frames)


class FinalSlideSelector:
    """State machine that only emits completed slides on erase, slide change, or flush().

    Typical lifecycle:
      - Teacher writes line 1 -> pending updated (no emit)
      - Teacher writes line 2 -> pending updated (no emit)
      - Teacher writes line 3 -> pending updated (no emit)
      - Teacher erases part of board -> EMIT line 3! Reset pending with `has_new_content=False`.
      - Teacher keeps erasing -> pending updated (no emit of half-erased board!)
      - Teacher writes new equation -> pending updated, `has_new_content=True` (no emit)
      - Teacher changes slide -> EMIT new equation! Start tracking new slide.
      - End of session -> flush() -> EMIT final slide.
    """

    def __init__(
        self,
        crop_frac: float = 0.85,
        erase_removed_frac: float = 0.14,
        erase_min_area_ratio: float = 0.0025,
        write_min_area_ratio: float = 0.0015,
        slide_change_phash: int = 14,
        slide_change_bg_shift: float = 22.0,
        slide_change_mae: float = 18.0,
    ) -> None:
        self.crop_frac = crop_frac
        self.erase_removed_frac = erase_removed_frac
        self.erase_min_area_ratio = erase_min_area_ratio
        self.write_min_area_ratio = write_min_area_ratio
        self.slide_change_phash = slide_change_phash
        self.slide_change_bg_shift = slide_change_bg_shift
        self.slide_change_mae = slide_change_mae
        self.pending: PendingSlide | None = None

    def _is_slide_change(self, metrics: dict[str, float]) -> bool:
        # Background color/theme shifted dramatically (e.g. light slide -> dark slide)
        if metrics["bg_shift"] >= self.slide_change_bg_shift or metrics["global_mae"] >= self.slide_change_mae:
            return True

        # Strictly additive changes (nothing meaningful was erased) are ALWAYS
        # the teacher writing more on the same slide — never a slide change,
        # even if phash jumps when going from blank board to first line.
        if metrics["removed_frac"] < 0.10 or metrics["removed_area_ratio"] < self.erase_min_area_ratio:
            return False

        # Content was both meaningfully removed AND replaced with substantial new content
        return (
            metrics["phash_dist"] >= self.slide_change_phash
            or (metrics["removed_frac"] >= 0.35 and metrics["added_frac"] >= 0.35
                and metrics["added_area_ratio"] >= self.write_min_area_ratio)
        )

    def _is_erase(self, metrics: dict[str, float]) -> bool:
        return (
            metrics["removed_frac"] >= self.erase_removed_frac
            and metrics["removed_area_ratio"] >= self.erase_min_area_ratio
        )

    def _is_new_writing(self, metrics: dict[str, float]) -> bool:
        return metrics["added_area_ratio"] >= self.write_min_area_ratio

    def update(self, img: Image.Image, ts: int, payload: Any = None) -> PendingSlide | None:
        """Feed the latest captured frame. Returns a finalized PendingSlide to save, or None."""
        analysis = analyze_frame(img, crop_frac=self.crop_frac)

        if self.pending is None:
            self.pending = PendingSlide(
                image=img.copy(),
                analysis=analysis,
                first_ts=int(ts),
                last_ts=int(ts),
                has_new_content=True,
                payload=payload,
            )
            return None

        metrics = _compare(self.pending.analysis, analysis)

        # 1) Full slide change (different background, layout, or completely new content)
        if self._is_slide_change(metrics):
            emitted = self.pending if self.pending.has_new_content else None
            self.pending = PendingSlide(
                image=img.copy(),
                analysis=analysis,
                first_ts=int(ts),
                last_ts=int(ts),
                has_new_content=True,
                payload=payload,
            )
            return emitted

        # 2) Teacher erased / rubbed something off the current slide
        if self._is_erase(metrics):
            emitted = self.pending if self.pending.has_new_content else None
            self.pending = PendingSlide(
                image=img.copy(),
                analysis=analysis,
                first_ts=int(ts),
                last_ts=int(ts),
                # Wait until new writing appears before allowing another erase commit
                has_new_content=False,
                payload=payload,
            )
            return emitted

        # 3) Teacher is still writing / revealing bullets on the same slide
        if self._is_new_writing(metrics):
            self.pending.image = img.copy()
            self.pending.analysis = analysis
            self.pending.last_ts = int(ts)
            self.pending.has_new_content = True
            self.pending.payload = payload
            return None

        # 4) Essentially unchanged frame (cursor wiggle, minor compression noise)
        self.pending.last_ts = int(ts)
        return None

    def flush(self) -> PendingSlide | None:
        """Emit the final pending slide at the end of a session/video."""
        emitted = self.pending if (self.pending and self.pending.has_new_content) else None
        self.pending = None
        return emitted


def filter_extracted_slides_dir(session_dir: Path, log: Any = print) -> int:
    """Post-filter vendor extract_slides.py output so only final pre-erase / pre-change slides stay."""
    slides_dir = session_dir / "slides"
    ts_file = slides_dir / "timestamps.json"
    if not ts_file.exists():
        return 0

    raw_ts = json.loads(ts_file.read_text(encoding="utf-8"))
    if len(raw_ts) <= 1:
        return len(raw_ts)

    selector = FinalSlideSelector()
    kept: list[PendingSlide] = []

    for entry in raw_ts:
        fname = entry.get("filename")
        if not fname:
            continue
        fpath = slides_dir / fname
        if not fpath.exists():
            continue
        ts = int(entry.get("first_ts", entry.get("timestamp", 0)) or 0)
        with Image.open(fpath) as im:
            emitted = selector.update(im.copy(), ts=ts, payload={"entry": entry, "path": fpath})
        if emitted is not None:
            kept.append(emitted)

    final_slide = selector.flush()
    if final_slide is not None:
        kept.append(final_slide)

    if not kept:
        return len(raw_ts)

    # Rewrite slides/ cleanly with sequential frame_NNNN.jpg names
    staging = session_dir / "_slides_final_tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    new_ts: list[dict[str, Any]] = []
    for idx, sl in enumerate(kept, start=1):
        new_name = f"frame_{idx:04d}.jpg"
        src_path: Path = sl.payload["path"]
        shutil.copy2(src_path, staging / new_name)
        new_ts.append({
            "slide": idx,
            "filename": new_name,
            "first_ts": sl.first_ts,
            "timestamp": sl.last_ts,
        })

    # Replace old frames in slides/
    for old in slides_dir.glob("frame_*.jpg"):
        old.unlink()
    for f in staging.iterdir():
        shutil.move(str(f), str(slides_dir / f.name))
    shutil.rmtree(staging, ignore_errors=True)

    ts_file.write_text(json.dumps(new_ts, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Final-slide filter: kept {len(new_ts)}/{len(raw_ts)} final slides (removed intermediate writing states).")
    return len(new_ts)
