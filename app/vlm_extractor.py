"""Local Vision-Language Model (VLM) slide extractor via Ollama.

Uses structured JSON output, detects repetition loops and `done_reason == "length"`,
retries with stronger repeat_penalty (and left/right split fallback), never saves a
truncated/looping result as valid, captures crossed-out items in their own field,
keeps side-by-side columns separate (not forced into tables), and keeps program
output separate from code.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import requests
from PIL import Image

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_VLM_MODEL = os.environ.get("OLLAMA_VLM_MODEL", "qwen3-vl:4b")

VLM_SYSTEM = (
    "You are a literal slide transcriber. Extract ONLY what is visually present in the image.\n"
    "Rules:\n"
    "- Output valid JSON ONLY matching the requested schema.\n"
    "- Do NOT explain, summarize, interpret, or guess missing content.\n"
    "- Never repeat lines.\n"
    "- Explicitly scan for ANY struck-through or crossed-out letters/symbols/words "
    "(e.g. a diagonal slash, X, or horizontal line through a letter like `b`) and list them in `crossed_out`.\n"
    "- Keep side-by-side layout panels/sections in `columns` as separate objects (do NOT force them into `tables`).\n"
    "- Use `tables` ONLY for true data grids with rows and columns.\n"
    "- Write formulas in LaTeX.\n"
    "- Keep code verbatim in `code`; put ANY printed program output / timing numbers separately in `output`.\n"
    "- List anything blurry, cut off, or ambiguous in `unreadable`."
)

VLM_USER = (
    "Extract everything visible on this slide as a single JSON object with EXACT keys:\n"
    "{\n"
    '  "title": "string or empty",\n'
    '  "text": ["short visible labels or sentences not inside tables/columns/code"],\n'
    '  "crossed_out": ["any symbol, letter, or phrase with a slash/line/X drawn through it, with brief location"],\n'
    '  "columns": [{"heading": "panel heading", "items": ["line 1", "line 2"]}],\n'
    '  "tables": [{"headers": ["col1", "col2"], "rows": [["a", "b"]]}],\n'
    '  "formulas": ["LaTeX formulas"],\n'
    '  "code": ["verbatim code lines or blocks"],\n'
    '  "output": ["printed program outputs, numbers, durations separate from code"],\n'
    '  "diagrams": ["brief visual description of any diagram/drawing"],\n'
    '  "unreadable": ["anything blurry or cut off"]\n'
    "}\n"
    "Use [] for empty lists."
)


def unload_model(model: str) -> None:
    """Unload a model from Ollama VRAM immediately (keep_alive=0)."""
    try:
        requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=15,
        )
    except Exception:
        pass


def _encode_image(im: Image.Image, max_width: int = 1024) -> str:
    rgb = im.convert("RGB")
    if rgb.width > max_width:
        rgb = rgb.resize((max_width, int(rgb.height * max_width / rgb.width)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _is_looping(text: str) -> tuple[bool, str]:
    """Detect repeated lines or runaway token loops."""
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) >= 8]
    if not lines:
        return False, ""
    counts = Counter(lines)
    top_line, top_cnt = counts.most_common(1)[0]
    if top_cnt >= 4:
        return True, f"line repeated {top_cnt}x: {top_line[:50]!r}"
    # Check consecutive identical 20-char windows inside raw text
    if re.search(r"(.{20,}?)\1{3,}", text):
        return True, "consecutive repeated substring loop"
    return False, ""


_PLAYER_TIME_RE = re.compile(r"^\s*\d{1,2}:\d{2}\s*/\s*\d{1,2}:\d{2}\s*$")
_PLAYER_TIME_INLINE_RE = re.compile(r"\b\d{1,2}:\d{2}\s*/\s*\d{1,2}:\d{2}\b")
_VAR_ANNOTATION_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*\s*=\s*[\d,.\s\-+]+$")
_PROGRAM_OUTPUT_RE = re.compile(
    r"(?:\b(?:duration|elapsed|runtime|time|output|result|loss|cost|accuracy|error)\b\s*:?|"
    r"\b(?:np\.dot|my_dot|print)\s*\([^)]*\)\s*=\s*-?\d|"
    r"^\s*-?\d+\.\d+(?:[eE][+-]?\d+)?\s*$|"
    r"\d+(?:\.\d+)?\s*(?:ms|us|µs|ns|sec|secs|seconds|min|mins|%|kb|mb|gb)\b|"
    r"^\s*(?:>>>|Out\[\d+\]:))",
    re.I,
)


def _is_program_output(item: str) -> bool:
    """Return True only for text that looks like visible program output/timing, not slide annotations."""
    s = item.strip()
    if not s or _VAR_ANNOTATION_RE.match(s):
        return False
    return bool(_PROGRAM_OUTPUT_RE.search(s))


def sanitize_vlm_data(data: dict[str, Any] | None) -> dict[str, Any] | None:
    """Remove video-player timestamps like '4:42 / 6:52' from extracted VLM fields,
    and demote non-output annotations (e.g. 'n=100,000') from `output` into `text`.

    Preserves `crossed_out` as uncertain metadata without deleting any slide content.
    """
    if not isinstance(data, dict):
        return data

    def _clean_str(s: str) -> str:
        s = _PLAYER_TIME_INLINE_RE.sub("", str(s)).strip()
        return re.sub(r"\s{2,}", " ", s)

    def _clean_list(items: Any) -> list[Any]:
        if not isinstance(items, list):
            return []
        out = []
        for it in items:
            if isinstance(it, str):
                if _PLAYER_TIME_RE.match(it):
                    continue
                cs = _clean_str(it)
                if cs:
                    out.append(cs)
            elif isinstance(it, dict):
                copy = dict(it)
                if "heading" in copy and isinstance(copy["heading"], str):
                    copy["heading"] = _clean_str(copy["heading"])
                if "items" in copy:
                    copy["items"] = _clean_list(copy["items"])
                out.append(copy)
            else:
                out.append(it)
        return out

    cleaned = dict(data)
    if isinstance(cleaned.get("title"), str):
        cleaned["title"] = _clean_str(cleaned["title"])
    for key in ("text", "crossed_out", "columns", "tables", "formulas", "code", "output", "diagrams", "unreadable"):
        if key in cleaned:
            cleaned[key] = _clean_list(cleaned[key])

    # Keep only genuine visible program output in `output`; move slide annotations like `n=100,000` into `text`.
    raw_out = cleaned.get("output") or []
    kept_out: list[Any] = []
    text_list = list(cleaned.get("text") or [])
    text_seen = {str(t).strip().lower() for t in text_list}
    for item in raw_out:
        s = str(item).strip()
        if _is_program_output(s):
            kept_out.append(item)
        elif s and s.lower() not in text_seen:
            text_list.append(item)
            text_seen.add(s.lower())
    cleaned["output"] = kept_out
    cleaned["text"] = text_list
    return cleaned


def _parse_json_obj(raw: str) -> dict[str, Any] | None:
    s = re.sub(r"<think>[\s\S]*?</think>\s*", "", raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        # Try salvaging outermost {...}
        m = re.search(r"\{[\s\S]*\}", s)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def _call_vlm_once(
    img_b64: str,
    model: str,
    *,
    repeat_penalty: float = 1.05,
    num_predict: int = 1400,
    timeout: int = 150,
    prompt_suffix: str = "",
) -> tuple[str, str]:
    resp = requests.post(
        f"{OLLAMA_BASE}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": VLM_SYSTEM},
                {"role": "user", "content": VLM_USER + prompt_suffix, "images": [img_b64]},
                # Close Qwen3-VL's thinking block immediately so it emits structured JSON on 100% GPU
                {"role": "assistant", "content": "<think>\n</think>\n\n"},
            ],
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_ctx": 4096,
                "num_predict": num_predict,
                "repeat_penalty": repeat_penalty,
            },
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    msg = data.get("message") or {}
    return (msg.get("content") or "").strip(), str(data.get("done_reason") or "")


def _merge_json(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "title": left.get("title") or right.get("title") or "",
    }
    for k in ("text", "crossed_out", "columns", "tables", "formulas", "code", "output", "diagrams", "unreadable"):
        lv = left.get(k) if isinstance(left.get(k), list) else []
        rv = right.get(k) if isinstance(right.get(k), list) else []
        seen = set()
        merged = []
        for item in lv + rv:
            key = json.dumps(item, sort_keys=True, ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                merged.append(item)
        out[k] = merged
    return out


def extract_slide_with_vlm(
    image_path: Path,
    model: str | None = None,
    timeout: int = 150,
    max_width: int = 1024,
) -> dict[str, Any]:
    """Extract slide data as structured JSON with loop/truncation detection and automatic retries.

    Never marks a truncated (`done_reason == 'length'`) or looping output as valid.
    """
    chosen = (model or DEFAULT_VLM_MODEL).strip()
    attempts_log: list[str] = []

    with Image.open(image_path) as im:
        base_im = im.convert("RGB")
        full_b64 = _encode_image(base_im, max_width=max_width)

        # Attempt 1: normal full slide
        # Attempt 2: higher repeat_penalty + larger num_predict
        for idx, (rp, npred) in enumerate([(1.05, 1400), (1.20, 1800)], start=1):
            raw, done_reason = _call_vlm_once(full_b64, chosen, repeat_penalty=rp, num_predict=npred, timeout=timeout)
            looping, loop_why = _is_looping(raw)
            parsed = _parse_json_obj(raw)
            if done_reason != "length" and not looping and parsed is not None:
                return {
                    "model": chosen,
                    "image": image_path.name,
                    "valid": True,
                    "strategy": f"full_attempt_{idx}",
                    "done_reason": done_reason,
                    "data": sanitize_vlm_data(parsed),
                    "attempts": attempts_log + [f"attempt {idx}: ok"],
                }
            attempts_log.append(
                f"attempt {idx} failed (done={done_reason}, loop={looping}{' ' + loop_why if loop_why else ''}, json={parsed is not None})"
            )

        # Attempt 3: split left/right halves (dramatically reduces dense-slide looping)
        w, h = base_im.size
        left_im = base_im.crop((0, 0, int(w * 0.54), h))
        right_im = base_im.crop((int(w * 0.46), 0, w, h))
        l_raw, l_done = _call_vlm_once(_encode_image(left_im, 800), chosen, repeat_penalty=1.18, num_predict=1400, timeout=timeout, prompt_suffix="\n(This is the LEFT half of a slide.)")
        r_raw, r_done = _call_vlm_once(_encode_image(right_im, 800), chosen, repeat_penalty=1.18, num_predict=1400, timeout=timeout, prompt_suffix="\n(This is the RIGHT half of a slide.)")
        l_loop, _ = _is_looping(l_raw)
        r_loop, _ = _is_looping(r_raw)
        l_obj = _parse_json_obj(l_raw) if (l_done != "length" and not l_loop) else None
        r_obj = _parse_json_obj(r_raw) if (r_done != "length" and not r_loop) else None

        if l_obj is not None and r_obj is not None:
            return {
                "model": chosen,
                "image": image_path.name,
                "valid": True,
                "strategy": "split_left_right",
                "done_reason": "stop",
                "data": sanitize_vlm_data(_merge_json(l_obj, r_obj)),
                "attempts": attempts_log + ["attempt 3 (split L/R): ok"],
            }

        attempts_log.append(f"attempt 3 (split L/R) failed (L={l_done}/loop={l_loop}, R={r_done}/loop={r_loop})")
        return {
            "model": chosen,
            "image": image_path.name,
            "valid": False,
            "strategy": "failed",
            "done_reason": l_done if l_obj is None else r_done,
            "data": None,
            "attempts": attempts_log,
        }


_HALLUCINATION_EXACT = {
    "you", "you.", "thank you", "thank you.", "thanks for watching", "thanks for watching.",
    "bye", "bye.", "subtitles by", "amara.org", ".", "...",
}


def clean_transcript(transcript: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Remove Whisper silence hallucinations (repeated 'you', etc.)."""
    cleaned: list[dict[str, Any]] = []
    removed = 0
    for seg in transcript:
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        if txt.lower() in _HALLUCINATION_EXACT:
            removed += 1
            continue
        cleaned.append({
            "start": float(seg.get("start", 0)),
            "end": float(seg.get("end", seg.get("start", 0))),
            "text": txt,
        })
    return cleaned, removed


def collapse_pause_gaps(
    transcript: list[dict[str, Any]],
    gap_threshold_s: float = 20.0,
) -> list[dict[str, Any]]:
    """Estimate active lecture time for legacy sessions where audio.wav kept writing silence.

    Marks every line `alignment_confidence="estimated"` so callers never treat it as exact.
    """
    if not transcript:
        return []
    out: list[dict[str, Any]] = []
    removed_gap = 0.0
    prev_end = 0.0
    for seg in transcript:
        st = float(seg["start"])
        en = float(seg["end"])
        gap = st - prev_end
        if gap > gap_threshold_s:
            removed_gap += gap - 1.0
        out.append({
            "start": round(st, 1),
            "end": round(en, 1),
            "aligned_ts": round(max(0.0, st - removed_gap), 1),
            "alignment_confidence": "estimated",
            "text": seg["text"],
        })
        prev_end = max(prev_end, en)
    return out


def pair_slides_with_transcript(
    slides: list[dict[str, Any]],
    transcript: list[dict[str, Any]],
    *,
    use_build_up_end: bool = True,
) -> list[dict[str, Any]]:
    """Pair each slide with transcript lines spoken while it was on screen (each line counted once)."""
    ordered = sorted(slides, key=lambda x: x.get("timestamp_start", 0))
    ts_key = "aligned_ts" if (transcript and "aligned_ts" in transcript[0]) else "start"
    # Never claim timing is "exact" until a longer spoken test confirms it.
    confidence = "estimated" if (transcript and transcript[0].get("alignment_confidence") == "estimated") else "unverified_shared_clock"

    paired: list[dict[str, Any]] = []
    for i, sl in enumerate(ordered):
        if use_build_up_end:
            low = float("-inf") if i == 0 else float(ordered[i - 1].get("timestamp_end", ordered[i - 1].get("timestamp_start", 0)))
            high = float("inf") if i + 1 == len(ordered) else float(sl.get("timestamp_end", sl.get("timestamp_start", 0)))
        else:
            low = float("-inf") if i == 0 else float(sl.get("timestamp_start", 0))
            high = float("inf") if i + 1 == len(ordered) else float(ordered[i + 1].get("timestamp_start", 0))

        matched = [s for s in transcript if low <= float(s.get(ts_key, s.get("start", 0))) < high]
        paired.append({
            "slide_id": sl.get("slide_id", i + 1),
            "filename": sl.get("filename"),
            "timestamp_start": int(sl.get("timestamp_start", 0)),
            "timestamp_end": int(sl.get("timestamp_end", sl.get("timestamp_start", 0))),
            "window_start": 0 if low == float("-inf") else round(low, 1),
            "window_end": None if high == float("inf") else round(high, 1),
            "alignment_confidence": confidence,
            "alignment_note": (
                "UNCERTAIN ESTIMATE: original audio.wav missing; pause gaps were collapsed heuristically."
                if confidence == "estimated"
                else "Shared pause-free clock (unverified on a long spoken test)."
            ),
            "vlm_valid": sl.get("vlm_valid", True),
            "vlm_strategy": sl.get("vlm_strategy", ""),
            "vlm_data": sl.get("vlm_data"),
            "transcript_lines": [
                {
                    "start": round(float(s.get("start", 0)), 1),
                    "aligned_ts": round(float(s.get(ts_key, s.get("start", 0))), 1),
                    "text": (s.get("text") or "").strip(),
                }
                for s in matched
            ],
        })
    return paired


def extract_slides_batch(
    slides: list[dict[str, Any]],
    slides_dir: Path,
    out_json: Path | None = None,
    model: str | None = None,
    log: Any = None,
) -> list[dict[str, Any]]:
    """Run structured JSON VLM over each slide image, save results, then unload the VLM."""
    chosen = (model or DEFAULT_VLM_MODEL).strip()
    results: list[dict[str, Any]] = []
    try:
        for sl in slides:
            fpath = slides_dir / sl["filename"]
            if not fpath.is_file():
                continue
            r = extract_slide_with_vlm(fpath, model=chosen)
            entry = dict(sl)
            entry["vlm_model"] = chosen
            entry["vlm_valid"] = r["valid"]
            entry["vlm_strategy"] = r["strategy"]
            entry["vlm_attempts"] = r["attempts"]
            entry["vlm_data"] = r["data"]
            results.append(entry)
            if log:
                log(f"VLM {fpath.name}: valid={r['valid']} ({r['strategy']})")
    finally:
        unload_model(chosen)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results
