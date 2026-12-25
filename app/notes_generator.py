"""Generate cognitive-science-backed, Claude-quality study notes locally via Ollama.

Design principles grounded in learning research:
- Levels of Processing & Elaborative Interrogation (Craik & Lockhart; explain *why* & *how*)
- Cornell Note-Taking Structure (summary + structured body + recall cues)
- Retrieval Practice / Testing Effect (Roediger & Karpicke; active self-test Q&A)
- Contrastive Learning & Cognitive Load Theory (tables, pitfalls, chunked sections)
- Proper LaTeX math ($...$ and $$...$$) rendered locally offline by KaTeX
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from typing import Any

import requests

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")


def fmt_ts(seconds: float | int | None) -> str:
    s = max(0, int(seconds or 0))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def list_ollama_models(timeout: int = 3) -> list[str]:
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=timeout)
        r.raise_for_status()
        data = r.json()
        return [m["name"] for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


def ensure_ollama_running(wait_sec: float = 12.0) -> bool:
    """If local Ollama server isn't responding, start `ollama serve` silently."""
    if list_ollama_models(timeout=2):
        return True
    try:
        kwargs: dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        subprocess.Popen(["ollama", "serve"], **kwargs)
    except Exception:
        return False

    deadline = time.time() + wait_sec
    while time.time() < deadline:
        if list_ollama_models(timeout=2):
            return True
        time.sleep(0.5)
    return False


def pick_model(preferred: str | None = None) -> str:
    models = list_ollama_models()
    if preferred and (not models or preferred in models):
        return preferred
    if DEFAULT_MODEL in models:
        return DEFAULT_MODEL
    qwen = sorted([m for m in models if "qwen" in m.lower()], reverse=True)
    if qwen:
        return qwen[0]
    if models:
        return models[0]
    return preferred or DEFAULT_MODEL


def unload_ollama_models() -> None:
    """Release GPU memory held by Ollama before Whisper runs (best effort)."""
    try:
        for m in requests.get(f"{OLLAMA_BASE}/api/ps", timeout=2).json().get("models", []):
            requests.post(f"{OLLAMA_BASE}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=10)
    except Exception:
        pass


def build_combined_context(
    transcript: list[dict[str, Any]],
    slides: list[dict[str, Any]],
    max_chars: int = 24000,
) -> str:
    """Interleave OCR'd slide text with matching transcript segments by timestamp."""
    parts: list[str] = []

    if slides:
        sorted_slides = sorted(slides, key=lambda x: x.get("timestamp_start", 0))
        for i, sl in enumerate(sorted_slides):
            t_start = sl.get("timestamp_start", 0)
            t_next = (
                sorted_slides[i + 1].get("timestamp_start", float("inf"))
                if i + 1 < len(sorted_slides)
                else float("inf")
            )
            ocr_text = (sl.get("ocr", {}).get("quick_text") or "").strip()
            slide_id = sl.get("slide_id", i + 1)
            header = f"\n### Slide {slide_id} [{fmt_ts(t_start)}]"
            block = [header]
            if ocr_text:
                block.append(f"On-screen slide OCR (may contain minor OCR noise):\n{ocr_text[:900]}")
            segs = [
                seg for seg in transcript
                if t_start - 2 <= seg.get("start", 0) < t_next
            ]
            if segs:
                spoken = " ".join(
                    f"[{fmt_ts(seg.get('start', 0))}] {(seg.get('text') or '').strip()}"
                    for seg in segs
                )
                block.append(f"Tutor transcript:\n{spoken}")
            parts.append("\n".join(block))
    else:
        for seg in transcript:
            txt = (seg.get("text") or "").strip()
            if txt:
                parts.append(f"[{fmt_ts(seg.get('start', 0))}] {txt}")

    combined = "\n".join(parts).strip()
    if len(combined) > max_chars:
        head = combined[: int(max_chars * 0.55)]
        tail = combined[-int(max_chars * 0.4):]
        combined = f"{head}\n\n[...middle content truncated for local model context...]\n\n{tail}"
    return combined


def _normalize_latex(text: str) -> str:
    """Clean stray markdown wrappers and normalize LaTeX delimiters for KaTeX."""
    # Never leave prose trapped inside ```markdown ... ``` fenced blocks
    text = re.sub(r"```(?:markdown|md)\s*\n([\s\S]*?)```", lambda m: m.group(1).strip(), text)
    # Convert \[ ... \] -> $$ ... $$
    text = re.sub(r"\\\[\s*(.*?)\s*\\\]", lambda m: f"\n\n$$\n{m.group(1).strip()}\n$$\n\n", text, flags=re.S)
    # Convert \( ... \) -> $ ... $
    text = re.sub(r"\\\(\s*(.*?)\s*\\\)", lambda m: f"${m.group(1).strip()}$", text, flags=re.S)
    # Unwrap backticked inline math like `$w$` -> $w$ so KaTeX actually renders it
    text = re.sub(r"`(\$[^`\n]+\$)`", r"\1", text)
    return text


def _fallback_notes(title: str, transcript: list[dict[str, Any]], slides: list[dict[str, Any]], reason: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"> **Local AI notes unavailable:** {reason}. Click **Refresh** after Ollama is ready.",
        "",
        "## Raw Transcript & Slide Timeline",
        "",
    ]
    ctx = build_combined_context(transcript, slides, max_chars=50000)
    lines.append(ctx if ctx else "_No transcript or slide content captured yet._")
    return "\n".join(lines)


def generate_notes(
    title: str,
    transcript: list[dict[str, Any]],
    slides: list[dict[str, Any]],
    model: str | None = None,
    extra_instructions: str = "",
) -> dict[str, Any]:
    """Call local Ollama API to generate cognitive-science-backed Markdown study notes with LaTeX."""
    ensure_ollama_running()
    chosen = pick_model(model)
    combined = build_combined_context(transcript, slides)
    if not combined:
        return {
            "model": chosen,
            "ok": False,
            "markdown": _fallback_notes(title, transcript, slides, "empty transcript and slides"),
            "error": "No transcript or slide content available.",
        }

    system_prompt = (
        "You are an expert educator and cognitive-science-informed note-taker. "
        "Your notes help students UNDERSTAND and REMEMBER concepts long-term using: "
        "chunking, elaborative interrogation (explaining WHY and HOW, not just WHAT), contrastive comparisons, "
        "clear mental models/analogies, and active retrieval practice questions.\n"
        "Fix obvious speech-to-text or OCR errors from context (e.g., 'cos function' -> 'cost function', "
        "'divisive term' -> 'derivative term', 'temp w' -> 'tmp_w'). Never copy OCR garbage.\n"
        "STRICT FORMATTING RULES:\n"
        "1. Write normal Markdown directly. NEVER wrap prose, headings, bullets, tables, or callouts inside ```markdown code fences.\n"
        "2. Do NOT use ```code``` fences inside Markdown table cells.\n"
        "3. Organize by TOPIC (not fake 'Slide 4 / Slide 5' headings). Only use real timestamps from the transcript.\n"
        "4. Write ALL math in LaTeX: inline math in single dollar signs like $w$, $\\alpha$, $J(w,b)$, "
        "and display equations on their own lines inside $$ ... $$. Do NOT wrap $...$ in backticks and do NOT write plain ASCII like `dJ(w,b)/dw`."
    )

    user_prompt = f"""Write memorable, crystal-clear, textbook-quality study notes for: **{title}**

Follow this exact structure:

# {title}

> **Core Idea (30-Second Summary):** 1–2 crisp sentences capturing the single big mental model of this lecture.

## Mental Model & Intuition
- Plain-English (Feynman-style) intuition or analogy so the concept sticks.
- 2–3 short bullets explaining the *why* behind the math or algorithm.

## Key Terms & Symbols
| Symbol / Term | Plain-English Meaning | Why It Matters |
|---|---|---|
(cover every important symbol/term using clean $...$ LaTeX in the first column — NO backticks around $)

## Core Concepts & Derivations
Break into 3–5 logical **topic-based** `###` subsections with accurate `[MM:SS]` timestamps.
- Put key equations in standalone `$$ ... $$` display blocks using proper LaTeX (`\\frac{{\\partial J(w, b)}}{{\\partial w}}`, etc.).
- Right below every equation, explain **what each piece does** and **why it's there**.
- Put actual code examples in normal standalone ```python blocks (NEVER inside a table cell).
- For side-by-side comparisons (e.g. Assignment vs. Equality, Correct vs. Incorrect update), use a clean Markdown table with short inline text or inline code — NO fenced blocks inside cells.
- Highlight traps or subtle mistakes using a blockquote: `> **Watch Out:** ...`.

## Active Recall Quiz
Write 4 high-value **why / how / what-if** questions. Format each EXACTLY like this:

**Q1:** <question?>
**A1:** <concise, clear answer>

**Q2:** <question?>
**A2:** <concise, clear answer>

## One-Minute Cheat Sheet
3–5 ultra-compact bullets for fast exam review.

---
SOURCE MATERIAL:
{combined}
---

Write the complete Markdown study notes now (raw Markdown only, no outer or inner ```markdown fences):"""
    if extra_instructions.strip():
        user_prompt += f"\n\nAdditional user focus: {extra_instructions.strip()}"

    try:
        resp = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": chosen,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {
                    "temperature": 0.25,
                    "num_ctx": 8192,
                },
            },
            timeout=300,
        )
        resp.raise_for_status()
        text = ((resp.json().get("message") or {}).get("content") or "").strip()
        if not text:
            raise RuntimeError("Ollama returned an empty response")
        text = re.sub(r"^```(?:markdown|md)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
        text = _normalize_latex(text)
        if not text.startswith("#"):
            text = f"# {title}\n\n{text}"
        return {"model": chosen, "ok": True, "markdown": text, "error": None}
    except Exception as exc:
        return {
            "model": chosen,
            "ok": False,
            "markdown": _fallback_notes(title, transcript, slides, str(exc)),
            "error": str(exc),
        }


def extract_anki_cards(markdown: str) -> list[dict[str, str]]:
    """Parse Active Recall Q/A pairs from notes markdown into Anki-friendly cards."""
    import re
    cards: list[dict[str, str]] = []
    # **Q1:** ... **A1:** ...
    pattern = re.compile(
        r"\*\*Q(\d+):\*\*\s*(.+?)\s*\*\*A\1:\*\*\s*(.+?)(?=\n\s*\*\*Q\d+:|\n## |\Z)",
        re.S | re.I,
    )
    for m in pattern.finditer(markdown or ""):
        q = re.sub(r"\s+", " ", m.group(2)).strip()
        a = re.sub(r"\s+", " ", m.group(3)).strip()
        if q and a:
            cards.append({"front": q, "back": a, "tags": "LocalClassNotes"})
    return cards


def notes_to_anki_tsv(markdown: str) -> str:
    """Tab-separated Anki import (Basic note type: Front, Back, Tags)."""
    lines = []
    for c in extract_anki_cards(markdown):
        front = c["front"].replace("\t", " ").replace("\n", "<br>")
        back = c["back"].replace("\t", " ").replace("\n", "<br>")
        lines.append(f"{front}\t{back}\t{c['tags']}")
    return "\n".join(lines) + ("\n" if lines else "")


def _summarize_chunk(title: str, chunk: str, model: str, part: int, total: int) -> str:
    """Map step: summarize one time-slice of the lecture."""
    prompt = (
        f"Summarize part {part}/{total} of the lecture \"{title}\" for study notes.\n"
        "Extract: key claims, definitions, equations (LaTeX $...$ / $$...$$), pitfalls, and 1-2 quiz Q/A.\n"
        "Be concise. Raw Markdown only.\n\n"
        f"{chunk[:6000]}"
    )
    try:
        resp = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "You are a precise lecture note assistant."},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.2, "num_ctx": 4096},
            },
            timeout=180,
        )
        resp.raise_for_status()
        return ((resp.json().get("message") or {}).get("content") or "").strip()
    except Exception as exc:
        return f"(Part {part} summary failed: {exc})"


def generate_notes_hierarchical(
    title: str,
    transcript: list[dict[str, Any]],
    slides: list[dict[str, Any]],
    model: str | None = None,
    extra_instructions: str = "",
    chunk_chars: int = 12000,
) -> dict[str, Any]:
    """For long lectures: map-reduce summaries then final structured notes."""
    ensure_ollama_running()
    chosen = pick_model(model)
    combined = build_combined_context(transcript, slides, max_chars=200000)
    if len(combined) <= 22000:
        return generate_notes(title, transcript, slides, model=chosen, extra_instructions=extra_instructions)

    parts: list[str] = []
    buf: list[str] = []
    size = 0
    for line in combined.splitlines(keepends=True):
        if size + len(line) > chunk_chars and buf:
            parts.append("".join(buf))
            buf = [line]
            size = len(line)
        else:
            buf.append(line)
            size += len(line)
    if buf:
        parts.append("".join(buf))
    if len(parts) < 2:
        return generate_notes(title, transcript, slides, model=chosen, extra_instructions=extra_instructions)

    partials = []
    for i, part in enumerate(parts, 1):
        partials.append(_summarize_chunk(title, part, chosen, i, len(parts)))
    merged_parts = []
    for i, s in enumerate(partials, 1):
        merged_parts.append("### Part %d summary\n%s" % (i, s))
    merged_context = "\n\n---\n\n".join(merged_parts)
    fake_tr = [{"start": 0, "text": merged_context[:50000]}]
    extra = (extra_instructions + "\n" if extra_instructions else "") + (
        "Source material is pre-summarized parts of a long lecture. "
        "Synthesize into ONE coherent study note set; dedupe repeated points."
    )
    return generate_notes(title, fake_tr, [], model=chosen, extra_instructions=extra)
