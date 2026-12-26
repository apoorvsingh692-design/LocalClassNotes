"""Generate cognitive-science-backed, Claude-quality study notes locally via Ollama.

Design principles grounded in learning research:
- Levels of Processing & Elaborative Interrogation (Craik & Lockhart; explain *why* & *how*)
- Cornell Note-Taking Structure (summary + structured body + recall cues)
- Retrieval Practice / Testing Effect (Roediger & Karpicke; active self-test Q&A)
- Contrastive Learning & Cognitive Load Theory (tables, pitfalls, chunked sections)
- Proper LaTeX math ($...$ and $$...$$) rendered locally offline by KaTeX
"""
from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import time
from typing import Any

import requests

from pathlib import Path

from app.code_check import annotate_code, verify_arithmetic
from app.graphs import insert_graphs
from app.slide_filter import filter_and_dedupe_slides

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

# Context budget. Source text, instructions and the answer all share num_ctx.
NUM_CTX = max(8192, int(os.environ.get("OLLAMA_NUM_CTX", "8192")))
MAX_OUTPUT_TOKENS = 3000
CHARS_PER_TOKEN = 3  # deliberately conservative
MAX_SOURCE_CHARS = (NUM_CTX - MAX_OUTPUT_TOKENS - 1200) * CHARS_PER_TOKEN
VERIFY_NOTES = os.environ.get("LCN_VERIFY", "1") != "0"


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
) -> str:
    """Interleave OCR'd slide text with matching transcript segments by timestamp.

    Never truncates: long sources are split by _split_source instead.
    """
    def spoken(seg: dict[str, Any]) -> str:
        return f"[{fmt_ts(seg.get('start', 0))}] {(seg.get('text') or '').strip()}"

    segs_all = [s for s in transcript if (s.get("text") or "").strip()]
    if not slides:
        return "\n".join(spoken(s) for s in segs_all)

    parts: list[str] = []
    ordered = sorted(slides, key=lambda x: x.get("timestamp_start", 0))
    for i, sl in enumerate(ordered):
        t_start = sl.get("timestamp_start", 0)
        # Each segment belongs to exactly one slide, including speech before the first one.
        low = t_start - 2 if i else float("-inf")
        high = ordered[i + 1].get("timestamp_start", 0) - 2 if i + 1 < len(ordered) else float("inf")
        block = [f"\n### Slide {sl.get('slide_id', i + 1)} [{fmt_ts(t_start)}]"]
        ocr_text = (sl.get("ocr", {}).get("quick_text") or "").strip()
        if ocr_text:
            block.append(f"On-screen slide OCR (may contain minor OCR noise):\n{ocr_text[:1500]}")
        lines = [spoken(s) for s in segs_all if low <= s.get("start", 0) < high]
        if lines:
            block.append("Tutor transcript:\n" + "\n".join(lines))
        parts.append("\n".join(block))
    return "\n".join(parts).strip()


def _split_source(text: str, limit: int) -> list[str]:
    """Split into pieces of at most `limit` characters without dropping anything."""
    parts: list[str] = []
    buf = ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            cut = line.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if buf:
                parts.append(buf)
                buf = ""
            parts.append(line[:cut])
            line = line[cut:]
        if buf and len(buf) + len(line) > limit:
            parts.append(buf)
            buf = ""
        buf += line
    if buf.strip():
        parts.append(buf)
    return parts


def _normalize_latex(text: str) -> str:
    """Clean stray wrappers, normalize plot fences, slide links, and LaTeX for KaTeX."""
    # Never leave prose trapped inside ```markdown ... ``` fenced blocks
    text = re.sub(r"```(?:markdown|md)\s*\n([\s\S]*?)```", lambda m: m.group(1).strip(), text)
    # Normalize ```plot JSON / ````plot -> ```plot (and fix truncated closing backtick after plot JSON)
    text = re.sub(r"`{3,4}(?:plot|plotly)(?:\s+(?:json|JSON))?\s*\n", "```plot\n", text)
    text = re.sub(r"(```plot\s*\n\{[^\n]+\})\s*\n`{1,4}(?!`)", r"\1\n```", text)
    # Strip ugly "(image: frame_0001.jpg)" leaked into headings and convert to inline figure below
    def _fix_slide_heading(m: re.Match[str]) -> str:
        heading = m.group(1).rstrip()
        fname = m.group(2).strip()
        return f"{heading}\n\n![Slide snapshot](slide:{fname})"
    text = re.sub(r"^(#{2,4}\s+.*?)\s*\(image:\s*([^)\s]+)\)\s*$", _fix_slide_heading, text, flags=re.M)
    # Convert \[ ... \] -> $$ ... $$
    text = re.sub(r"\\\[\s*(.*?)\s*\\\]", lambda m: f"\n\n$$\n{m.group(1).strip()}\n$$\n\n", text, flags=re.S)
    # Convert \( ... \) -> $ ... $
    text = re.sub(r"\\\(\s*(.*?)\s*\\\)", lambda m: f"${m.group(1).strip()}$", text, flags=re.S)
    # Unwrap backticked inline math like `$w$` -> $w$ so KaTeX actually renders it
    text = re.sub(r"`(\$[^`\n]+\$)`", r"\1", text)
    # Clean accidental double-blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _clean_notes(text: str) -> str:
    """Remove chatbot sign-offs and trailing rules."""
    text = re.sub(
        r"(?im)^\s*(?:feel free to|let me know if|i hope (?:this|these)|happy studying)\b.*$", "", text
    )
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return re.sub(r"(?:\n+---)+$", "", text)


def _distinct_slides(slides: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop a slide when the next one has nearly the same text (keeps the fuller, later one)."""
    valid = [s for s in slides if s.get("filename")]
    text = lambda s: (s.get("ocr", {}).get("quick_text") or "").strip()
    return [
        s for i, s in enumerate(valid)
        if i + 1 == len(valid) or len(text(s)) < 20
        or difflib.SequenceMatcher(None, text(s), text(valid[i + 1])).ratio() < 0.92
    ]


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[^\W\d_]{4,}", text.lower())}


_TIMESTAMP_TITLE_RE = re.compile(
    r"^(?:class|meeting|workshop|mathematics|computer science|physics|machine learning|online class session)\s+"
    r"\d{1,2}\s+[a-z]{3},\s+\d{1,2}:\d{2}\s*(?:am|pm)$",
    re.I,
)


def _is_generic_title(title: str) -> bool:
    t = (title or "").strip()
    return not t or bool(_TIMESTAMP_TITLE_RE.match(t)) or t.lower() in {"class session", "online class session", "index"}


def _place_slides(
    notes: str,
    transcript: list[dict[str, Any]],
    slides: list[dict[str, Any]],
    slides_dir: Path | None = None,
    max_slides: int = 8,
) -> tuple[str, dict[str, Any]]:
    """Curate, crop, and place 5-10 best slides beside matching sections.

    Never emits an '## Other slides' dump and never inserts broken/missing files.
    """
    report: dict[str, Any] = {"input": len(slides), "kept": 0, "rejected": []}
    if slides_dir is not None and slides_dir.is_dir():
        chosen, rejected = filter_and_dedupe_slides(slides, slides_dir, max_slides=max_slides, write_cropped=True)
        report["rejected"] = rejected
    else:
        chosen = sorted(_distinct_slides(slides), key=lambda s: s.get("timestamp_start", 0))[:max_slides]

    report["kept"] = len(chosen)
    if not chosen:
        return notes, report

    sections = re.split(r"(?m)^(?=#{2,3} )", notes)
    vocab = [
        set() if i == 0 or "quick check" in sec.split("\n", 1)[0].lower() else _words(sec)
        for i, sec in enumerate(sections)
    ]
    placed: list[list[str]] = [[] for _ in sections]

    body_indices = [i for i in range(1, len(sections)) if "quick check" not in sections[i].split("\n", 1)[0].lower()]
    if not body_indices:
        body_indices = list(range(len(sections)))

    for i, sl in enumerate(chosen):
        start = sl.get("timestamp_start", 0)
        end = chosen[i + 1].get("timestamp_start", 0) if i + 1 < len(chosen) else float("inf")
        said = " ".join((t.get("text") or "") for t in transcript if start <= t.get("start", 0) < end)
        ocr = _words(sl.get("ocr", {}).get("quick_text") or "")
        spoken = _words(said)
        # Prefer human-friendly caption from slide timestamp
        image = f"![Slide at {fmt_ts(start)}](slide:{sl['filename']})"
        # On-screen words count double; cap at 2 images per section to keep flow readable
        scores = [
            (2 * len(ocr & v) + len(spoken & v)) if (i_sec in body_indices and len(placed[i_sec]) < 2) else -1
            for i_sec, v in enumerate(vocab)
        ]
        best = max(range(len(scores)), key=scores.__getitem__)
        if scores[best] >= 2:
            placed[best].append(image)
        else:
            # Place proportionally in the matching timeline section instead of dumping in "Other slides"
            pos = min(len(body_indices) - 1, int((i / max(len(chosen), 1)) * len(body_indices)))
            target_idx = body_indices[pos]
            if len(placed[target_idx]) < 2:
                placed[target_idx].append(image)

    out = [
        sec.rstrip() + "".join(f"\n\n{img}" for img in imgs)
        for sec, imgs in zip(sections, placed)
    ]
    return "\n\n".join(out), report


def _chat(model: str, system: str, user: str, *, temperature: float = 0.2,
          num_predict: int = MAX_OUTPUT_TOKENS, json_mode: bool = False) -> tuple[str, bool]:
    """One Ollama chat call. Returns (text, was_cut_off)."""
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": NUM_CTX, "num_predict": num_predict},
    }
    if json_mode:
        body["format"] = "json"
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json=body, timeout=600)
    resp.raise_for_status()
    data = resp.json()
    text = ((data.get("message") or {}).get("content") or "").strip()
    if not text:
        raise RuntimeError("Ollama returned an empty response")
    return text, data.get("done_reason") == "length"


def _extract_facts(title: str, source: str, model: str) -> str:
    """Long lectures: pull the facts out of every part until they fit in one prompt."""
    while len(source) > MAX_SOURCE_CHARS:
        parts = _split_source(source, MAX_SOURCE_CHARS)
        facts = []
        for i, part in enumerate(parts, 1):
            prompt = (
                f"Part {i}/{len(parts)} of the lecture \"{title}\".\n"
                "List the definitions, explanations, equations (LaTeX), code, examples and warnings "
                "that are in this text, as compact bullets. "
                "Add nothing that is not in the text.\n\n" + part
            )
            facts.append(_chat(model, "You extract facts from lectures.", prompt, num_predict=1200)[0])
        merged = "\n\n".join(facts)
        if len(merged) >= len(source):
            raise RuntimeError("Could not condense this lecture enough for the model")
        source = merged
    return source


def _review_notes(source: str, draft: str, model: str) -> str:
    """Second pass: the model proposes small find/replace corrections; only safe ones apply."""
    if len(source) + len(draft) > (NUM_CTX - 1500) * CHARS_PER_TOKEN:
        return draft
    prompt = (
        "Check the NOTES against the SOURCE. Look for wrong formulas, inconsistent constants, "
        "reversed comparisons, wrong quiz answers, buggy code and claims the source does not support.\n"
        'Reply as JSON: {"fixes":[{"find":"exact text copied from NOTES","replace":"corrected text"}]}. '
        'Reply {"fixes":[]} if nothing is wrong.\n\n'
        f"SOURCE:\n{source}\n\nNOTES:\n{draft}"
    )
    try:
        raw, _ = _chat(model, "You are a strict fact checker.", prompt,
                       temperature=0.0, num_predict=1200, json_mode=True)
        fixes = json.loads(raw).get("fixes", [])[:8]
        for fix in fixes:
            find, repl = fix.get("find"), fix.get("replace")
            if not (isinstance(find, str) and isinstance(repl, str)):
                continue
            # Badly escaped LaTeX in JSON turns into control characters; skip those.
            if len(find) < 8 or not repl.strip() or re.search(r"[\t\r\f\b]", repl):
                continue
            if find.count("\n") != repl.count("\n") or draft.count(find) != 1:
                continue
            draft = draft.replace(find, repl)
    except Exception:
        pass  # the review is optional; keep the draft
    return draft


def _add_graphs(notes: str, model: str, log_out: list[str] | None = None) -> str:
    """Separate pass so the model can concentrate on graphs after the writing is done."""
    headings = re.findall(r"(?m)^#{2,3} (.+)$", notes)
    prompt = (
        "Choose up to 2 places in these NOTES where a graph would genuinely make a formula or concept easier to understand "
        "(e.g., a linear/quadratic function, cost curve, or vectorization speedup comparison). "
        "Graph only formulas that are in the NOTES. Put example numbers in place of constants; "
        "the only variables are x (2d) or x and y (3d). Write expressions like 0.5*(x-2)^2.\n"
        'Reply as JSON: {"graphs":[{"heading":"one of the exact headings","type":"2d","title":"...",'
        '"curves":[{"label":"...","expr":"..."}],"x":[-3,3],"xlabel":"...","ylabel":"...",'
        '"caption":"one sentence on what to notice"}]}. For 3d use "expr", "x", "y", "zlabel". '
        'If no graph would help, reply {"graphs":[]}.\n\n'
        f"HEADINGS: {json.dumps(headings)}\n\nNOTES:\n{notes[:MAX_SOURCE_CHARS]}"
    )
    try:
        reply, _ = _chat(model, "You design accurate teaching graphs.", prompt,
                         temperature=0.0, num_predict=900, json_mode=True)
    except Exception as exc:
        if log_out is not None:
            log_out.append(f"graph call failed: {exc}")
        return notes  # graphs are a bonus; never lose the notes over them
    return insert_graphs(notes, reply, log_out=log_out)


def _fallback_notes(title: str, transcript: list[dict[str, Any]], slides: list[dict[str, Any]], reason: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"> **Local AI notes unavailable:** {reason}. Click **Refresh** after Ollama is ready.",
        "",
        "## Raw Transcript & Slide Timeline",
        "",
    ]
    ctx = build_combined_context(transcript, slides)
    lines.append(ctx if ctx else "_No transcript or slide content captured yet._")
    return "\n".join(lines)


def generate_notes(
    title: str,
    transcript: list[dict[str, Any]],
    slides: list[dict[str, Any]],
    model: str | None = None,
    extra_instructions: str = "",
    slides_dir: Path | None = None,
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
            "graph_log": [],
            "arithmetic_fixes": [],
            "slide_report": {"input": len(slides), "kept": 0, "rejected": []},
        }

    system_prompt = (
        "You write crisp, textbook-quality study notes from a lecture recording.\n"
        "Structure & style:\n"
        "- Short, clear paragraphs in plain English — talk to one smart student, no filler or fluff.\n"
        "- Numbered logical sections (`## 1. ...`, `## 2. ...`) in teaching order, not slide by slide.\n"
        "- Use concise Markdown tables for: (a) source data/examples, (b) notation (`| Symbol | Meaning | In the example |`), "
        "and (c) parameter/term effects with real units when present (`| Term | Effect |`).\n"
        "- Give concrete worked examples with exact step-by-step arithmetic; compare predicted vs. actual values when given.\n"
        "- Use short, sharp callouts only when genuinely helpful: `> **Read it carefully:** ...`, `> **Name check:** ...`, "
        "`> **Common mistake:** ...`, or `> **Extra explanation:** ...` (for brief background not explicitly in the source).\n"
        "Accuracy rules:\n"
        "- Use only what the source says. Never mention a topic in the overview unless a body section covers it.\n"
        "- Keep one set of symbols and constants throughout; double-check every arithmetic step.\n"
        "- Code must be complete and runnable: include required imports and define EVERY helper function you call.\n"
        "- Fix obvious speech-to-text and OCR typos from context.\n"
        "- Check every Quick Check answer strictly against the source material.\n"
        "Formatting rules:\n"
        "- Clean Markdown, not wrapped in a ```markdown fence. Explain each idea once.\n"
        "- Math in LaTeX: inline `$...$`, display `$$ ... $$`, never inside backticks.\n"
        "- Text only: no images, image links, graphs or plot blocks. The app adds slides and graphs itself.\n"
        "- No greetings, sign-offs or offers of more help."
    )

    try:
        source = _extract_facts(title, combined, chosen)
        title_line = (
            "- Start with `# <Clear Topic Title>` derived from the lecture's actual subject (never a date/time like 'Class 26 Dec')."
            if _is_generic_title(title)
            else f"- Start with `# {title}`."
        )
        user_prompt = f"""Write study notes for this lecture.

{title_line}
- Follow with a 2-sentence overview blockquote mentioning ONLY topics actually covered in your body sections.
- Use numbered sections (`## 1. ...`, `## 2. ...`) in natural learning order.
- Include tables for data/notation/parameter-effects (with units when present).
- For each concept: intuition, exact formula (`$$ ... $$`), meaning of symbols, and a worked numerical example (`### Worked example`) when numbers appear in the source.
- Include complete, runnable code blocks with imports and helper function definitions for any lab/code shown.
- Highlight subtle traps or terminology distinctions with brief callouts (`> **Read it carefully:** ...`, `> **Name check:** ...`).
- End with `## Quick Check`: 4 tight, concrete questions (values, meaning of a term, a calculation, or a code line) as **Q1:** ... **A1:** ...

SOURCE MATERIAL:
---
{source}
---
"""
        if extra_instructions.strip():
            user_prompt += f"\nAdditional user focus: {extra_instructions.strip()}\n"

        text, cut_off = _chat(chosen, system_prompt, user_prompt)
        text = re.sub(r"^```(?:markdown|md)\s*", "", text)
        if text.count("```") % 2:  # stray closing fence from a removed wrapper
            text = re.sub(r"\s*```$", "", text).strip()
        # Graphs and images made up by the model are the main source of broken notes.
        text = re.sub(r"(?ms)^[ \t]*`{3,4}(?:plot|plotly)\b.*?^[ \t]*`{3,4}[ \t]*$", "", text)
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
        if VERIFY_NOTES:
            text = _review_notes(source, text, chosen)
        text = _clean_notes(_normalize_latex(text))
        # Deterministic Python arithmetic verification (fixes errors like 163.6 -> 173.6)
        text, arithmetic_fixes = verify_arithmetic(text)
        text = annotate_code(text)
        if not text.startswith("#"):
            text = f"# {title}\n\n{text}"
        if cut_off:
            text += "\n\n> **Note:** the model hit its length limit, so these notes may end early."
        graph_log: list[str] = []
        text = _add_graphs(text, chosen, log_out=graph_log)
        text, slide_report = _place_slides(text, transcript, slides, slides_dir=slides_dir)
        # Extract topic title from generated `# Title`
        first_line = text.splitlines()[0].strip() if text else ""
        suggested_title = first_line[2:].strip() if first_line.startswith("# ") else title
        return {
            "model": chosen,
            "ok": True,
            "markdown": text,
            "error": None,
            "suggested_title": suggested_title,
            "graph_log": graph_log,
            "arithmetic_fixes": arithmetic_fixes,
            "slide_report": slide_report,
        }
    except Exception as exc:
        return {
            "model": chosen,
            "ok": False,
            "markdown": _fallback_notes(title, transcript, slides, str(exc)),
            "error": str(exc),
            "graph_log": [],
            "arithmetic_fixes": [],
            "slide_report": {"input": len(slides), "kept": 0, "rejected": []},
        }


# Long lectures are handled inside generate_notes; this name is kept for existing callers.
generate_notes_hierarchical = generate_notes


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
