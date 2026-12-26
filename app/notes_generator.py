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


def _escape_currency_dollars(text: str) -> str:
    """Escape currency dollar signs (e.g. `($)`, `$1000's`, `$80,000`, `$100`) before math rendering.

    Skips fenced code blocks, inline code, display math (`$$...$$`), and real LaTeX inline formulas.
    """
    stashed: list[str] = []

    def _stash(m: re.Match[str]) -> str:
        stashed.append(m.group(0))
        return f"\x00CUR{len(stashed) - 1}\x00"

    # Protect fenced code blocks, display math, and inline code
    out = re.sub(r"```[\s\S]*?```", _stash, text)
    out = re.sub(r"\$\$[\s\S]*?\$\$", _stash, out)
    out = re.sub(r"`[^`\n]+`", _stash, out)

    # Escape currency symbol in parentheses like `Price ($)`
    out = re.sub(r"(?<!\\)\(\$\)", r"(\\$)", out)

    # Escape `$` before comma-formatted amounts like `$80,000`, `$4,000`, `$1,000.50`
    out = re.sub(r"(?<!\\)\$(\d{1,3}(?:,\d{3})+(?:\.\d+)?)(?![\w\\^_]*\$)", r"\\$\1", out)

    # Escape `$` before amounts like `$1000's`, `$100`, `$100/sq ft`, `$100 per`, `$100.`
    # Only when NOT part of an inline math span like `$0.1 \cdot d$`, `$0.1$`, or `$10 + 5$`.
    def _esc_amt(m: re.Match[str]) -> str:
        after = m.string[m.end():]
        # If followed by a space and a math operator/backslash before any closing `$`, treat as math.
        if re.match(r"^\s+(?:\\[a-zA-Z]+|[+\-*/=<>^_])", after):
            return m.group(0)
        return f"\\${m.group(1)}"

    out = re.sub(
        r"(?<!\\)\$(\d+(?:\.\d+)?)(?='s\b|[kKMB]\b|/\w|\s+(?:per|each|dollars?|USD|thousand|million|billion)\b|[.,;:!?)]?(?:\s|$))",
        _esc_amt,
        out,
    )

    for i, raw in enumerate(stashed):
        out = out.replace(f"\x00CUR{i}\x00", raw)
    return out


_TIMING_VALUE_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?)\s*(?:ms|msec|milliseconds?|secs?|seconds?|µs|us|microseconds?|ns|nanoseconds?)\b",
    re.I,
)


def _strip_ungrounded_timings(prose: str, vlm_data: dict[str, Any] | None) -> tuple[str, list[str]]:
    """Remove any timing numbers in prose that do not appear in the slide's captured output.

    Preserves fenced code blocks and valid timings that match the captured output.
    """
    allowed_nums: set[str] = set()
    if isinstance(vlm_data, dict):
        sources: list[str] = [str(x) for x in (vlm_data.get("output") or [])]
        for cb in vlm_data.get("code_blocks") or []:
            if isinstance(cb, dict) and cb.get("output"):
                sources.append(str(cb["output"]))
        for s in sources:
            for nm in re.findall(r"\d+(?:\.\d+)?", s):
                allowed_nums.add(nm)
                # Normalize trailing zeros for float comparison
                try:
                    allowed_nums.add(f"{float(nm):.6f}".rstrip("0").rstrip("."))
                except ValueError:
                    pass

    removed: list[str] = []

    def _is_allowed(num_str: str) -> bool:
        if num_str in allowed_nums:
            return True
        try:
            norm = f"{float(num_str):.6f}".rstrip("0").rstrip(".")
            return norm in allowed_nums
        except ValueError:
            return False

    def _clean_paragraph(para: str) -> str:
        # Leave code blocks, tables, headings, and image links untouched
        s = para.strip()
        if not s or s.startswith(("```", "|", "#", "![", ">")):
            return para
        sentences = re.split(r"(?<=[.!?])\s+", para)
        kept_sents: list[str] = []
        for sent in sentences:
            bad = [m.group(0) for m in _TIMING_VALUE_RE.finditer(sent) if not _is_allowed(m.group("num"))]
            if not bad:
                kept_sents.append(sent)
                continue
            # Try removing just the ungrounded comparison clause first (e.g. ", compared to 484.7167 milliseconds ...")
            trimmed = re.sub(
                r",?\s*(?:compared to|versus|vs\.?|instead of|rather than|while the .*?took)\s+.*?(?:"
                + r"|".join(re.escape(b) for b in bad)
                + r").*?(?=[.!?](?:\s|$)|$)",
                "",
                sent,
                flags=re.I,
            )
            still_bad = [m.group(0) for m in _TIMING_VALUE_RE.finditer(trimmed) if not _is_allowed(m.group("num"))]
            if trimmed != sent and not still_bad and trimmed.strip():
                kept_sents.append(trimmed.strip())
                removed.extend(bad)
            else:
                removed.extend(bad)
        return " ".join(kept_sents)

    paras = prose.split("\n\n")
    cleaned_paras = [p for p in (_clean_paragraph(p) for p in paras) if p.strip()]
    return "\n\n".join(cleaned_paras), removed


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
    # Escape currency dollar signs before KaTeX rendering
    text = _escape_currency_dollars(text)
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


def _plan_topics(title: str, transcript: list[dict[str, Any]], slides: list[dict[str, Any]], model: str) -> tuple[str, list[dict[str, Any]]]:
    """Step 1: List every distinct topic and worked example found in the slides and transcript."""
    total_end = int(max((s.get("end", s.get("start", 0)) for s in transcript), default=0))
    if not total_end:
        total_end = int(max((s.get("timestamp_start", 0) for s in slides), default=60))

    # Build compact timestamped index so the whole lecture fits in one planning call
    index_lines: list[str] = []
    for sl in sorted(slides, key=lambda x: x.get("timestamp_start", 0)):
        ts = int(sl.get("timestamp_start", 0))
        ocr_short = (sl.get("ocr", {}).get("quick_text") or "").replace("\n", " ")[:140]
        if ocr_short:
            index_lines.append(f"[SLIDE {fmt_ts(ts)} / {ts}s] {ocr_short}")
    step = max(1, len(transcript) // 35) if len(transcript) > 35 else 1
    for seg in transcript[::step]:
        ts = int(seg.get("start", 0))
        txt = (seg.get("text") or "").strip()[:140]
        if txt:
            index_lines.append(f"[SPEECH {fmt_ts(ts)} / {ts}s] {txt}")
    index_text = "\n".join(sorted(index_lines, key=lambda l: int(re.search(r"/ (\d+)s\]", l).group(1)) if re.search(r"/ (\d+)s\]", l) else 0))

    prompt = (
        "List every distinct topic taught in this lecture in chronological order, plus a concise topic title.\n"
        f"Lecture spans 0s to {total_end}s.\n"
        'Reply strictly as JSON: {"title":"...","topics":[{"name":"...","start_ts":0,"end_ts":180,"has_worked_example":true}]}.\n'
        "Use 3 to 6 non-overlapping topics covering the ENTIRE lecture from 0s to end.\n\n"
        f"LECTURE INDEX:\n{index_text[:MAX_SOURCE_CHARS]}"
    )
    try:
        raw, _ = _chat(model, "You outline lectures accurately.", prompt, temperature=0.0, num_predict=800, json_mode=True)
        parsed = json.loads(raw)
        suggested = str(parsed.get("title") or title).strip()
        raw_topics = parsed.get("topics") or []
        topics: list[dict[str, Any]] = []
        for i, tp in enumerate(raw_topics[:6]):
            name = str(tp.get("name") or "").strip()
            if not name:
                continue
            st = max(0, int(tp.get("start_ts", 0)))
            en = int(tp.get("end_ts", total_end))
            if en <= st:
                en = min(total_end, st + max(30, total_end // max(len(raw_topics), 1)))
            topics.append({
                "name": name,
                "start_ts": st,
                "end_ts": en,
                "has_worked_example": bool(tp.get("has_worked_example", False)),
            })
        if topics:
            # Ensure end covers the whole lecture
            topics[0]["start_ts"] = 0
            topics[-1]["end_ts"] = max(topics[-1]["end_ts"], total_end + 1)
            for i in range(len(topics) - 1):
                if topics[i]["end_ts"] > topics[i + 1]["start_ts"]:
                    topics[i]["end_ts"] = topics[i + 1]["start_ts"]
            return suggested, topics
    except Exception:
        pass

    # Deterministic fallback: single topic spanning the lecture
    return title, [{"name": title, "start_ts": 0, "end_ts": total_end + 1, "has_worked_example": False}]


def _slice_source(
    transcript: list[dict[str, Any]],
    slides: list[dict[str, Any]],
    start_ts: int,
    end_ts: int,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract only the transcript and slides belonging to [start_ts, end_ts)."""
    sec_tr = [s for s in transcript if start_ts <= s.get("start", 0) < end_ts]
    sec_sl = [s for s in slides if start_ts <= s.get("timestamp_start", 0) < end_ts]
    ctx = build_combined_context(sec_tr, sec_sl)
    return ctx, sec_sl


def _write_section(
    section_num: int,
    topic: dict[str, Any],
    section_source: str,
    section_slides: list[dict[str, Any]],
    model: str,
    extra_instructions: str = "",
) -> str:
    """Step 2: Write ONE section using ONLY that section's transcript and slide text."""
    system = (
        "You write crisp, accurate textbook-style notes for ONE section of a lecture.\n"
        "- Use ONLY what is in this section's SOURCE.\n"
        "- NEVER invent program output or timing numbers that are not explicitly in the SOURCE.\n"
        "- Explain every slide attached to this section.\n"
        "- Write short clear paragraphs, tables for notation/data/parameter-effects (with units if present), "
        "and a step-by-step `### Worked example` if the source works through numbers.\n"
        "- Math in LaTeX (`$...$`, `$$ ... $$`, never inside backticks).\n"
        "- Include imports and full definitions in Python code blocks; if a function is called but its body "
        "is NOT in the source, do NOT fake its output.\n"
        "- No image links, no plot blocks, no greetings, no repetition."
    )
    slide_list = "\n".join(
        f"- Slide at {fmt_ts(s.get('timestamp_start', 0))}: {(s.get('ocr', {}).get('quick_text') or '').replace(chr(10), ' ')[:120]}"
        for s in section_slides
    ) or "(no slides in this section)"
    worked_hint = (
        "This section contains a worked example — show EVERY step and double-check the arithmetic.\n"
        if topic.get("has_worked_example")
        else ""
    )
    if len(section_source) > MAX_SOURCE_CHARS:
        section_source = _extract_facts(topic["name"], section_source, model)
    user = (
        f"Write section `## {section_num}. {topic['name']}`.\n"
        f"{worked_hint}"
        f"Slides to explain in this section:\n{slide_list}\n\n"
        f"SECTION SOURCE ({fmt_ts(topic['start_ts'])}-{fmt_ts(topic['end_ts'])}):\n---\n{section_source}\n---\n"
    )
    if extra_instructions.strip():
        user += f"\nAdditional focus: {extra_instructions.strip()}\n"

    text, _ = _chat(model, system, user, temperature=0.2, num_predict=1400)
    text = re.sub(r"^```(?:markdown|md)\s*", "", text)
    if text.count("```") % 2:
        text = re.sub(r"\s*```$", "", text).strip()
    text = re.sub(r"(?ms)^[ \t]*`{3,4}(?:plot|plotly)\b.*?^[ \t]*`{3,4}[ \t]*$", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = _clean_notes(_normalize_latex(text))
    if not text.lstrip().startswith(f"## {section_num}."):
        text = re.sub(r"^#{1,3}\s+[^\n]+\n*", "", text.strip(), count=1)
        text = f"## {section_num}. {topic['name']}\n\n{text.strip()}"
    # Attach this section's curated slides right below its body
    for sl in section_slides:
        text += f"\n\n![Slide at {fmt_ts(sl.get('timestamp_start', 0))}](slide:{sl['filename']})"
    return text.strip()


def _dedupe_worked_examples(markdown: str) -> str:
    """Remove duplicate `### Worked example` blocks with nearly identical content."""
    parts = re.split(r"(?m)^(?=###\s+Worked\s+[Ee]xample)", markdown)
    if len(parts) <= 2:
        return markdown
    seen: list[str] = []
    kept = [parts[0]]
    for part in parts[1:]:
        body = part.split("\n## ", 1)[0]
        norm = re.sub(r"\s+", " ", body.lower())[:500]
        if any(difflib.SequenceMatcher(None, norm, prev).ratio() > 0.72 for prev in seen):
            # Preserve any following ## section that got attached after the duplicate
            if "\n## " in part:
                kept.append("## " + part.split("\n## ", 1)[1])
            continue
        seen.append(norm)
        kept.append(part)
    return "".join(kept)


def _fix_and_ground_quiz(notes: str, source: str, model: str) -> str:
    """Fix broken quiz numbering (`1. **Q1:**` -> `**Q1:**`) and drop unsupported questions."""
    prompt = (
        "Write a `## Quick Check` section of 3 to 4 concrete questions strictly answered by the SOURCE below. "
        "Drop any question the SOURCE does not clearly answer.\n"
        "Format EXACTLY as (NO numbered list prefix, NO bullet prefix):\n"
        "**Q1:** <question>\n"
        "**A1:** <answer grounded in SOURCE>\n\n"
        "**Q2:** <question>\n"
        "**A2:** <answer grounded in SOURCE>\n\n"
        f"SOURCE:\n{source[:MAX_SOURCE_CHARS]}"
    )
    try:
        quiz, _ = _chat(model, "You write source-grounded quiz questions.", prompt, temperature=0.1, num_predict=700)
        quiz = re.sub(r"(?m)^(?:\d+\.\s+|[-*]\s+)+\*\*(Q\d+:)\*\*", r"**\1**", quiz)
        quiz = re.sub(r"(?m)^(?:\d+\.\s+|[-*]\s+)+\*\*(A\d+:)\*\*", r"**\1**", quiz)
        # Re-number cleanly Q1..Qn
        q_idx = 0
        out_lines = []
        for line in quiz.splitlines():
            qm = re.match(r"^\*\*Q\d+\s*:\*\*\s*(.+)$", line.strip())
            am = re.match(r"^\*\*A\d+\s*:\*\*\s*(.+)$", line.strip())
            if qm:
                q_idx += 1
                out_lines.append(f"**Q{q_idx}:** {qm.group(1).strip()}")
            elif am and q_idx > 0:
                out_lines.append(f"**A{q_idx}:** {am.group(1).strip()}")
            elif line.strip() and not line.strip().lower().startswith("## quick check"):
                out_lines.append(line)
        return "## Quick Check\n\n" + "\n\n".join(l for l in out_lines if l.strip()) if q_idx else ""
    except Exception:
        return ""


def _add_missing_helpers(markdown: str) -> tuple[str, list[str]]:
    """If notes call `my_dot(...)` without defining it, insert a clearly labelled helper definition."""
    added: list[str] = []
    if re.search(r"\bmy_dot\s*\(", markdown) and not re.search(r"\bdef\s+my_dot\s*\(", markdown):
        helper = (
            "\n\n> **Added by LocalClassNotes** *(definition was not visible in the captured slides)*:\n\n"
            "```python\n"
            "def my_dot(a, b):\n"
            "    x = 0\n"
            "    for i in range(a.shape[0]):\n"
            "        x = x + a[i] * b[i]\n"
            "    return x\n"
            "```\n"
        )
        # Insert right before the first code block that calls `my_dot(`
        m = re.search(r"(?m)^```(?:python|py)?\s*\n(?:(?!```)[\s\S])*?\bmy_dot\s*\(", markdown)
        if m:
            markdown = markdown[: m.start()] + helper.lstrip() + "\n" + markdown[m.start() :]
        else:
            markdown = markdown.rstrip() + helper
        added.append("my_dot")
    return markdown, added


def _check_coverage(notes: str, topics: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    """Verify every planned topic and worked example appears in the generated notes."""
    low = notes.lower()
    missing: list[str] = []
    for tp in topics:
        name = tp["name"]
        toks = [w for w in re.findall(r"[a-z]{4,}", name.lower()) if w not in {"with", "from", "into", "part"}]
        if toks and not any(t in low for t in toks):
            missing.append(f"topic '{name}'")
        if tp.get("has_worked_example") and "worked example" not in low:
            missing.append(f"worked example for '{name}'")
    return len(missing) == 0, missing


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
        # 1) Curate slides FIRST (log why every kept/rejected frame passed or failed)
        slide_report: dict[str, Any] = {"input": len(slides), "kept": 0, "kept_reasons": [], "rejected": []}
        if slides_dir is not None and slides_dir.is_dir():
            curated_slides, rejected = filter_and_dedupe_slides(slides, slides_dir, max_slides=8, write_cropped=True)
            slide_report["rejected"] = rejected
        else:
            curated_slides = sorted(_distinct_slides(slides), key=lambda s: s.get("timestamp_start", 0))[:8]
            for s in curated_slides:
                s.setdefault("keep_reason", "distinct slide (no image dir)")
        slide_report["kept"] = len(curated_slides)
        slide_report["kept_reasons"] = [
            {"filename": s.get("filename"), "ts": s.get("timestamp_start", 0), "reason": s.get("keep_reason", "")}
            for s in curated_slides
        ]

        # 2) List every distinct topic and worked example found in slides + transcript
        planned_title, topics = _plan_topics(title, transcript, curated_slides or slides, chosen)
        final_title = planned_title if _is_generic_title(title) else title

        # 3) Write ONE section at a time with ONLY that section's transcript & slides
        section_blocks: list[str] = []
        for idx, topic in enumerate(topics, start=1):
            sec_source, sec_slides = _slice_source(transcript, curated_slides, topic["start_ts"], topic["end_ts"])
            if not sec_source.strip() and not sec_slides:
                continue
            sec_md = _write_section(idx, topic, sec_source, sec_slides, chosen, extra_instructions=extra_instructions)
            section_blocks.append(sec_md)

        # Build concise 2-sentence overview strictly from the written sections
        written_body = "\n\n".join(section_blocks)
        overview_prompt = (
            "Write a crisp 2-sentence overview blockquote (starting with `> `) summarizing ONLY what is "
            "actually covered in these sections. Do not mention any topic not present.\n\n"
            f"{written_body[:MAX_SOURCE_CHARS]}"
        )
        try:
            overview, _ = _chat(chosen, "You summarize accurately in 2 sentences.", overview_prompt, temperature=0.1, num_predict=180)
            overview = overview.splitlines()[0].strip()
            if not overview.startswith(">"):
                overview = f"> {overview}"
        except Exception:
            overview = ""

        # 4) Deduplicate repeated worked examples
        written_body = _dedupe_worked_examples(written_body)

        # 5) Source-grounded Quick Check with clean Q1..QN numbering
        quiz_md = _normalize_latex(_fix_and_ground_quiz(written_body, combined, chosen))

        parts = [f"# {final_title}"]
        if overview:
            parts.append(overview)
        parts.append(written_body)
        if quiz_md:
            parts.append(quiz_md)
        text = "\n\n".join(parts)

        # 6) Recompute arithmetic deterministically & insert labelled missing helper functions
        text, arithmetic_fixes = verify_arithmetic(text)
        text, added_helpers = _add_missing_helpers(text)
        text = annotate_code(text)

        # 7) Optional graph pass (with full rejection/insertion logging)
        graph_log: list[str] = []
        text = _add_graphs(text, chosen, log_out=graph_log)

        # 8) Coverage check: fail loudly if any planned topic or worked example is missing
        coverage_ok, missing_topics = _check_coverage(text, topics)

        return {
            "model": chosen,
            "ok": True,
            "markdown": text,
            "error": None,
            "suggested_title": final_title,
            "topics": topics,
            "coverage_ok": coverage_ok,
            "missing_topics": missing_topics,
            "graph_log": graph_log,
            "arithmetic_fixes": arithmetic_fixes,
            "added_helpers": added_helpers,
            "slide_report": slide_report,
        }
    except Exception as exc:
        return {
            "model": chosen,
            "ok": False,
            "markdown": _fallback_notes(title, transcript, slides, str(exc)),
            "error": str(exc),
            "topics": [],
            "coverage_ok": False,
            "missing_topics": [],
            "graph_log": [],
            "arithmetic_fixes": [],
            "added_helpers": [],
            "slide_report": {"input": len(slides), "kept": 0, "kept_reasons": [], "rejected": []},
        }


# Long lectures are handled inside generate_notes; this name is kept for existing callers.
generate_notes_hierarchical = generate_notes


def _clean_reference_for_writer(vlm_obj: dict[str, Any] | None) -> str:
    """Distill VLM JSON into clean reference data for the section writer.

    Drops panel/column names, crossed_out noise, diagrams, unreadable items, and
    branding/player text so the writer teaches the idea instead of describing the slide.
    """
    if not isinstance(vlm_obj, dict):
        return "(no slide data)"
    noise_re = re.compile(r"stanford\s*online|deeplearning|andrew\s*ng|coursera|last checkpoint", re.I)

    def _keep_lines(items: Any) -> list[str]:
        if not isinstance(items, list):
            return []
        out = []
        for it in items:
            s = str(it).strip()
            if not s or noise_re.search(s):
                continue
            out.append(s)
        return out

    blocks: list[str] = []
    text_items = _keep_lines(vlm_obj.get("text"))
    if text_items:
        blocks.append("Key facts:\n" + "\n".join(f"- {t}" for t in text_items))

    # Include items inside columns WITHOUT leaking the panel headings as content
    col_items: list[str] = []
    for col in vlm_obj.get("columns") or []:
        if isinstance(col, dict):
            col_items.extend(_keep_lines(col.get("items")))
    if col_items:
        blocks.append("Additional items:\n" + "\n".join(f"- {t}" for t in col_items))

    for tbl in vlm_obj.get("tables") or []:
        if isinstance(tbl, dict) and tbl.get("headers"):
            hdr = " | ".join(str(h) for h in tbl["headers"])
            sep = " | ".join("---" for _ in tbl["headers"])
            rows = [" | ".join(str(c) for c in r) for r in (tbl.get("rows") or [])]
            blocks.append("Table:\n| " + hdr + " |\n| " + sep + " |\n" + "\n".join(f"| {r} |" for r in rows))

    formulas = _keep_lines(vlm_obj.get("formulas"))
    if formulas:
        blocks.append("Formulas:\n" + "\n".join(f"- {f}" for f in formulas))

    code = _keep_lines(vlm_obj.get("code"))
    if code and not vlm_obj.get("code_blocks"):
        blocks.append("Verbatim code (reference only; do NOT retype):\n```python\n" + "\n".join(code) + "\n```")

    output = _keep_lines(vlm_obj.get("output"))
    if output and not vlm_obj.get("code_blocks"):
        blocks.append("Captured output from slide (show ONLY this output, never invent timings/results):\n```\n" + "\n".join(output) + "\n```")

    return "\n\n".join(blocks) if blocks else "(no clean reference data)"


_WRITER_SYSTEM = (
    "Teach this idea to a student in short flowing paragraphs: start with the plain idea, "
    "then any formula given in the source with what each symbol means, then one worked example "
    "if the source provides one.\n"
    "Strict rules:\n"
    "- Do NOT write any section title or subheading (NO `##` headings, and NO headings like "
    "'Plain Idea', 'Formula', 'What Each Symbol Means', 'Example', 'Intuition', or 'Summary'). "
    "Write short paragraphs (and simple tables when useful) only — code adds the section title.\n"
    "- Do NOT write, retype, alter, or merge code blocks. If CODE SNIPPETS lists tokens like "
    "`[[CODE:1]]`, `[[CODE:2]]`, place each token on its own line right where your text refers "
    "to that snippet. Never invent missing array elements where the source shows `...`.\n"
    "- When the source gives weights/coefficients with units or real-world meanings, explain EACH "
    "weight and the base/intercept value clearly (e.g., in a compact table or short sentences).\n"
    "- Never invent program output or timings; mention only captured output if present.\n"
    "- Never present a formula or symbol as a definition unless the source actually defines it. "
    "If the source only names a symbol without defining it, say it is introduced without showing its formula here.\n"
    "- Never claim `x_0` or `w_0` is a bias term unless the source explicitly says so; keep bias `b` separate.\n"
    "- Don't describe the slide layout. Don't repeat earlier sections. "
    "Never write out repeated steps; show the first two and the last.\n"
    "- Use SLIDE REFERENCE for exact symbols, numbers, and formulas, and TRANSCRIPT for intuition.\n"
    "- Flag any conflict between reference data and transcript with `> **Conflict:** ...`.\n"
    "- Math in LaTeX: inline `$...$`, display `$$ ... $$`, never inside backticks.\n"
    "- No image links, no plot blocks, no greetings or sign-offs."
)

_BANNED_SUBHEADING_RE = re.compile(
    r"(?im)^#{2,4}\s*(?:\d+\.\s*)?"
    r"(?:plain idea|formula|formulas|what each symbol means|symbols?|example|worked example|"
    r"intuition|summary|key takeaway|notation|notation and formulas|overview)\s*:?\s*$"
)


def _strip_writer_headings_and_code(sec_md: str) -> str:
    """Remove LLM-emitted section/filler headings and retyped code blocks.

    Code owns section titles and verbatim slide code injection.
    """
    # Strip any fenced code blocks the writer emitted (verbatim code is injected by Python)
    out = re.sub(r"```[^\n]*\n[\s\S]*?```", "", sec_md)
    # Strip leading H1/H2 title if writer echoed it
    out = re.sub(r"^\s*#{1,2}\s+[^\n]+\n+", "", out)
    # Strip banned boilerplate subheadings like ### Plain Idea, ### What Each Symbol Means
    out = _BANNED_SUBHEADING_RE.sub("", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def _extract_code_snippets(vlm_data: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return separate code snippet dicts (`label`, `code`, `output`) without merging panels."""
    if not isinstance(vlm_data, dict):
        return []
    blocks = vlm_data.get("code_blocks")
    if isinstance(blocks, list) and blocks:
        return [b for b in blocks if isinstance(b, dict) and (b.get("code") or "").strip()]
    code_lines = [str(c).rstrip() for c in (vlm_data.get("code") or []) if str(c).strip()]
    if not code_lines:
        return []
    out_lines = [str(o).rstrip() for o in (vlm_data.get("output") or []) if str(o).strip()]
    return [{"label": "Slide code", "code": "\n".join(code_lines), "output": "\n".join(out_lines)}]


def _inject_code_snippets(prose: str, snippets: list[dict[str, Any]]) -> str:
    """Replace `[[CODE:k]]` placeholders with each snippet's own verbatim fenced block.

    Any snippet the writer did not place is appended separately (never merged).
    """
    if not snippets:
        return re.sub(r"\[\[CODE:\d+\]\]", "", prose).strip()

    placed: set[int] = set()

    def _render_snippet(snip: dict[str, Any]) -> str:
        parts = []
        label = (snip.get("label") or "").strip()
        if label and label.lower() != "slide code":
            parts.append(f"*{label}:*")
        parts.append("```python\n" + snip["code"].rstrip() + "\n```")
        if (snip.get("output") or "").strip():
            parts.append("**Captured output:**\n\n```\n" + snip["output"].rstrip() + "\n```")
        return "\n\n".join(parts)

    def _repl(m: re.Match[str]) -> str:
        k = int(m.group(1))
        if 1 <= k <= len(snippets):
            placed.add(k)
            return "\n\n" + _render_snippet(snippets[k - 1]) + "\n\n"
        return ""

    out = re.sub(r"\[\[CODE:(\d+)\]\]", _repl, prose)
    missing = [_render_snippet(snippets[k - 1]) for k in range(1, len(snippets) + 1) if k not in placed]
    if missing:
        out = out.rstrip() + "\n\n" + "\n\n".join(missing)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def _merge_vlm_pair_group(group: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge one or more consecutive paired slides into a single section unit.

    Deduplicates reference fields, preserves every transcript line once in order,
    and keeps the final slide image as the representative image for the group.
    """
    if len(group) == 1:
        return dict(group[0])
    last = group[-1]
    merged_vlm: dict[str, Any] = {
        "title": next(((p.get("vlm_data") or {}).get("title") for p in reversed(group) if isinstance(p.get("vlm_data"), dict) and (p.get("vlm_data") or {}).get("title")), ""),
    }
    for key in ("text", "crossed_out", "columns", "tables", "formulas", "code", "output", "diagrams", "unreadable"):
        seen: set[str] = set()
        items: list[Any] = []
        for p in group:
            v = p.get("vlm_data") or {}
            if not isinstance(v, dict):
                continue
            for it in v.get(key) or []:
                sig = json.dumps(it, sort_keys=True, ensure_ascii=False)
                if sig not in seen:
                    seen.add(sig)
                    items.append(it)
        merged_vlm[key] = items

    tr_lines: list[dict[str, Any]] = []
    tr_seen: set[tuple[Any, str]] = set()
    for p in group:
        for l in p.get("transcript_lines") or []:
            sig = (l.get("start"), l.get("text", "").strip())
            if sig not in tr_seen:
                tr_seen.add(sig)
                tr_lines.append(l)

    return {
        "slide_id": last.get("slide_id"),
        "filename": last.get("filename"),
        "merged_from": [p.get("filename") for p in group if p.get("filename")],
        # Image caption & timestamp MUST come from the exact same representative slide as `filename`
        "timestamp_start": last.get("timestamp_start", 0),
        "timestamp_end": last.get("timestamp_end", last.get("timestamp_start", 0)),
        "group_start": group[0].get("timestamp_start", 0),
        "group_end": last.get("timestamp_end", last.get("timestamp_start", 0)),
        "window_start": group[0].get("window_start", 0),
        "window_end": last.get("window_end"),
        "alignment_confidence": "estimated" if any(p.get("alignment_confidence") == "estimated" for p in group) else last.get("alignment_confidence", "unverified_shared_clock"),
        "alignment_note": last.get("alignment_note", ""),
        "vlm_valid": any(p.get("vlm_valid", True) for p in group),
        "vlm_data": merged_vlm,
        "transcript_lines": tr_lines,
    }


def _are_similar_vlm_slides(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Deterministic fallback check: detect consecutive slides teaching the exact same content/code."""
    va = a.get("vlm_data") if isinstance(a.get("vlm_data"), dict) else {}
    vb = b.get("vlm_data") if isinstance(b.get("vlm_data"), dict) else {}
    ca = {re.sub(r"\s+", "", str(c)) for c in (va.get("code") or []) if len(str(c).strip()) >= 8}
    cb = {re.sub(r"\s+", "", str(c)) for c in (vb.get("code") or []) if len(str(c).strip()) >= 8}
    if len(ca) >= 2 and len(cb) >= 2:
        overlap = len(ca & cb) / min(len(ca), len(cb))
        if overlap >= 0.70:
            return True
    ta = _clean_reference_for_writer(va).lower()
    tb = _clean_reference_for_writer(vb).lower()
    if len(ta) > 80 and len(tb) > 80 and difflib.SequenceMatcher(None, ta, tb).ratio() >= 0.65:
        return True
    return False


def _plan_vlm_sections(paired: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    """Plan topic titles, merge consecutive sections that teach the same thing, and assign each example once."""
    summary_lines = []
    for i, p in enumerate(paired, start=1):
        v = p.get("vlm_data") or {}
        t = (v.get("title") or "").strip() if isinstance(v, dict) else ""
        ref = _clean_reference_for_writer(v if isinstance(v, dict) else None)[:300].replace("\n", " ")
        tr_head = " ".join(l["text"] for l in p.get("transcript_lines", [])[:2])[:180]
        summary_lines.append(f"Slide {i}: slide_title={t!r} | ref={ref!r} | speech={tr_head!r}")

    prompt = (
        "Group consecutive slides that teach the SAME concept/code into one section (do NOT split one "
        "idea across duplicate slides). Give each resulting section a clean topic title, and assign each "
        "concrete worked example to ONE section only.\n"
        f"Every slide index 1..{len(paired)} must appear ONCE in `source_indices`, in ascending order.\n"
        'Reply strictly as JSON: {"sections":[{"topic_title":"...","source_indices":[1],"assigned_example":"brief label or empty"}]}.\n\n'
        + "\n".join(summary_lines)
    )
    planned_groups: list[dict[str, Any]] = []
    try:
        raw, _ = _chat(model, "You plan concise textbook sections and merge duplicate slides.", prompt, temperature=0.0, num_predict=700, json_mode=True)
        arr = json.loads(raw).get("sections") or []
        used: set[int] = set()
        for item in arr:
            raw_idxs = item.get("source_indices") or ([item["section"]] if "section" in item else [])
            idxs = sorted({int(x) for x in raw_idxs if 1 <= int(x) <= len(paired) and int(x) not in used})
            if not idxs:
                continue
            # Enforce strictly contiguous runs: split any non-contiguous group like [5, 7] into [5] and [7]
            runs: list[list[int]] = [[idxs[0]]]
            for n in idxs[1:]:
                if n == runs[-1][-1] + 1:
                    runs[-1].append(n)
                else:
                    runs.append([n])
            for run_i, run in enumerate(runs):
                used.update(run)
                planned_groups.append({
                    "topic_title": str(item.get("topic_title") or f"Section {len(planned_groups) + 1}").strip(),
                    "source_indices": run,
                    "assigned_example": str(item.get("assigned_example") or "").strip() if run_i == 0 else "",
                })
        # Ensure no slide index is dropped
        for i in range(1, len(paired) + 1):
            if i not in used:
                planned_groups.append({"topic_title": f"Section {len(planned_groups) + 1}", "source_indices": [i], "assigned_example": ""})
        planned_groups.sort(key=lambda g: g["source_indices"][0])
    except Exception:
        planned_groups = [{"topic_title": f"Section {i + 1}", "source_indices": [i + 1], "assigned_example": ""} for i in range(len(paired))]

    # Deterministic safety pass: merge consecutive groups whose representative slides are clearly identical
    merged: list[dict[str, Any]] = []
    for g in planned_groups:
        if merged:
            prev_last = paired[merged[-1]["source_indices"][-1] - 1]
            curr_first = paired[g["source_indices"][0] - 1]
            if _are_similar_vlm_slides(prev_last, curr_first):
                merged[-1]["source_indices"].extend(g["source_indices"])
                if not merged[-1]["assigned_example"] and g["assigned_example"]:
                    merged[-1]["assigned_example"] = g["assigned_example"]
                continue
        merged.append(g)

    for idx, g in enumerate(merged, start=1):
        g["section"] = idx
    return merged


def _build_vlm_section_prompt(
    idx: int,
    plan: dict[str, Any],
    pair: dict[str, Any],
    earlier_titles: list[str],
    extra_instructions: str = "",
) -> str:
    ref_text = _clean_reference_for_writer(pair.get("vlm_data") if isinstance(pair.get("vlm_data"), dict) else None)
    snippets = _extract_code_snippets(pair.get("vlm_data") if isinstance(pair.get("vlm_data"), dict) else None)
    snip_block = ""
    if snippets:
        lines = []
        for k, sn in enumerate(snippets, 1):
            lines.append(f"[[CODE:{k}]] — {sn.get('label', f'Snippet {k}')}:\n{sn['code'].rstrip()}")
            if (sn.get("output") or "").strip():
                lines.append(f"(Captured output for [[CODE:{k}]]: {sn['output'].rstrip()})")
        snip_block = (
            "\nCODE SNIPPETS (place each `[[CODE:k]]` token on its own line right where your text refers to it; "
            "do NOT retype or merge them):\n" + "\n\n".join(lines) + "\n"
        )
    tr_text = "\n".join(
        f"[{fmt_ts(l.get('aligned_ts', l['start']))}] {l['text']}" for l in pair.get("transcript_lines", [])
    ) or "(No speech matched this window.)"
    earlier_str = ", ".join(earlier_titles) if earlier_titles else "(none yet)"
    ex_line = f"Assigned example for this section: {plan['assigned_example']}\n" if plan.get("assigned_example") else ""
    prompt = (
        f"Write the body paragraphs for section `## {idx}. {plan['topic_title']}` (do NOT repeat the heading).\n"
        f"{ex_line}"
        f"Already covered in earlier sections (do NOT repeat): {earlier_str}\n\n"
        f"SLIDE REFERENCE (use for exact symbols, numbers, formulas, captured output):\n{ref_text}\n"
        f"{snip_block}\n"
        f"TRANSCRIPT:\n{tr_text}\n"
    )
    if extra_instructions.strip():
        prompt += f"\nAdditional focus: {extra_instructions.strip()}\n"
    return prompt


def _write_quiz_from_notes(notes_body: str, model: str) -> str:
    """Final pass: generate a concise Quick Check quiz using ONLY what the finished notes teach."""
    prompt = (
        "Write a `## Quick Check` quiz of 3 to 4 questions answered ONLY by the NOTES below.\n"
        "Format EXACTLY as (no list numbers, no bullets):\n"
        "**Q1:** <question>\n"
        "**A1:** <answer>\n\n"
        "**Q2:** <question>\n"
        "**A2:** <answer>\n\n"
        f"NOTES:\n{notes_body[:MAX_SOURCE_CHARS]}"
    )
    try:
        quiz, _ = _chat(model, "You write concise source-only quiz questions.", prompt, temperature=0.1, num_predict=650)
        quiz = _normalize_latex(quiz)
        quiz = re.sub(r"(?m)^(?:\d+\.\s+|[-*]\s+)+\*\*(Q\d+:)\*\*", r"**\1**", quiz)
        quiz = re.sub(r"(?m)^(?:\d+\.\s+|[-*]\s+)+\*\*(A\d+:)\*\*", r"**\1**", quiz)
        q_idx = 0
        out_lines = []
        for line in quiz.splitlines():
            qm = re.match(r"^\*\*Q\d+\s*:\*\*\s*(.+)$", line.strip())
            am = re.match(r"^\*\*A\d+\s*:\*\*\s*(.+)$", line.strip())
            if qm:
                q_idx += 1
                out_lines.append(f"**Q{q_idx}:** {qm.group(1).strip()}")
            elif am and q_idx > 0:
                out_lines.append(f"**A{q_idx}:** {am.group(1).strip()}")
        return "## Quick Check\n\n" + "\n\n".join(out_lines) if q_idx else ""
    except Exception:
        return ""


def generate_notes_vlm(
    title: str,
    transcript: list[dict[str, Any]],
    slides: list[dict[str, Any]],
    model: str | None = None,
    vlm_model: str | None = None,
    extra_instructions: str = "",
    slides_dir: Path | None = None,
    session_dir: Path | None = None,
    has_original_audio: bool = True,
    log: Any = None,
) -> dict[str, Any]:
    """VLM-first pipeline:

    Slides -> filter & crop -> VLM structured JSON (save + unload) ->
    pair with cleaned transcript by timestamp (each line counted once) ->
    LLM writes 1 section per pair (saving exact input & output per section) ->
    inline slide images beside matching section.
    """
    from app.vlm_extractor import (
        DEFAULT_VLM_MODEL,
        clean_transcript,
        collapse_pause_gaps,
        extract_slides_batch,
        pair_slides_with_transcript,
        unload_model,
    )

    ensure_ollama_running()
    chosen_llm = pick_model(model)
    chosen_vlm = (vlm_model or os.environ.get("OLLAMA_VLM_MODEL") or DEFAULT_VLM_MODEL).strip()

    # 1) Filter & crop slides
    slide_report: dict[str, Any] = {"input": len(slides), "kept": 0, "kept_reasons": [], "rejected": []}
    if slides_dir is not None and slides_dir.is_dir():
        curated_slides, rejected = filter_and_dedupe_slides(slides, slides_dir, max_slides=10, write_cropped=True)
        slide_report["rejected"] = rejected
    else:
        curated_slides = sorted(_distinct_slides(slides), key=lambda s: s.get("timestamp_start", 0))[:10]
    slide_report["kept"] = len(curated_slides)
    slide_report["kept_reasons"] = [
        {"filename": s.get("filename"), "ts": s.get("timestamp_start", 0), "reason": s.get("keep_reason", "")}
        for s in curated_slides
    ]

    # 2) Run VLM on curated slides, save JSON, unload VLM
    sdir = session_dir or (slides_dir.parent if slides_dir else None)
    vlm_cache = (sdir / "slides_vlm.json") if sdir else None
    vlm_slides: list[dict[str, Any]] = []
    if slides_dir is not None and slides_dir.is_dir() and curated_slides:
        vlm_slides = extract_slides_batch(
            curated_slides, slides_dir, out_json=vlm_cache, model=chosen_vlm, log=log
        )
    else:
        vlm_slides = curated_slides
    unload_model(chosen_vlm)

    # 3) Clean Whisper hallucinations; estimate timing only when original audio is missing
    clean_tr, removed_hall = clean_transcript(transcript)
    max_slide_ts = max((s.get("timestamp_end", s.get("timestamp_start", 0)) for s in vlm_slides), default=0)
    max_tr_ts = max((s.get("end", s.get("start", 0)) for s in clean_tr), default=0)
    needs_estimate = (not has_original_audio) and max_slide_ts > 0 and max_tr_ts > max_slide_ts * 1.35
    aligned_tr = collapse_pause_gaps(clean_tr) if needs_estimate else clean_tr

    paired = pair_slides_with_transcript(vlm_slides, aligned_tr, use_build_up_end=True)
    if sdir:
        (sdir / "slides_paired.json").write_text(json.dumps(paired, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4) Plan all sections first (topic titles + assigned examples), then write 1 section per pair
    sections_dir = (sdir / "sections") if sdir else None
    if sections_dir:
        sections_dir.mkdir(parents=True, exist_ok=True)

    section_plans = _plan_vlm_sections(paired, chosen_llm)
    earlier_titles: list[str] = []
    section_mds: list[str] = []
    section_index: list[dict[str, Any]] = []

    for idx, plan in enumerate(section_plans, start=1):
        group_idxs = plan.get("source_indices") or [idx]
        pair = _merge_vlm_pair_group([paired[i - 1] for i in group_idxs if 1 <= i <= len(paired)])
        tr_lines = pair.get("transcript_lines", [])
        tr_joined = "\n".join(f"[{fmt_ts(l.get('aligned_ts', l['start']))}] {l['text']}" for l in tr_lines)
        # Never truncate long slide transcripts — condense every chunk via _extract_facts so every line is sent.
        if len(tr_joined) > MAX_SOURCE_CHARS:
            tr_joined = _extract_facts(plan["topic_title"], tr_joined, chosen_llm)
            pair_for_prompt = dict(pair)
            pair_for_prompt["transcript_lines"] = [{"start": pair["timestamp_start"], "aligned_ts": pair["timestamp_start"], "text": tr_joined}]
        else:
            pair_for_prompt = pair

        user_prompt = _build_vlm_section_prompt(idx, plan, pair_for_prompt, earlier_titles, extra_instructions=extra_instructions)
        sec_md, _ = _chat(chosen_llm, _WRITER_SYSTEM, user_prompt, temperature=0.2, num_predict=1200)
        sec_md = re.sub(r"^```(?:markdown|md)\s*", "", sec_md)
        if sec_md.count("```") % 2:
            sec_md = re.sub(r"\s*```$", "", sec_md).strip()
        # Code owns the section title, slide directly underneath it, and verbatim per-panel code injection
        cleaned_prose = _clean_notes(_normalize_latex(_strip_writer_headings_and_code(sec_md)))
        cleaned_prose, _removed_timings = _strip_ungrounded_timings(cleaned_prose, pair.get("vlm_data"))
        snippets = _extract_code_snippets(pair.get("vlm_data"))
        cleaned_prose = _inject_code_snippets(cleaned_prose, snippets)

        parts_sec = [f"## {idx}. {plan['topic_title']}"]
        if pair.get("filename"):
            parts_sec.append(f"![Slide at {fmt_ts(pair['timestamp_start'])}](slide:{pair['filename']})")
        if cleaned_prose:
            parts_sec.append(cleaned_prose)
        sec_md = "\n\n".join(parts_sec)

        if sections_dir:
            in_path = sections_dir / f"section_{idx:02d}_input.txt"
            out_path = sections_dir / f"section_{idx:02d}_output.md"
            in_path.write_text(f"=== SYSTEM ===\n{_WRITER_SYSTEM}\n\n=== USER ===\n{user_prompt}\n", encoding="utf-8")
            out_path.write_text(sec_md + "\n", encoding="utf-8")
            section_index.append({
                "section": idx,
                "topic_title": plan["topic_title"],
                "assigned_example": plan.get("assigned_example", ""),
                "slide": pair.get("filename"),
                "alignment_confidence": pair["alignment_confidence"],
                "input_file": in_path.name,
                "output_file": out_path.name,
                "transcript_lines": len(tr_lines),
            })
        earlier_titles.append(plan["topic_title"])
        section_mds.append(sec_md)

    if sections_dir:
        (sections_dir / "index.json").write_text(json.dumps(section_index, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5) Title + brief body + final quiz pass (using ONLY what the notes teach)
    final_title = title
    if _is_generic_title(title) and section_plans:
        final_title = section_plans[0]["topic_title"]

    body = "\n\n".join(section_mds)
    quiz_md = _write_quiz_from_notes(body, chosen_llm)
    top_parts = [f"# {final_title}"]
    if paired and paired[0].get("alignment_confidence") == "estimated":
        top_parts.append("> **Timing note:** Transcript alignment in these notes is an estimate (original audio was missing); verify exact timings against each slide image.")
    top_parts.append(body)
    if quiz_md:
        top_parts.append(quiz_md)
    full_md = "\n\n".join(top_parts)
    full_md, arithmetic_fixes = verify_arithmetic(full_md)
    full_md, added_helpers = _add_missing_helpers(full_md)
    full_md = annotate_code(full_md)
    graph_log: list[str] = []
    full_md = _add_graphs(full_md, chosen_llm, log_out=graph_log)

    return {
        "model": chosen_llm,
        "vlm_model": chosen_vlm,
        "pipeline": "vlm",
        "ok": True,
        "markdown": full_md,
        "error": None,
        "suggested_title": final_title,
        "alignment_confidence": paired[0]["alignment_confidence"] if paired else "none",
        "removed_hallucinations": removed_hall,
        "arithmetic_fixes": arithmetic_fixes,
        "added_helpers": added_helpers,
        "graph_log": graph_log,
        "slide_report": slide_report,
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
