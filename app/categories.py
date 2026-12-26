"""Auto-categorize saved class notes and combine notes in the same category.

Runs 100% locally via Ollama with a fast keyword fallback if Ollama is unavailable.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests

from app.notes_generator import OLLAMA_BASE, ensure_ollama_running, pick_model

KEYWORD_FALLBACKS: dict[str, tuple[str, ...]] = {
    "Machine Learning": (
        "gradient descent", "neural network", "backpropagation", "regression",
        "classification", "cost function", "learning rate", "transformer",
        "deep learning", "overfitting", "epoch", "model", "dataset",
    ),
    "Mathematics": (
        "calculus", "derivative", "integral", "matrix", "eigenvalue",
        "linear algebra", "probability", "theorem", "proof", "equation",
        "vector", "statistics",
    ),
    "Computer Science": (
        "algorithm", "binary tree", "graph", "complexity", "recursion",
        "python", "java", "javascript", "api", "database", "sql", "compiler",
        "operating system", "pointer",
    ),
    "Physics": (
        "velocity", "acceleration", "quantum", "thermodynamics", "magnetic",
        "electric", "newton", "force", "energy", "momentum", "wave", "optics",
    ),
    "Chemistry": (
        "molecule", "reaction", "acid", "base", "organic", "orbital",
        "stoichiometry", "bond", "enthalpy", "catalyst",
    ),
    "Biology": (
        "cell", "dna", "rna", "protein", "enzyme", "genetics", "evolution",
        "neuron", "metabolism", "photosynthesis",
    ),
    "Economics & Business": (
        "inflation", "gdp", "supply", "demand", "market", "finance",
        "accounting", "revenue", "interest rate", "strategy",
    ),
}


def slugify_category(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "general").strip().lower()).strip("-")
    return slug or "general"


def _keyword_category(title: str, notes: str) -> str:
    hay = f"{title}\n{notes[:3000]}".lower()
    best_cat = "General"
    best_score = 0
    for cat, kws in KEYWORD_FALLBACKS.items():
        score = sum(1 for kw in kws if kw in hay)
        if score > best_score:
            best_score = score
            best_cat = cat
    return best_cat


def is_class_or_meeting(
    transcript: list[dict[str, Any]],
    slides: list[dict[str, Any]] | None = None,
    model: str | None = None,
) -> tuple[bool, str]:
    """Decide if a recording is an actual class, workshop, lecture, or meeting worth keeping.

    Returns (should_keep, short_reason).
    """
    text = " ".join((seg.get("text") or "").strip() for seg in transcript).strip()
    ocr_text = " ".join(
        (sl.get("ocr", {}).get("quick_text") or "").strip()
        for sl in (slides or [])
    ).strip()
    words = text.split()

    if len(words) < 12 and len(ocr_text.split()) < 10:
        return False, "Too little spoken or slide content (likely silence or accidental recording)."

    if not ensure_ollama_running(wait_sec=4.0):
        # Offline fallback: keep anything with substantial speech/slides
        return True, "Kept (Ollama offline for filtering)."

    chosen = pick_model(model)
    sample = f"Transcript excerpt ({len(words)} words total):\n{text[:1500]}"
    if ocr_text:
        sample += f"\n\nSlide OCR excerpt:\n{ocr_text[:500]}"

    prompt = (
        "Classify whether the following recording is worth turning into study/meeting notes.\n"
        "Answer KEEP if it is a class, lecture, workshop, tutorial, training, presentation, or substantive meeting.\n"
        "Answer DISCARD if it is random noise, music, lyrics, casual non-work chatter, silence, an ad, or entertainment/gaming.\n"
        "Reply on ONE line strictly in the format:\n"
        "KEEP: <3-8 word reason>\n"
        "OR\n"
        "DISCARD: <3-8 word reason>\n\n"
        f"{sample}"
    )
    try:
        r = requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json={"model": chosen, "prompt": prompt, "stream": False, "options": {"temperature": 0.0, "num_ctx": 2048}},
            timeout=30,
        )
        r.raise_for_status()
        line = (r.json().get("response") or "").strip().splitlines()[0].strip()
        if line.upper().startswith("DISCARD"):
            reason = line.split(":", 1)[1].strip() if ":" in line else "Not a class or meeting"
            return False, reason
        reason = line.split(":", 1)[1].strip() if ":" in line else "Detected class/meeting content"
        return True, reason
    except Exception:
        return True, "Kept (filter unavailable)."


def classify_category(
    title: str,
    notes: str,
    existing_categories: list[str] | None = None,
    model: str | None = None,
) -> str:
    """Classify a class note into a concise 1-3 word subject category."""
    existing = sorted({c.strip() for c in (existing_categories or []) if c and c.strip() and c.strip().lower() != "general"})
    if ensure_ollama_running(wait_sec=4.0):
        chosen = pick_model(model)
        existing_hint = (
            f"Prefer reusing one of these existing categories if it fits: {', '.join(existing)}.\n"
            if existing
            else ""
        )
        prompt = (
            "Assign ONE short academic/topic category name (1 to 3 words, Title Case, no punctuation) "
            "for the following class notes.\n"
            f"{existing_hint}"
            "Examples: Machine Learning, Linear Algebra, Physics, Web Development, Biology, Finance.\n"
            "Reply with ONLY the category name and nothing else.\n\n"
            f"Title: {title}\n"
            f"Notes excerpt:\n{notes[:1400]}"
        )
        try:
            r = requests.post(
                f"{OLLAMA_BASE}/api/generate",
                json={"model": chosen, "prompt": prompt, "stream": False, "options": {"temperature": 0.0, "num_ctx": 2048}},
                timeout=30,
            )
            r.raise_for_status()
            raw = (r.json().get("response") or "").strip().splitlines()[0]
            clean = re.sub(r"[^A-Za-z0-9&+\- ]+", "", raw).strip()
            if 2 <= len(clean) <= 36 and len(clean.split()) <= 4:
                return clean.title() if clean.islower() else clean
        except Exception:
            pass
    return _keyword_category(title, notes)


def cluster_sessions(sessions_dir: Path) -> list[dict[str, Any]]:
    """Group all saved sessions by category, auto-tagging any session missing a category."""
    dirs = [
        p for p in sorted(sessions_dir.iterdir(), reverse=True)
        if p.is_dir() and not p.name.startswith("_")
    ]
    existing_cats: list[str] = []
    entries: list[tuple[Path, dict[str, Any]]] = []
    for p in dirs:
        mp = p / "meta.json"
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"title": p.name}
        cat = (meta.get("category") or "").strip()
        if cat:
            existing_cats.append(cat)
        entries.append((p, meta))

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p, meta in entries:
        cat = (meta.get("category") or "").strip()
        if not cat:
            np_path = p / "notes.md"
            notes_text = np_path.read_text(encoding="utf-8") if np_path.exists() else ""
            cat = classify_category(meta.get("title", p.name), notes_text, existing_cats)
            meta["category"] = cat
            (p / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            if cat not in existing_cats:
                existing_cats.append(cat)
        groups[cat].append({"id": p.name, "meta": meta})

    result = []
    for cat in sorted(groups.keys(), key=lambda c: c.lower()):
        items = groups[cat]
        result.append({
            "category": cat,
            "slug": slugify_category(cat),
            "count": len(items),
            "sessions": items,
        })
    return result


def _demote_headings(markdown: str) -> str:
    """Push headings one level down, leaving `#` comments inside code blocks alone."""
    out, in_code = [], False
    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        elif not in_code and re.match(r"#{1,5}\s", line):
            line = "#" + line
        out.append(line)
    return "\n".join(out)


def build_combined_category_notes(sessions_dir: Path, slug: str) -> dict[str, Any] | None:
    """Combine all notes belonging to a category into one unified Markdown study guide."""
    clusters = cluster_sessions(sessions_dir)
    match = next((c for c in clusters if c["slug"] == slug), None)
    if not match:
        return None

    category = match["category"]
    # Oldest first (ids start with the date and time), and skip classes without notes.
    items = []
    for it in sorted(match["sessions"], key=lambda x: x["id"]):
        np_path = sessions_dir / it["id"] / "notes.md"
        body = np_path.read_text(encoding="utf-8").strip() if np_path.exists() else ""
        if body:
            items.append((it, body))
    sections: list[str] = [
        f"# {category} — Combined Study Guide",
        "",
        f"> **{len(items)} class{'es' if len(items) != 1 else ''}, oldest first:** "
        + ", ".join(f"**{it['meta'].get('title', it['id'])}**" for it, _ in items),
        "",
    ]

    for idx, (it, body) in enumerate(items, start=1):
        title = it["meta"].get("title", it["id"])
        # Strip duplicate leading `# Title`, then nest the rest under this class heading
        body = re.sub(r"^#\s+[^\n]+\n+", "", body, count=1).strip()
        body = _demote_headings(body)
        # Resolve relative slide: references so inline images work in combined guides
        sid = it["id"]
        body = re.sub(
            r"\]\(slide:([^)\s]+)\)",
            lambda m: f"](/api/sessions/{sid}/slides/{m.group(1)})",
            body,
        )
        sections.append(f"---\n\n## {idx}. {title}\n\n{body}\n")

    combined_md = "\n".join(sections).strip() + "\n"
    out_dir = sessions_dir / "_combined"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{slug}.md").write_text(combined_md, encoding="utf-8")

    return {
        "category": category,
        "slug": slug,
        "count": len(items),
        "notes": combined_md,
    }
