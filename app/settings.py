"""Portable project settings and path helpers (no hardcoded drive letters)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / ".cache"
SESSIONS_DIR = ROOT_DIR / "sessions"
TRASH_DIR = SESSIONS_DIR / "_trash"
SETTINGS_PATH = ROOT_DIR / "settings.json"

DEFAULTS: dict[str, Any] = {
    "monitor_index": 1,
    "capture_region": None,  # {left, top, width, height} or null = full monitor
    "slide_interval_s": 2.0,
    "hash_threshold": 8,
    "whisper_model": "small",
    "lang": "en",
    "ollama_model": None,
    "capture_mic": False,
    "auto_filter": True,
    "slide_preset": "auto",  # auto | whiteboard | ppt_dark | shared_doc
}


def ensure_dirs() -> None:
    for sub in ("tmp", "pip", "huggingface", "huggingface/hub", "torch", "webview"):
        (CACHE_DIR / sub).mkdir(parents=True, exist_ok=True)
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    TRASH_DIR.mkdir(parents=True, exist_ok=True)


def pin_env_caches() -> None:
    """Point temp/HF/torch/webview caches at project .cache (portable)."""
    ensure_dirs()
    os.environ["TMP"] = str(CACHE_DIR / "tmp")
    os.environ["TEMP"] = str(CACHE_DIR / "tmp")
    os.environ["PIP_CACHE_DIR"] = str(CACHE_DIR / "pip")
    os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_DIR / "huggingface" / "hub")
    os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")
    os.environ["WEBVIEW2_USER_DATA_FOLDER"] = str(CACHE_DIR / "webview")
    os.environ["PYTHONUTF8"] = "1"
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def load_settings() -> dict[str, Any]:
    ensure_dirs()
    data = dict(DEFAULTS)
    if SETTINGS_PATH.exists():
        try:
            raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data.update({k: v for k, v in raw.items() if k in DEFAULTS or k in raw})
        except Exception:
            pass
    return data


def save_settings(updates: dict[str, Any]) -> dict[str, Any]:
    data = load_settings()
    data.update(updates)
    SETTINGS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def slide_selector_kwargs(preset: str | None = None) -> dict[str, float | int]:
    """Threshold presets for FinalSlideSelector."""
    p = (preset or "auto").lower()
    if p == "whiteboard":
        return {
            "erase_removed_frac": 0.12,
            "erase_min_area_ratio": 0.002,
            "write_min_area_ratio": 0.0012,
            "slide_change_phash": 12,
            "slide_change_bg_shift": 18.0,
            "slide_change_mae": 15.0,
        }
    if p in ("ppt_dark", "blackboard"):
        return {
            "erase_removed_frac": 0.16,
            "erase_min_area_ratio": 0.003,
            "write_min_area_ratio": 0.0018,
            "slide_change_phash": 16,
            "slide_change_bg_shift": 28.0,
            "slide_change_mae": 22.0,
        }
    if p in ("shared_doc", "document"):
        return {
            "erase_removed_frac": 0.20,
            "erase_min_area_ratio": 0.004,
            "write_min_area_ratio": 0.0025,
            "slide_change_phash": 18,
            "slide_change_bg_shift": 25.0,
            "slide_change_mae": 20.0,
        }
    return {}
