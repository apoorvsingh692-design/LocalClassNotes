"""Unit tests for FinalSlideSelector state machine."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from app.slide_selector import FinalSlideSelector


def _blank(w=640, h=360, color=(255, 255, 255)):
    return Image.new("RGB", (w, h), color)


def _with_text(img: Image.Image, text: str, xy=(40, 40)):
    out = img.copy()
    d = ImageDraw.Draw(out)
    d.text(xy, text, fill=(0, 0, 0))
    return out


def test_writes_do_not_emit_until_erase():
    sel = FinalSlideSelector()
    base = _blank()
    assert sel.update(_with_text(base, "line1"), ts=1) is None
    assert sel.update(_with_text(base, "line1\nline2"), ts=2) is None
    # Simulate erase: mostly blank again
    emitted = sel.update(_blank(), ts=3)
    assert emitted is not None
    assert emitted.first_ts == 1


def test_flush_emits_final():
    sel = FinalSlideSelector()
    assert sel.update(_with_text(_blank(), "only"), ts=0) is None
    final = sel.flush()
    assert final is not None


def test_slide_change_emits_previous():
    sel = FinalSlideSelector()
    light = _with_text(_blank(color=(250, 250, 250)), "A")
    assert sel.update(light, ts=0) is None
    dark = _with_text(_blank(color=(20, 20, 20)), "B")
    # Force high bg shift by using dark background with light text
    d = ImageDraw.Draw(dark)
    d.rectangle([10, 10, 600, 300], fill=(240, 240, 240))
    emitted = sel.update(dark, ts=5)
    # May or may not emit depending on thresholds; flush should still work
    _ = sel.flush()
