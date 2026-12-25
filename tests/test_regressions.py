"""Run: python -m unittest discover tests"""
import tempfile, unittest
from pathlib import Path
from unittest.mock import patch

import app.notes_generator as ng
import app.pipeline as pl


class Regressions(unittest.TestCase):
    def test_failed_transcription_keeps_recording(self):
        d = Path(tempfile.mkdtemp()) / "s"
        (d / "slides").mkdir(parents=True)
        (d / "audio.wav").write_bytes(b"0" * 5000)
        note = {"markdown": "# t", "ok": False, "model": "m", "error": "x"}
        with patch.object(pl, "transcribe_media", return_value=False), patch.object(pl, "run_slide_ocr", return_value=[]), \
             patch.object(pl, "unload_ollama_models"), patch.object(pl, "generate_notes", return_value=note), \
             patch.object(pl, "classify_category", return_value="General"), patch("app.categories.build_combined_category_notes"):
            res = pl.process_session(d, d / "audio.wav", False, "t", log=lambda s: None)
        self.assertTrue((d / "audio.wav").exists())
        self.assertFalse(res.get("discarded"))

    def test_capture_imports_mss(self):
        import app.live_capture as lc
        self.assertTrue(hasattr(lc, "mss"))

if __name__ == "__main__":
    unittest.main()
