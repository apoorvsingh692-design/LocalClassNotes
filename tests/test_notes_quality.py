"""Run: python -m unittest discover tests"""
import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

import app.categories as cat
import app.notes_generator as ng
from app.code_check import annotate_code


class NotesQuality(unittest.TestCase):
    def test_long_source_is_never_cut(self):
        text = "word " * 20000
        parts = ng._split_source(text, 1000)
        self.assertEqual("".join(parts), text)
        self.assertTrue(all(len(p) <= 1000 for p in parts))

    def test_each_segment_appears_once(self):
        tr = [{"start": t, "text": f"seg{t}."} for t in (0, 29, 31)]
        slides = [{"timestamp_start": 10}, {"timestamp_start": 30}]
        out = ng.build_combined_context(tr, slides)
        for seg in ("seg0.", "seg29.", "seg31."):
            self.assertEqual(out.count(seg), 1)

    def test_long_lecture_sends_every_part(self):
        seen = []
        def fake(model, system, user, **kw):
            seen.append(user)
            return ('{"fixes":[]}' if kw.get("json_mode") else "- fact"), False
        tr = [{"start": i, "text": f"marker{i} " + "x" * 500} for i in range(100)]
        with patch.object(ng, "_chat", fake), patch.object(ng, "ensure_ollama_running"), \
             patch.object(ng, "pick_model", return_value="m"):
            self.assertTrue(ng.generate_notes("t", tr, [])["ok"])
        sent = "".join(seen)
        self.assertTrue(all(f"marker{i} " in sent for i in range(100)))

    def test_vlm_long_lecture_sends_every_part(self):
        seen = []
        def fake(model, system, user, **kw):
            seen.append(user)
            return ('{"graphs":[]}' if kw.get("json_mode") else "- fact"), False
        tr = [{"start": i, "end": i + 1, "text": f"vmarker{i} " + "y" * 500} for i in range(100)]
        slides = [{"slide_id": 1, "filename": "s1.jpg", "timestamp_start": 0, "timestamp_end": 120,
                   "vlm_data": {"title": "Dense Slide"}}]
        with patch.object(ng, "_chat", fake), patch.object(ng, "ensure_ollama_running"), \
             patch.object(ng, "pick_model", return_value="m"), \
             patch("app.vlm_extractor.unload_model"):
            self.assertTrue(ng.generate_notes_vlm("t", tr, slides)["ok"])
        sent = "".join(seen)
        self.assertTrue(all(f"vmarker{i} " in sent for i in range(100)))

    def test_review_applies_only_exact_fixes(self):
        reply = json.dumps({"fixes": [{"find": "derivative is 2/m", "replace": "derivative is 1/m"},
                                      {"find": "not in the draft", "replace": "x"}]})
        with patch.object(ng, "_chat", return_value=(reply, False)):
            self.assertEqual(ng._review_notes("s", "The derivative is 2/m.", "m"),
                             "The derivative is 1/m.")

    def test_code_check(self):
        bad = "```python\nloss = compute_cost(1)\n```"
        self.assertIn("compute_cost", annotate_code(bad).split("Check this code")[1])
        good = "```python\ndef f(a):\n    return len(a)\nf([1])\n```"
        self.assertEqual(annotate_code(good), good)
        abbrev = "```python\nw = np.array([0.5, 1.3, ... 3.4])\n```"
        self.assertNotIn("syntax error", annotate_code(abbrev).lower())

    def test_escape_currency_dollars(self):
        table = "| Size (feet²) | Price ($) in $1000's |"
        esc_tbl = ng._escape_currency_dollars(table)
        self.assertIn(r"Price (\$)", esc_tbl)
        self.assertIn(r"\$1000's", esc_tbl)

        prose = "Base price is $80,000. Each sq ft adds $100, bedroom adds $4,000, age drops $2,000."
        esc_prose = ng._escape_currency_dollars(prose)
        for amt in (r"\$80,000", r"\$100", r"\$4,000", r"\$2,000"):
            self.assertIn(amt, esc_prose)

        math = "Model $f_{w,b}(x) = 0.1x_1 + 4x_2 - 2x_4 + 80$ with $0.1 \\cdot d$, $b = 80$, and $$J(\\bar{w}, b)$$."
        self.assertEqual(ng._escape_currency_dollars(math), math)

    def test_strip_ungrounded_timings(self):
        vlm = {"output": ["np.dot(a, b) = 249825.0234", "Vectorized version duration: 0.4847 ms"]}
        prose = (
            "The vectorized version took only 0.4847 milliseconds, compared to 484.7167 milliseconds for the loop-based implementation. "
            "This demonstrates the power of vectorization."
        )
        cleaned, removed = ng._strip_ungrounded_timings(prose, vlm)
        self.assertIn("0.4847 milliseconds", cleaned)
        self.assertNotIn("484.7167", cleaned)
        self.assertIn("484.7167 milliseconds", removed)
        self.assertIn("power of vectorization", cleaned)

    def test_combined_guide_order_and_headings(self):
        root = Path(tempfile.mkdtemp())
        for sid, note in (("2_b", "# B\n\n## Later"), ("1_a", "# A\n\n## First\n```\n# comment\n```"), ("3_c", "")):
            (root / sid).mkdir()
            (root / sid / "meta.json").write_text(json.dumps({"title": sid, "category": "ML"}))
            (root / sid / "notes.md").write_text(note)
        out = cat.build_combined_category_notes(root, "ml")["notes"]
        self.assertLess(out.index("First"), out.index("Later"))
        self.assertIn("### First", out)
        self.assertIn("\n# comment", out)
        self.assertNotIn("3_c", out)

    def test_model_graphs_removed_and_slides_placed_by_code(self):
        reply = ("# t\n\n## Learning rate\nThe learning rate controls step size; large values diverge.\n\n"
                 "```plot\n{\"type\":\"3d\",\"expr\":\"x*y\"}\n```\n\n![made up](slide:nope.jpg)\n\n"
                 "## Simultaneous update\nUpdate both parameters together.")
        slides = [{"filename": "a.jpg", "timestamp_start": 0,
                   "ocr": {"quick_text": "Simultaneous update of parameters together"}}]
        with patch.object(ng, "_chat", return_value=(reply, False)), patch.object(ng, "VERIFY_NOTES", False), \
             patch.object(ng, "ensure_ollama_running"), patch.object(ng, "pick_model", return_value="m"):
            out = ng.generate_notes("t", [{"start": 1, "text": "hello"}], slides)["markdown"]
        self.assertNotIn("```plot", out)
        self.assertNotIn("nope.jpg", out)
        self.assertGreater(out.index("a.jpg"), out.index("## Simultaneous"))

class Graphs(unittest.TestCase):
    def test_only_drawable_graphs_are_inserted(self):
        from app.graphs import insert_graphs
        notes = "# t\n\n## Cost\ntext\n\n## Other\nmore"
        reply = json.dumps({"graphs": [
            {"heading": "Cost", "expr": "__import__('os')"},
            {"heading": "Cost", "expr": "z+1"},
            {"heading": "Cost", "title": "J", "expr": "-x^2", "x": [-3, 3]},
        ]})
        out = insert_graphs(notes, reply)
        self.assertEqual(out.count("```plot"), 1)
        self.assertIn("(-(x**2))", out)
        self.assertLess(out.index("```plot"), out.index("## Other"))


if __name__ == "__main__":
    unittest.main()
