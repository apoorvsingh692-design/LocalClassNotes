<p align="center"><img src="app/static/logo.png" width="88" alt=""></p>
<h1 align="center">LocalClassNotes</h1>
<p align="center">Stop pausing lectures to copy slides. Capture the class, then study it, all on your own laptop.</p>

## Demo
https://github.com/apoorvsingh692-design/LocalClassNotes/raw/main/assets/LocalClassNotes_intro.mp4

## What it does
- **Finished slides only.** Waits for a slide or whiteboard to fill up before saving it, crops browser chrome/taskbars, and filters out quiz pop-ups, overlays, and talking-head shots (up to 10 curated slides per lecture).
- **VLM-first extraction.** Reads each kept slide with a local vision model (`qwen3-vl:4b` via Ollama) into structured JSON (text, tables, formulas, code, program output, crossed-out items) before unloading it from VRAM.
- **Replay & alignment.** Pairs each slide with cleaned Whisper transcript lines spoken over it (every line counted once, Whisper silence hallucinations like repeated `"you"` removed). Legacy sessions without original audio are marked `estimated`.
- **Grounded, readable notes.** Writes one section at a time with offline KaTeX math, currency `$` escaping, separate verbatim code blocks injected directly by Python, deterministic arithmetic/code checks, and optional Plotly 2D/3D graphs.
- **Search, edit and export** to Markdown, PDF (matching the app's KaTeX/image layout), or Anki.
- **Record live** system audio (mic optional, pause-free shared clock), or drop in a video or audio file.

## How it works
```mermaid
flowchart LR
  A[Screen + audio] --> B[Slide filter & crop] --> C[VLM JSON: qwen3-vl:4b]
  A --> D[Whisper + cleanup]
  C --> E[Timestamp pair]
  D --> E --> F[LLM section writer] --> G[Verbatim code + checks + PDF/Replay]
```
The legacy OCR-only pipeline remains available with `LCN_PIPELINE=legacy`.

## Setup (Windows, Python 3.11 to 3.13)
```powershell
winget install Gyan.FFmpeg
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12   # NVIDIA GPUs
ollama pull qwen3-vl:4b     # local slide extractor (VLM)
ollama pull qwen2.5:7b      # faster writer (~6 min for 8 sections)
# Optional higher-quality writer (slower, ~10.6 min on 6 GB VRAM + 15.2 GB RAM):
# ollama pull qwen3.5:9b
.\run.bat
```
Install [Ollama](https://ollama.com) first. Errors are logged to `.cache/app.log`. Run unit tests with:
```powershell
.venv\Scripts\python.exe -m unittest tests/test_notes_quality.py -v   # 11/11 passing
```

## Honest Benchmark (`qwen2.5:7b` vs `qwen3.5:9b`)
Tested on the exact same saved 8-section input bundle (RTX 3050 6 GB Laptop GPU, 15.2 GB RAM, `num_ctx=4096`):

| Metric | `qwen2.5:7b` | `qwen3.5:9b` |
| --- | --- | --- |
| Total time (8 sections + quiz) | **6.0 min** (`361s`) | 10.6 min (`638s`, `43%/57% CPU/GPU`) |
| Syntax warnings (`...` excerpts allowed) | `0` | `0` |
| Currency `$` escaping & intact math | Pass | Pass |
| Inline `[[CODE:k]]` token placement | No (`0/4`, appended below prose) | **Yes (`4/4` code sections)** |
| Ungrounded timing numbers in prose | Invented `484.7167 ms` (stripped by code) | **None** (rounded `0.4847 ms` → `0.48 ms`, stripped by code) |
| Weight/unit explanations (Sec 2) | Prose only | **Prose + Symbol/Meaning table** |
| Undefined symbol `J(w,b)` wording (Sec 8) | Wrote *"is now defined as"* | **Wrote *"is compactly written as"*** |

## Limits
- Windows only.
- **VLM extraction is not infallible.** On dense code slides, `qwen3-vl:4b` can drop zeros (`100000` vs `1000000`), omit f-string syntax in `print(f"...")` lines, mix program output into `code`, or fail on a slide (`valid=False`). Always verify key code and numbers against the slide image.
- **Writer quirks:** `qwen2.5:7b` can ignore inline `[[CODE:k]]` placeholders and invent loop timings if not stripped by post-checks. `qwen3.5:9b` wrapped `[[CODE:k]]` tokens in stray backticks mid-sentence in one section, echoed a snippet label once, and emitted a redundant "no conflict" callout.
- **Legacy alignment:** Recordings whose original `audio.wav` is missing cannot be re-aligned exactly; pause gaps are collapsed heuristically and flagged as `estimated`.
- **Timing verification:** New pause-free shared-clock capture passed a 30s loopback test with two 6s pauses (`drift=0.76s`), but is still labelled `unverified_shared_clock` until confirmed on a longer spoken lecture.
- Get permission before recording a class or meeting, and follow the platform's terms. Don't publish recordings or slides you don't own.

## Credits
Slide extraction and transcription scripts come from [drpwchen/lecture-to-notes](https://github.com/drpwchen/lecture-to-notes) (MIT), with a Windows CUDA patch. Also uses faster-whisper, RapidOCR, PyAudioWPatch, pywebview, KaTeX, Plotly and Ollama.

## License
MIT
