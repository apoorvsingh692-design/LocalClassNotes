<p align="center">
  <img src="app/static/logo.png" width="96" height="96" alt="LocalClassNotes logo" />
</p>

<h1 align="center">LocalClassNotes</h1>

<p align="center">
  A privacy-first, 100% local desktop app that turns live online classes (Coursera, Zoom, Teams) and recorded lectures into <b>final slides + transcripts + cognitive-science-backed study notes</b>.
</p>

---

## Features

- **Minimal Native Desktop App** — built with `pywebview` (no browser tabs, no Electron/Node bloat)
- **Driver-Free System Audio Capture** — records Windows WASAPI loopback (+ optional mic) via `PyAudioWPatch`
- **Smart Final-Slide Capture** — waits while the teacher is still writing/revealing bullets, and only saves the **completed slide** right before they erase/rub content off or change slides (works on both whiteboards and blackboards)
- **Local GPU Transcription** — powered by `faster-whisper` (CUDA-accelerated on NVIDIA GPUs)
- **Cognitive-Science Study Notes via Local Ollama** — auto-starts Ollama and produces:
  - 30-second core idea + Feynman-style intuition
  - Key terms & symbols table
  - Chunked derivations, comparisons, and pitfall callouts
  - **Clickable Active Recall Q&A reveal cards**
  - One-minute exam cheat sheet
- **Offline LaTeX Math** — bundles KaTeX locally (no CDN required)
- **100% Local & Portable** — `.venv`, caches, HuggingFace models, WebView2 data, and sessions stay inside the project folder

## What Was Reused vs. Newly Written

| Component | Source Project (License) | Usage |
|---|---|---|
| Video → unique slide frames | [`drpwchen/lecture-to-notes`](https://github.com/drpwchen/lecture-to-notes) (MIT) | `vendor/lecture-to-notes/scripts/extract_slides.py` invoked as a subprocess |
| Local speech-to-text | [`drpwchen/lecture-to-notes`](https://github.com/drpwchen/lecture-to-notes) + `faster-whisper` (MIT) | `vendor/lecture-to-notes/scripts/transcribe_video.py` invoked as a subprocess (patched for Windows `os.add_dll_directory` CUDA DLL loading) |
| Slide OCR | `rapidocr` (Apache-2.0) | Python 3.13-compatible slide text extraction |
| Windows loopback audio | `PyAudioWPatch` (MIT) | Driver-free WASAPI loopback recording |
| Local LLM notes | [Ollama](https://ollama.com) | Local HTTP API (`qwen2.5:3b` preferred, falls back to any installed model) |
| Offline math rendering | [KaTeX](https://katex.org) (MIT) | Bundled in `app/static/katex/` |

**Original glue code (`app/`, `desktop.py`):**
- `app/slide_selector.py` — `FinalSlideSelector` state machine (saves only pre-erase / pre-slide-change completed frames)
- `app/live_capture.py` — live WASAPI loopback (+ optional mic) + `FinalSlideSelector` screen capture
- `app/pipeline.py` — orchestrates reused `lecture-to-notes` scripts, CUDA DLL PATH setup, RapidOCR, and Ollama notes
- `app/notes_generator.py` — auto-starts Ollama and generates structured study notes with LaTeX & Active Recall cards
- `app/server.py` + `app/static/index.html` + `desktop.py` — FastAPI backend, minimalist UI, and native desktop wrapper

## Quick Start (Windows)

```powershell
# 1. Create venv and install dependencies
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. (Optional, recommended for NVIDIA GPUs) Install CUDA 12 libs for Whisper
.venv\Scripts\python.exe -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12

# FFmpeg is required for transcription and video import (reopen the terminal afterwards)
winget install Gyan.FFmpeg

# 3. Install Ollama and pull a local model
ollama pull qwen2.5:7b   # or qwen2.5:3b for faster / smaller GPUs

# 4. Launch the desktop app
.\run.bat
```

## License

MIT. Reused code in `vendor/lecture-to-notes/` retains its original MIT license.
