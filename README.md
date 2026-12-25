<p align="center">
  <img src="app/static/logo.png" width="96" height="96" alt="LocalClassNotes logo" />
</p>

<h1 align="center">LocalClassNotes</h1>

<p align="center">
  A privacy-first, 100% local desktop app that turns live online classes (Coursera, Zoom, Teams) and recorded lectures into <b>final slides + transcripts + cognitive-science-backed study notes</b>.
</p>

---

## Features

- **Minimal Native Desktop App** — `pywebview` (no Electron)
- **Driver-Free System Audio** — Windows WASAPI loopback (+ optional mic) via `PyAudioWPatch`
- **Smart Final-Slide Capture** — commits completed slides on erase / slide-change / flush
- **Pause, Snap, Discard** — full control during live recording
- **Monitor + detector presets** — whiteboard / dark slides / shared doc
- **Local GPU Transcription** — `faster-whisper`
- **Hierarchical notes for long lectures** — map-reduce via Ollama when context is large
- **Active Recall → Anki TSV export**
- **Search** across notes & transcripts
- **Trash instead of hard-delete** (recoverable discards)
- **Job cancel** + persisted `job.json` status
- **Offline KaTeX** + portable project paths (no hardcoded drive letter)

## Quick Start (Windows)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# optional CUDA for Whisper:
# .venv\Scripts\python.exe -m pip install nvidia-cublas-cu12
ollama pull qwen2.5:7b
.\run.bat
```

Or double-click `run.bat` — it creates `.venv` and installs deps on first run.

## Settings

`settings.json` is created in the project root (monitor index, slide preset, defaults).

## License

MIT. Reused code in `vendor/lecture-to-notes/` retains its original MIT license.
