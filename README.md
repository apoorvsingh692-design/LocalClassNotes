<p align="center"><img src="app/static/logo.png" width="88" alt=""></p>
<h1 align="center">LocalClassNotes</h1>
<p align="center">Stop pausing lectures to copy slides. Capture the class, then study it, all on your own laptop.</p>

## Demo
https://github.com/apoorvsingh692-design/LocalClassNotes/raw/main/assets/LocalClassNotes_intro.mp4

## What it does
- **Finished slides only.** Waits for a slide or whiteboard to fill up before saving it.
- **Replay.** Each slide sits beside what was said over it. Click a line to hear it.
- **Local transcription and notes** with faster-whisper and Ollama. No cloud APIs.
- **Search, edit and export** to Markdown or Anki.
- **Record live** system audio (mic optional), or drop in a video or audio file.

## How it works
```mermaid
flowchart LR
  A[Screen + audio] --> B[Slide selector] --> C[OCR]
  A --> D[Whisper]
  C --> E[Ollama]
  D --> E --> F[Notes and Replay]
```

## Setup (Windows, Python 3.11 to 3.13)
```powershell
winget install Gyan.FFmpeg
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12   # NVIDIA GPUs
ollama pull qwen2.5:3b
.\run.bat
```
Install [Ollama](https://ollama.com) first. Errors are logged to `.cache/app.log`.

## Limits
- Windows only.
- Small local models make mistakes. Check important points against Replay.
- Get permission before recording a class or meeting, and follow the platform's terms. Don't publish recordings or slides you don't own.

## Credits
Slide extraction and transcription scripts come from [drpwchen/lecture-to-notes](https://github.com/drpwchen/lecture-to-notes) (MIT), with a Windows CUDA patch. Also uses faster-whisper, RapidOCR, PyAudioWPatch, pywebview, KaTeX and Ollama.

## License
MIT
