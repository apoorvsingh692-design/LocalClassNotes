"""LocalClassNotes native desktop app (pywebview + embedded FastAPI server).

Runs completely locally on D:\\LocalClassNotes with zero console/browser clutter.
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT_DIR / ".cache"

# Pin all caches, temp files, and models to D: drive
for sub in ("tmp", "pip", "huggingface", "huggingface/hub", "torch", "webview"):
    (CACHE_DIR / sub).mkdir(parents=True, exist_ok=True)
(ROOT_DIR / "sessions").mkdir(parents=True, exist_ok=True)

os.environ["TMP"] = str(CACHE_DIR / "tmp")
os.environ["TEMP"] = str(CACHE_DIR / "tmp")
os.environ["PIP_CACHE_DIR"] = str(CACHE_DIR / "pip")
os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_DIR / "huggingface" / "hub")
os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")
os.environ["WEBVIEW2_USER_DATA_FOLDER"] = str(CACHE_DIR / "webview")
os.environ["PYTHONUTF8"] = "1"

sys.path.insert(0, str(ROOT_DIR))

# pythonw.exe has no console: send output and crashes to a log file.
if sys.stdout is None or sys.stderr is None:
    sys.stdout = sys.stderr = open(CACHE_DIR / "app.log", "a", encoding="utf-8", buffering=1)


def _pick_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_ready(port: int, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)


def main() -> None:
    import uvicorn
    import webview
    from app.server import app, state

    port = _pick_port(8765)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None)
    )
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    _wait_ready(port)

    url = f"http://127.0.0.1:{port}/"
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.create_window(
        title="LocalClassNotes",
        url=url,
        width=920,
        height=640,
        min_size=(480, 420),
        background_color="#0c0d10",
    )
    icon_path = ROOT_DIR / "app" / "static" / "logo.ico"
    webview.start(
        private_mode=True,
        storage_path=str(CACHE_DIR / "webview"),
        icon=str(icon_path) if icon_path.exists() else None,
    )
    if state.recorder:  # window closed while recording: finalise audio and slides
        state.recorder.stop()
    server.should_exit = True


if __name__ == "__main__":
    main()
