"""LocalClassNotes native desktop app (pywebview + embedded FastAPI server).

Fully portable: all paths derived from this file's directory.
"""
from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from app.settings import CACHE_DIR, pin_env_caches, ensure_dirs  # noqa: E402

ensure_dirs()
pin_env_caches()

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
        width=980,
        height=700,
        min_size=(520, 480),
        background_color="#0c0d10",
    )
    icon_path = ROOT_DIR / "app" / "static" / "logo.ico"
    webview.start(
        private_mode=True,
        storage_path=str(CACHE_DIR / "webview"),
        icon=str(icon_path) if icon_path.exists() else None,
    )
    if state.recorder:
        state.recorder.stop()
    server.should_exit = True


if __name__ == "__main__":
    main()
