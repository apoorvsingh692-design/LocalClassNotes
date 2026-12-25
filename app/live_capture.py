"""Live class recorder: Windows WASAPI loopback system audio + optional mic + auto slide capture.

Supports pause/resume, manual snapshot, monitor selection, and optional capture region.
"""
from __future__ import annotations

import json
import threading
import time
import wave
from pathlib import Path
from typing import Any

import mss
import numpy as np
from PIL import Image

from app.settings import slide_selector_kwargs
from app.slide_selector import FinalSlideSelector, PendingSlide, analyze_frame


def list_monitors() -> list[dict[str, Any]]:
    """Return available monitors for the UI (index 1+ = physical screens)."""
    out: list[dict[str, Any]] = []
    try:
        with mss.mss() as sct:
            for i, mon in enumerate(sct.monitors):
                if i == 0:
                    continue
                out.append(
                    {
                        "index": i,
                        "left": mon["left"],
                        "top": mon["top"],
                        "width": mon["width"],
                        "height": mon["height"],
                        "label": f"Monitor {i} ({mon['width']}x{mon['height']})",
                    }
                )
    except Exception as exc:
        out.append({"index": 1, "label": f"Default (error listing: {exc})", "width": 0, "height": 0})
    if not out:
        out.append({"index": 1, "label": "Monitor 1", "width": 0, "height": 0})
    return out


def _mix_to_mono_int16(sys_bytes: bytes, sys_ch: int, mic_bytes: bytes | None, mic_ch: int) -> bytes:
    sys_arr = np.frombuffer(sys_bytes, dtype=np.int16).astype(np.float32)
    if sys_ch > 1:
        sys_arr = sys_arr.reshape(-1, sys_ch).mean(axis=1)
    if mic_bytes:
        mic_arr = np.frombuffer(mic_bytes, dtype=np.int16).astype(np.float32)
        if mic_ch > 1:
            mic_arr = mic_arr.reshape(-1, mic_ch).mean(axis=1)
        n = min(len(sys_arr), len(mic_arr))
        mixed = np.clip(sys_arr[:n] + mic_arr[:n] * 0.9, -32768, 32767)
        return mixed.astype(np.int16).tobytes()
    return np.clip(sys_arr, -32768, 32767).astype(np.int16).tobytes()


class LiveSessionRecorder:
    """Background recorder writing audio.wav + deduplicated final slide frames."""

    def __init__(
        self,
        session_dir: Path,
        capture_mic: bool = False,
        slide_interval_s: float = 4.0,
        hash_threshold: int = 8,
        monitor_index: int = 1,
        capture_region: dict[str, int] | None = None,
        slide_preset: str = "auto",
    ) -> None:
        self.session_dir = session_dir
        self.slides_dir = session_dir / "slides"
        self.slides_dir.mkdir(parents=True, exist_ok=True)
        self.audio_path = session_dir / "audio.wav"
        self.capture_mic = capture_mic
        self.slide_interval_s = max(1.5, float(slide_interval_s))
        self.hash_threshold = int(hash_threshold)
        self.monitor_index = max(1, int(monitor_index))
        self.capture_region = capture_region
        self.slide_preset = slide_preset or "auto"

        self._stop = threading.Event()
        self._paused = threading.Event()
        self._manual_snap = threading.Event()
        self._audio_thread: threading.Thread | None = None
        self._slide_thread: threading.Thread | None = None
        self._start_time = 0.0
        self._paused_accum = 0.0
        self._pause_started: float | None = None
        self.running = False
        self.paused = False
        self.slides_meta: list[dict[str, Any]] = []
        self.error: str | None = None
        self.audio_device_name: str = ""
        self.mic_device_name: str = ""
        self.sample_rate: int = 48000
        self.last_slide_thumb: str | None = None
        self._lock = threading.Lock()
        self._slide_idx = 0

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._paused.clear()
        self.paused = False
        self.running = True
        self._start_time = time.time()
        self._paused_accum = 0.0
        self._pause_started = None
        self._audio_thread = threading.Thread(target=self._record_audio, daemon=True)
        self._slide_thread = threading.Thread(target=self._capture_slides, daemon=True)
        self._audio_thread.start()
        self._slide_thread.start()

    def pause(self) -> dict[str, Any]:
        if not self.running or self.paused:
            return self.status()
        self.paused = True
        self._paused.set()
        self._pause_started = time.time()
        return self.status()

    def resume(self) -> dict[str, Any]:
        if not self.running or not self.paused:
            return self.status()
        if self._pause_started is not None:
            self._paused_accum += time.time() - self._pause_started
            self._pause_started = None
        self.paused = False
        self._paused.clear()
        return self.status()

    def snapshot(self) -> dict[str, Any]:
        if not self.running:
            return self.status()
        self._manual_snap.set()
        return self.status()

    def stop(self) -> dict[str, Any]:
        if not self.running:
            return self.status()
        if self.paused and self._pause_started is not None:
            self._paused_accum += time.time() - self._pause_started
            self._pause_started = None
        self.paused = False
        self._paused.clear()
        self._stop.set()
        if self._audio_thread:
            self._audio_thread.join(timeout=8)
        if self._slide_thread:
            self._slide_thread.join(timeout=8)
        self.running = False
        self._write_timestamps()
        return self.status()

    def elapsed_sec(self) -> float:
        if self._start_time == 0.0:
            return 0.0
        extra = 0.0
        if self.paused and self._pause_started is not None:
            extra = time.time() - self._pause_started
        return max(0.0, time.time() - self._start_time - self._paused_accum - extra)

    def status(self) -> dict[str, Any]:
        with self._lock:
            slides_copy = list(self.slides_meta)
            thumb = self.last_slide_thumb
        return {
            "running": self.running,
            "paused": self.paused,
            "elapsed_sec": round(self.elapsed_sec(), 1),
            "slide_count": len(slides_copy),
            "slides": slides_copy[-20:],
            "last_slide": thumb,
            "audio_device": self.audio_device_name,
            "mic_device": self.mic_device_name,
            "monitor_index": self.monitor_index,
            "error": self.error,
        }

    def _write_timestamps(self) -> None:
        with self._lock:
            data = list(self.slides_meta)
        (self.slides_dir / "timestamps.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _record_audio(self) -> None:
        try:
            import pyaudiowpatch as pyaudio
        except Exception as exc:
            self.error = f"PyAudioWPatch import failed: {exc}"
            return

        p = pyaudio.PyAudio()
        sys_stream = None
        mic_stream = None
        wf = None
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            loopback = None
            if default_speakers.get("isLoopbackDevice"):
                loopback = default_speakers
            else:
                for dev in p.get_loopback_device_info_generator():
                    if default_speakers["name"] in dev["name"]:
                        loopback = dev
                        break
            if loopback is None:
                raise RuntimeError("No Windows WASAPI loopback device found for system speakers.")

            self.audio_device_name = loopback["name"]
            sys_rate = int(loopback["defaultSampleRate"])
            sys_ch = max(1, int(loopback["maxInputChannels"]))
            self.sample_rate = sys_rate
            chunk = 1024

            sys_stream = p.open(
                format=pyaudio.paInt16,
                channels=sys_ch,
                rate=sys_rate,
                input=True,
                input_device_index=loopback["index"],
                frames_per_buffer=chunk,
            )

            mic_ch = 0
            if self.capture_mic:
                try:
                    default_mic = p.get_device_info_by_index(wasapi_info["defaultInputDevice"])
                    if default_mic and default_mic.get("maxInputChannels", 0) > 0:
                        mic_ch = min(2, int(default_mic["maxInputChannels"]))
                        self.mic_device_name = default_mic["name"]
                        mic_stream = p.open(
                            format=pyaudio.paInt16,
                            channels=mic_ch,
                            rate=sys_rate,
                            input=True,
                            input_device_index=default_mic["index"],
                            frames_per_buffer=chunk,
                        )
                except Exception:
                    mic_stream = None
                    self.mic_device_name = ""

            wf = wave.open(str(self.audio_path), "wb")
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sys_rate)

            silence = b"\x00\x00" * chunk
            while not self._stop.is_set():
                if self._paused.is_set():
                    try:
                        sys_stream.read(chunk, exception_on_overflow=False)
                        if mic_stream is not None:
                            try:
                                if mic_stream.get_read_available() >= chunk:
                                    mic_stream.read(chunk, exception_on_overflow=False)
                            except Exception:
                                pass
                    except Exception:
                        pass
                    wf.writeframes(silence[: chunk * 2])
                    time.sleep(chunk / max(sys_rate, 1))
                    continue
                try:
                    sys_data = sys_stream.read(chunk, exception_on_overflow=False)
                except Exception:
                    time.sleep(0.05)
                    continue
                mic_data = None
                if mic_stream is not None:
                    try:
                        if mic_stream.get_read_available() >= chunk:
                            mic_data = mic_stream.read(chunk, exception_on_overflow=False)
                    except Exception:
                        mic_data = None
                mono = _mix_to_mono_int16(sys_data, sys_ch, mic_data, mic_ch)
                wf.writeframes(mono)
        except Exception as exc:
            self.error = f"Audio capture error: {exc}"
        finally:
            try:
                if sys_stream:
                    sys_stream.stop_stream()
                    sys_stream.close()
            except Exception:
                pass
            try:
                if mic_stream:
                    mic_stream.stop_stream()
                    mic_stream.close()
            except Exception:
                pass
            try:
                if wf:
                    wf.close()
            except Exception:
                pass
            p.terminate()

    def _save_final_slide(self, slide: PendingSlide, slide_idx: int) -> None:
        fname = f"frame_{slide_idx:04d}.jpg"
        fpath = self.slides_dir / fname
        save_img = slide.image
        if save_img.width > 1600:
            ratio = 1600 / save_img.width
            save_img = save_img.resize(
                (1600, int(save_img.height * ratio)),
                Image.Resampling.LANCZOS,
            )
        save_img.save(fpath, "JPEG", quality=85)
        entry = {
            "slide": slide_idx,
            "filename": fname,
            "first_ts": slide.first_ts,
            "timestamp": slide.last_ts,
        }
        with self._lock:
            self.slides_meta.append(entry)
            self.last_slide_thumb = fname
        self._write_timestamps()

    def _grab_region(self, sct: Any) -> dict[str, int]:
        mon_idx = self.monitor_index if self.monitor_index < len(sct.monitors) else 1
        monitor = sct.monitors[mon_idx]
        if self.capture_region and isinstance(self.capture_region, dict):
            try:
                left = int(self.capture_region.get("left", monitor["left"]))
                top = int(self.capture_region.get("top", monitor["top"]))
                width = int(self.capture_region.get("width", monitor["width"]))
                height = int(self.capture_region.get("height", monitor["height"]))
                if width > 32 and height > 32:
                    return {"left": left, "top": top, "width": width, "height": height}
            except Exception:
                pass
        return monitor

    def _capture_slides(self) -> None:
        kwargs = slide_selector_kwargs(self.slide_preset)
        selector = FinalSlideSelector(**kwargs) if kwargs else FinalSlideSelector()
        slide_idx = self._slide_idx
        poll_interval = min(self.slide_interval_s, 2.0)
        try:
            with mss.mss() as sct:
                while not self._stop.is_set():
                    if self._paused.is_set() and not self._manual_snap.is_set():
                        self._stop.wait(0.25)
                        continue
                    loop_start = time.time()
                    elapsed = int(max(0, self.elapsed_sec()))
                    try:
                        region = self._grab_region(sct)
                        shot = sct.grab(region)
                        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

                        if self._manual_snap.is_set():
                            self._manual_snap.clear()
                            flushed = selector.flush()
                            if flushed is not None:
                                slide_idx += 1
                                self._save_final_slide(flushed, slide_idx)
                            analysis = analyze_frame(img)
                            slide_idx += 1
                            manual = PendingSlide(
                                image=img.copy(),
                                analysis=analysis,
                                first_ts=elapsed,
                                last_ts=elapsed,
                                has_new_content=True,
                            )
                            self._save_final_slide(manual, slide_idx)
                            selector.pending = PendingSlide(
                                image=img.copy(),
                                analysis=analysis,
                                first_ts=elapsed,
                                last_ts=elapsed,
                                has_new_content=False,
                            )
                        else:
                            emitted = selector.update(img, ts=elapsed)
                            if emitted is not None:
                                slide_idx += 1
                                self._save_final_slide(emitted, slide_idx)
                    except Exception as exc:
                        self.error = f"Slide capture error: {exc}"
                    wait = max(0.2, poll_interval - (time.time() - loop_start))
                    self._stop.wait(wait)

                final_slide = selector.flush()
                if final_slide is not None:
                    slide_idx += 1
                    self._save_final_slide(final_slide, slide_idx)
                self._slide_idx = slide_idx
        except Exception as exc:
            self.error = f"Screen capture init error: {exc}"
