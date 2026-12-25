"""Live class recorder: Windows WASAPI loopback system audio + optional mic + auto slide capture.

Reuses PyAudioWPatch for driver-free system audio capture and perceptual hashing (imagehash),
matching vendor/lecture-to-notes/scripts/extract_slides.py's output schema:
    <session_dir>/audio.wav
    <session_dir>/slides/frame_NNNN.jpg
    <session_dir>/slides/timestamps.json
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

from app.slide_selector import FinalSlideSelector, PendingSlide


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
    """Background recorder writing audio.wav + deduplicated slide frames."""

    def __init__(
        self,
        session_dir: Path,
        capture_mic: bool = False,
        slide_interval_s: float = 4.0,
        hash_threshold: int = 8,
        monitor_index: int = 1,
    ) -> None:
        self.session_dir = session_dir
        self.slides_dir = session_dir / "slides"
        self.slides_dir.mkdir(parents=True, exist_ok=True)
        self.audio_path = session_dir / "audio.wav"
        self.capture_mic = capture_mic
        self.slide_interval_s = max(1.5, float(slide_interval_s))
        self.hash_threshold = int(hash_threshold)
        self.monitor_index = max(1, int(monitor_index))

        self._stop = threading.Event()
        self._audio_thread: threading.Thread | None = None
        self._slide_thread: threading.Thread | None = None
        self._start_time = 0.0
        self.running = False
        self.slides_meta: list[dict[str, Any]] = []
        self.error: str | None = None
        self.audio_device_name: str = ""
        self.mic_device_name: str = ""
        self.sample_rate: int = 48000
        self._lock = threading.Lock()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self.running = True
        self._start_time = time.time()
        self._audio_thread = threading.Thread(target=self._record_audio, daemon=True)
        self._slide_thread = threading.Thread(target=self._capture_slides, daemon=True)
        self._audio_thread.start()
        self._slide_thread.start()

    def stop(self) -> dict[str, Any]:
        if not self.running:
            return self.status()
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
        return max(0.0, time.time() - self._start_time)

    def status(self) -> dict[str, Any]:
        with self._lock:
            slides_copy = list(self.slides_meta)
        return {
            "running": self.running,
            "elapsed_sec": round(self.elapsed_sec(), 1),
            "slide_count": len(slides_copy),
            "slides": slides_copy[-20:],
            "audio_device": self.audio_device_name,
            "mic_device": self.mic_device_name,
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
                    # Fallback cleanly if mic doesn't support speaker sample rate
                    mic_stream = None
                    self.mic_device_name = ""

            wf = wave.open(str(self.audio_path), "wb")
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sys_rate)

            while not self._stop.is_set():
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
        self._write_timestamps()

    def _capture_slides(self) -> None:
        selector = FinalSlideSelector()
        slide_idx = 0
        # Poll faster (capped at <= 2s) so we catch the exact final frame before an erase or slide change.
        poll_interval = min(self.slide_interval_s, 2.0)
        try:
            with mss.mss() as sct:
                mon_idx = self.monitor_index if self.monitor_index < len(sct.monitors) else 1
                monitor = sct.monitors[mon_idx]
                while not self._stop.is_set():
                    loop_start = time.time()
                    elapsed = int(max(0, loop_start - self._start_time))
                    try:
                        shot = sct.grab(monitor)
                        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                        emitted = selector.update(img, ts=elapsed)
                        if emitted is not None:
                            slide_idx += 1
                            self._save_final_slide(emitted, slide_idx)
                    except Exception as exc:
                        self.error = f"Slide capture error: {exc}"
                    wait = max(0.2, poll_interval - (time.time() - loop_start))
                    self._stop.wait(wait)

                # Commit the final completed slide when recording stops
                final_slide = selector.flush()
                if final_slide is not None:
                    slide_idx += 1
                    self._save_final_slide(final_slide, slide_idx)
        except Exception as exc:
            self.error = f"Screen capture init error: {exc}"
