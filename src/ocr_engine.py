from __future__ import annotations

import ctypes
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class OcrResult:
    text: str
    confidence: float
    elapsed_ms: float
    error: str | None = None


def copy_to_clipboard_windows(text: str) -> bool:
    """Copy Unicode text (Turkish-safe) to the Windows clipboard."""
    if not text:
        return False
    try:
        cf_unicodetext = 13
        gmem_moveable = 0x0002

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        data = text.encode("utf-16-le") + b"\x00\x00"
        if not user32.OpenClipboard(None):
            return False
        try:
            user32.EmptyClipboard()
            h_mem = kernel32.GlobalAlloc(gmem_moveable, len(data))
            if not h_mem:
                return False
            locked = kernel32.GlobalLock(h_mem)
            if not locked:
                kernel32.GlobalFree(h_mem)
                return False
            try:
                ctypes.memmove(locked, data, len(data))
            finally:
                kernel32.GlobalUnlock(h_mem)
            user32.SetClipboardData(cf_unicodetext, h_mem)
            return True
        finally:
            user32.CloseClipboard()
    except Exception:
        try:
            subprocess.run(
                ["clip"],
                input=text.encode("utf-16-le"),
                check=False,
                timeout=2,
            )
            return True
        except Exception:
            return False


class AirOcrEngine:
    """Asynchronous OCR engine backed by rapidocr-onnxruntime."""

    def __init__(
        self,
        outputs_dir: Path | None = None,
        backend_factory: Callable[[], Any] | None = None,
        auto_copy_clipboard: bool = True,
    ) -> None:
        self.outputs_dir = Path(outputs_dir) if outputs_dir is not None else None
        self._backend_factory = backend_factory
        self._auto_copy_clipboard = auto_copy_clipboard

        self._engine: Any = None
        self._engine_lock = threading.Lock()
        self._busy_lock = threading.Lock()
        self._is_busy = False
        self.latest_result: OcrResult | None = None
        self.copied_to_clipboard = False

    @property
    def is_busy(self) -> bool:
        with self._busy_lock:
            return self._is_busy

    def _get_engine(self) -> Any:
        with self._engine_lock:
            if self._engine is None:
                if self._backend_factory is not None:
                    self._engine = self._backend_factory()
                else:
                    from rapidocr_onnxruntime import RapidOCR

                    self._engine = RapidOCR()
            return self._engine

    def warmup_async(self) -> None:
        def _run() -> None:
            try:
                self._get_engine()
            except Exception:
                pass

        t = threading.Thread(target=_run, daemon=True)
        t.start()

    @staticmethod
    def _parse_results(raw_result: Any) -> tuple[str, float]:
        if not raw_result:
            return "", 0.0

        items: list[tuple[float, float, str, float]] = []
        for entry in raw_result:
            if not entry or len(entry) < 3:
                continue
            box, text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
            if not text:
                continue
            try:
                ys = [float(p[1]) for p in box]
                xs = [float(p[0]) for p in box]
                top_y = min(ys)
                left_x = min(xs)
                # Bucket Y to preserve reading order on slightly tilted handwriting
                bucket_y = round(top_y / 28.0) * 28.0
            except Exception:
                bucket_y, left_x = 0.0, 0.0
            items.append((bucket_y, left_x, text, conf))

        if not items:
            return "", 0.0

        items.sort(key=lambda it: (it[0], it[1]))
        joined = " ".join(it[2] for it in items)
        mean_conf = sum(it[3] for it in items) / len(items)
        return joined, mean_conf

    def _persist_text(self, text: str) -> None:
        if self.outputs_dir is None or not text:
            return
        try:
            self.outputs_dir.mkdir(parents=True, exist_ok=True)
            log_file = self.outputs_dir / "recognized_text.txt"
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(f"[{stamp}] {text}\n")
        except Exception:
            pass

    def recognize_sync(self, image_bgr: np.ndarray) -> OcrResult:
        t0 = time.perf_counter()
        try:
            engine = self._get_engine()
            output = engine(image_bgr)
            raw_result = output[0] if isinstance(output, tuple) else output
            text, confidence = self._parse_results(raw_result)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            result = OcrResult(text=text, confidence=confidence, elapsed_ms=elapsed_ms)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            result = OcrResult(text="", confidence=0.0, elapsed_ms=elapsed_ms, error=str(exc))

        self.latest_result = result
        if result.text:
            if self._auto_copy_clipboard:
                self.copied_to_clipboard = copy_to_clipboard_windows(result.text)
            self._persist_text(result.text)
        else:
            self.copied_to_clipboard = False
        return result

    def recognize_async(
        self,
        image_bgr: np.ndarray,
        on_complete: Callable[[OcrResult], None] | None = None,
    ) -> bool:
        with self._busy_lock:
            if self._is_busy:
                return False
            self._is_busy = True

        img_copy = image_bgr.copy()

        def _worker() -> None:
            try:
                res = self.recognize_sync(img_copy)
            finally:
                with self._busy_lock:
                    self._is_busy = False
            if on_complete is not None:
                on_complete(res)

        threading.Thread(target=_worker, daemon=True).start()
        return True
