from __future__ import annotations

import threading

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.ocr_engine import AirOcrEngine


def test_ocr_engine_mock_sorts_boxes_and_averages_confidence(tmp_path):
    def fake_backend():
        def _infer(img):
            return (
                [
                    [[[10, 80], [90, 80], [90, 110], [10, 110]], "DUNYA", 0.80],
                    [[[10, 10], [90, 10], [90, 40], [10, 40]], "MERHABA", 1.00],
                ],
                [0.01, 0.01, 0.02],
            )

        return _infer

    engine = AirOcrEngine(outputs_dir=tmp_path, backend_factory=fake_backend, auto_copy_clipboard=False)
    res = engine.recognize_sync(np.full((120, 200, 3), 255, dtype=np.uint8))
    assert res.error is None
    assert res.text == "MERHABA DUNYA"
    assert abs(res.confidence - 0.90) < 1e-6

    log_file = tmp_path / "recognized_text.txt"
    assert log_file.exists()
    assert "MERHABA DUNYA" in log_file.read_text(encoding="utf-8")


def test_ocr_engine_async_callback():
    def fake_backend():
        return lambda img: ([[[[0, 0], [50, 0], [50, 20], [0, 20]], "TEST", 0.95]], [])

    done = threading.Event()
    captured = {}

    def _on_complete(res):
        captured["text"] = res.text
        done.set()

    engine = AirOcrEngine(outputs_dir=None, backend_factory=fake_backend, auto_copy_clipboard=False)
    started = engine.recognize_async(np.full((60, 120, 3), 255, dtype=np.uint8), on_complete=_on_complete)
    assert started
    assert done.wait(timeout=3.0)
    assert captured["text"] == "TEST"
    assert not engine.is_busy


def test_ocr_engine_real_rapidocr_integration():
    img = Image.new("RGB", (520, 160), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 72)
    except Exception:
        font = ImageFont.load_default()
    draw.text((40, 38), "MERHABA", fill=(0, 0, 0), font=font)
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    engine = AirOcrEngine(outputs_dir=None, auto_copy_clipboard=False)
    res = engine.recognize_sync(bgr)
    assert res.error is None
    assert "MERHABA" in res.text.upper()
