from __future__ import annotations

import numpy as np

from src.air_canvas import AirCanvas


def test_air_canvas_draw_undo_and_clear():
    canvas = AirCanvas(320, 240, default_color=(0, 255, 0), brush_thickness=5)
    assert not canvas.has_content()

    # First stroke
    canvas.add_point(20, 20)
    canvas.add_point(100, 20)
    canvas.end_stroke()
    assert canvas.has_content()

    # Second stroke
    canvas.set_color((255, 0, 0))
    canvas.add_point(40, 120)
    canvas.add_point(140, 120)
    canvas.end_stroke()

    # Undo removes only second stroke
    assert canvas.undo()
    assert canvas.has_content()
    assert int(canvas.canvas[120, 90, 0]) == 0
    assert int(canvas.canvas[20, 60, 1]) > 0

    # Undo removes first stroke
    assert canvas.undo()
    assert not canvas.has_content()
    assert not canvas.undo()


def test_air_canvas_render_for_ocr_is_black_on_white():
    canvas = AirCanvas(400, 300)
    assert canvas.render_for_ocr() is None

    canvas.add_point(100, 100)
    canvas.add_point(220, 100)
    canvas.end_stroke()

    ocr_img = canvas.render_for_ocr(padding=24)
    assert ocr_img is not None
    assert ocr_img.ndim == 3
    # Corners should be pure white, some interior pixels should be dark ink
    assert np.all(ocr_img[0, 0] == 255)
    assert int(ocr_img.min()) < 30


def test_air_canvas_save_png_and_overlay(tmp_path):
    canvas = AirCanvas(320, 240, glow_enabled=True)
    canvas.add_point(50, 50)
    canvas.add_point(150, 90)
    canvas.end_stroke()

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    blended = canvas.overlay_on(frame)
    assert blended.shape == frame.shape
    assert np.any(blended > 0)

    out_path = canvas.save_png(tmp_path)
    assert out_path.exists()
    assert out_path.suffix == ".png"
    assert out_path.stat().st_size > 200
