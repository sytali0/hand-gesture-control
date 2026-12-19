from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import AppConfig
from src.air_canvas import AirCanvas
from src.hand_tracker import HandTracker
from src.hud_renderer import HudRenderer
from src.mode_manager import AppMode, ModeManager
from src.ocr_engine import AirOcrEngine
from src.screen_controller import ScreenController
from src.volume_controller import VolumeController


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kamera ile el tanıma, havada yazı (OCR), ekran, ses ve zoom kontrolü"
    )
    parser.add_argument("--camera", type=int, default=0, help="Kamera indeksi (varsayılan: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Kamera genişliği")
    parser.add_argument("--height", type=int, default=720, help="Kamera yüksekliği")
    parser.add_argument(
        "--mode",
        choices=("control", "draw", "media"),
        default="control",
        help="Başlangıç modu",
    )
    parser.add_argument(
        "--no-os-control",
        action="store_true",
        help="Gerçek fare/ses/zoom kontrolünü kapat (güvenli önizleme modu)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Kamera açmadan MediaPipe, RapidOCR, Volume ve HUD bileşenlerini doğrula",
    )
    return parser.parse_args(argv)


def _mode_from_arg(name: str) -> AppMode:
    return {
        "control": AppMode.CONTROL,
        "draw": AppMode.DRAW,
        "media": AppMode.MEDIA_ZOOM,
    }[name]


def _make_ocr_test_image(text: str = "MERHABA") -> np.ndarray:
    img = Image.new("RGB", (520, 160), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 72)
    except Exception:
        font = ImageFont.load_default()
    draw.text((40, 38), text, fill=(0, 0, 0), font=font)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def run_self_test(config: AppConfig) -> int:
    print("=== Self-Test Baslatildi ===")
    ok = True

    try:
        with HandTracker(
            model_path=config.model_path,
            model_url=config.model_url,
            max_hands=config.max_hands,
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            min_presence_confidence=config.min_presence_confidence,
        ) as tracker:
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            hands = tracker.process(dummy)
            print(f"[OK] HandLandmarker yuklendi ve sentetik kare islendi (tespit: {len(hands)})")
    except Exception as exc:
        print(f"[FAIL] HandLandmarker: {exc}")
        ok = False

    try:
        ocr = AirOcrEngine(outputs_dir=None, auto_copy_clipboard=False)
        test_img = _make_ocr_test_image("MERHABA")
        res = ocr.recognize_sync(test_img)
        if res.error:
            print(f"[FAIL] RapidOCR error: {res.error}")
            ok = False
        elif "MERHABA" in res.text.upper():
            print(f"[OK] RapidOCR: '{res.text}' (guven={res.confidence:.2f}, {res.elapsed_ms:.0f} ms)")
        else:
            print(f"[FAIL] RapidOCR beklenmeyen cikti: '{res.text}'")
            ok = False
    except Exception as exc:
        print(f"[FAIL] RapidOCR: {exc}")
        ok = False

    try:
        vol = VolumeController(enabled=True)
        print(
            f"[OK] VolumeController (available={vol.available}, "
            f"vol={vol.get_volume_percent()}%, muted={vol.is_muted()})"
        )
    except Exception as exc:
        print(f"[FAIL] VolumeController: {exc}")
        ok = False

    try:
        screen = ScreenController(config, enabled=False)
        hud = HudRenderer(config)
        canvas = AirCanvas(640, 360)
        mgr = ModeManager(config, screen, canvas, VolumeController(enabled=False), AirOcrEngine(auto_copy_clipboard=False))
        state = mgr.update([], 640, 360)
        rendered = hud.render(np.zeros((360, 640, 3), dtype=np.uint8), state, 30.0)
        assert rendered.shape == (360, 640, 3)
        print("[OK] HudRenderer & ModeManager sentetik render basarili")
    except Exception as exc:
        print(f"[FAIL] HudRenderer/ModeManager: {exc}")
        ok = False

    print("=== Self-Test Sonucu:", "BASARILI ===" if ok else "HATALI ===")
    return 0 if ok else 1


def _open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = AppConfig(
        camera_index=args.camera,
        frame_width=args.width,
        frame_height=args.height,
    )

    if args.self_test:
        return run_self_test(config)

    os_enabled = not args.no_os_control
    cap = _open_camera(config.camera_index, config.frame_width, config.frame_height)
    if not cap.isOpened():
        print(f"Hata: Kamera ({config.camera_index}) açılamadı.")
        return 1

    tracker = HandTracker(
        model_path=config.model_path,
        model_url=config.model_url,
        max_hands=config.max_hands,
        min_detection_confidence=config.min_detection_confidence,
        min_tracking_confidence=config.min_tracking_confidence,
        min_presence_confidence=config.min_presence_confidence,
    )
    screen = ScreenController(config, enabled=os_enabled)
    volume = VolumeController(enabled=os_enabled)
    ocr = AirOcrEngine(outputs_dir=config.outputs_dir, auto_copy_clipboard=True)
    ocr.warmup_async()

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or config.frame_width
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or config.frame_height
    canvas = AirCanvas(
        width=actual_w,
        height=actual_h,
        default_color=config.palette[0][1],
        brush_thickness=config.default_brush_thickness,
        eraser_thickness=config.eraser_thickness,
        glow_enabled=config.glow_enabled,
    )
    mode_manager = ModeManager(
        config=config,
        screen=screen,
        canvas=canvas,
        volume=volume,
        ocr=ocr,
        initial_mode=_mode_from_arg(args.mode),
    )
    hud = HudRenderer(config)

    prev_time = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            fh, fw = frame.shape[:2]
            if fh != canvas.height or fw != canvas.width:
                frame = cv2.resize(frame, (canvas.width, canvas.height))

            hands = tracker.process(frame)
            state = mode_manager.update(hands, canvas.width, canvas.height)

            if state.mode == AppMode.DRAW or canvas.has_content():
                frame = canvas.overlay_on(frame)
            frame = tracker.draw_hands(frame, hands)

            now = time.perf_counter()
            dt = max(now - prev_time, 1e-6)
            fps = fps * 0.85 + (1.0 / dt) * 0.15 if fps > 0 else (1.0 / dt)
            prev_time = now

            rendered = hud.render(frame, state, fps)
            cv2.imshow(config.window_name, rendered)

            key = cv2.waitKey(1)
            if not mode_manager.handle_key(key):
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
