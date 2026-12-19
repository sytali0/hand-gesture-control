from __future__ import annotations

from config import AppConfig
from src.air_canvas import AirCanvas
from src.mode_manager import AppMode, ModeManager
from src.ocr_engine import AirOcrEngine
from tests.test_gesture_recognizer import make_hand


class FakeScreenController:
    def __init__(self):
        self.moves = []
        self.left_clicks = 0
        self.double_clicks = 0
        self.right_clicks = 0
        self.scrolls = []
        self.zooms = []
        self._last_click = -99.0
        self._last_double = -99.0

    def move_cursor(self, nx, ny):
        self.moves.append((nx, ny))
        return (int(nx * 1920), int(ny * 1080))

    def left_click(self, now=0.0):
        if now - self._last_click < 0.35:
            return False
        self._last_click = now
        self.left_clicks += 1
        return True

    def double_click(self, now=0.0):
        if now - self._last_double < 0.75:
            return False
        self._last_double = now
        self.double_clicks += 1
        return True

    def right_click(self, now=0.0):
        self.right_clicks += 1
        return True

    def scroll(self, dy):
        self.scrolls.append(dy)
        return True

    def zoom(self, direction, now=0.0):
        self.zooms.append(direction)
        return True

    def reset_cursor_smoother(self):
        pass


class FakeVolumeController:
    def __init__(self):
        self.percent = 40
        self.muted = False

    def get_volume_percent(self):
        return self.percent

    def set_volume_percent(self, p):
        self.percent = int(round(max(0, min(100, p))))
        return self.percent

    def is_muted(self):
        return self.muted

    def toggle_mute(self):
        self.muted = not self.muted
        return self.muted


class FakeOcrEngine(AirOcrEngine):
    def __init__(self):
        super().__init__(outputs_dir=None, auto_copy_clipboard=False)
        self.calls = 0

    def recognize_async(self, image_bgr, on_complete=None):
        self.calls += 1
        return True


def _make_manager(initial_mode: AppMode = AppMode.CONTROL):
    cfg = AppConfig()
    screen = FakeScreenController()
    vol = FakeVolumeController()
    canvas = AirCanvas(640, 480)
    ocr = FakeOcrEngine()
    mgr = ModeManager(cfg, screen, canvas, vol, ocr, initial_mode=initial_mode)
    return mgr, screen, vol, canvas, ocr


def test_keyboard_mode_switch_and_pause():
    mgr, *_ = _make_manager(AppMode.CONTROL)
    assert mgr.handle_key(ord("2"), now=1.0)
    assert mgr.mode == AppMode.DRAW
    assert mgr.handle_key(ord("3"), now=2.0)
    assert mgr.mode == AppMode.MEDIA_ZOOM
    assert mgr.handle_key(ord(" "), now=3.0)
    assert mgr.mode == AppMode.PAUSED
    assert mgr.handle_key(ord(" "), now=4.0)
    assert mgr.mode == AppMode.MEDIA_ZOOM
    assert not mgr.handle_key(ord("q"), now=5.0)


def test_control_mode_cursor_click_and_double_click():
    mgr, screen, *_ = _make_manager(AppMode.CONTROL)
    point = make_hand(index_open=True, origin=(0.5, 0.7))
    mgr.update([point], 640, 480, now=1.0)
    assert len(screen.moves) == 1

    pinch_idx = make_hand(middle_open=True, ring_open=True, pinky_open=True, pinch_target="index")
    mgr.update([pinch_idx], 640, 480, now=1.2)
    mgr.update([pinch_idx], 640, 480, now=1.3)
    assert screen.left_clicks == 1

    pinch_mid = make_hand(index_open=True, ring_open=True, pinky_open=True, pinch_target="middle")
    mgr.update([pinch_mid], 640, 480, now=2.0)
    mgr.update([pinch_mid], 640, 480, now=2.1)
    assert screen.double_clicks == 1


def test_four_finger_hold_cycles_mode():
    mgr, *_ = _make_manager(AppMode.CONTROL)
    four = make_hand(index_open=True, middle_open=True, ring_open=True, pinky_open=True)
    mgr.update([four], 640, 480, now=10.0)
    mgr.update([four], 640, 480, now=10.5)
    assert mgr.mode == AppMode.CONTROL
    mgr.update([four], 640, 480, now=11.0)
    assert mgr.mode == AppMode.DRAW


def test_draw_mode_draw_clear_and_ocr_hold():
    mgr, _, _, canvas, ocr = _make_manager(AppMode.DRAW)
    p1 = make_hand(index_open=True, origin=(0.3, 0.8))
    p2 = make_hand(index_open=True, origin=(0.45, 0.8))
    mgr.update([p1], 640, 480, now=1.0)
    mgr.update([p2], 640, 480, now=1.05)
    assert canvas.has_content()

    # Hold THUMBS_UP to trigger OCR (multi-frame stream passing 3-frame stabilizer)
    thumb = make_hand(thumb_open=True, origin=(0.5, 0.7))
    mgr.update([thumb], 640, 480, now=1.95)
    mgr.update([thumb], 640, 480, now=2.0)
    mgr.update([thumb], 640, 480, now=2.9)
    assert ocr.calls == 1

    # Hold OPEN_PALM to clear canvas
    palm = make_hand(thumb_open=True, index_open=True, middle_open=True, ring_open=True, pinky_open=True)
    mgr.update([palm], 640, 480, now=3.95)
    mgr.update([palm], 640, 480, now=4.0)
    mgr.update([palm], 640, 480, now=5.1)
    assert not canvas.has_content()


def test_media_mode_volume_mute_and_two_hand_zoom():
    mgr, screen, vol, *_ = _make_manager(AppMode.MEDIA_ZOOM)
    wide = make_hand(thumb_open=True, index_open=True, thumb_index_dist_scale=1.55)
    mgr.update([wide], 640, 480, now=1.0)
    assert vol.percent > 80

    # Fist hold toggles mute (send enough frames to pass the 3-frame stabilizer window)
    fist = make_hand()
    mgr.update([fist], 640, 480, now=1.95)
    mgr.update([fist], 640, 480, now=2.0)
    mgr.update([fist], 640, 480, now=2.9)
    assert vol.muted

    # Two-hand zoom in then out
    l1 = make_hand(index_open=True, origin=(0.35, 0.7))
    r1 = make_hand(index_open=True, origin=(0.55, 0.7))
    mgr.update([l1, r1], 640, 480, now=4.0)

    l2 = make_hand(index_open=True, origin=(0.20, 0.7))
    r2 = make_hand(index_open=True, origin=(0.75, 0.7))
    mgr.update([l2, r2], 640, 480, now=4.2)
    assert 1 in screen.zooms

    l3 = make_hand(index_open=True, origin=(0.40, 0.7))
    r3 = make_hand(index_open=True, origin=(0.50, 0.7))
    mgr.update([l3, r3], 640, 480, now=4.5)
    assert -1 in screen.zooms
