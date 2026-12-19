from __future__ import annotations

import ctypes
import time

from config import AppConfig
from src.smoothing import AdaptivePointSmoother


def _enable_dpi_awareness() -> None:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


class ScreenController:
    """DPI-aware Windows cursor, click, double-click, scroll, and zoom controller."""

    def __init__(self, config: AppConfig, enabled: bool = True) -> None:
        self.config = config
        self.enabled = enabled
        self._smoother = AdaptivePointSmoother(min_alpha=0.20, max_alpha=0.78, speed_scale=0.07)

        self._last_click_time = 0.0
        self._last_double_click_time = 0.0
        self._last_right_click_time = 0.0
        self._last_zoom_time = 0.0

        self._pyautogui = None
        if self.enabled:
            _enable_dpi_awareness()
            try:
                import pyautogui

                pyautogui.PAUSE = 0
                pyautogui.FAILSAFE = True
                self._pyautogui = pyautogui
                sw, sh = pyautogui.size()
                self.screen_width = int(sw)
                self.screen_height = int(sh)
            except Exception:
                self.enabled = False
                self.screen_width = 1920
                self.screen_height = 1080
        else:
            self.screen_width = 1920
            self.screen_height = 1080

    def map_to_screen(self, norm_x: float, norm_y: float) -> tuple[int, int]:
        mx = self.config.frame_margin_x
        my_top = self.config.frame_margin_y_top
        my_bot = self.config.frame_margin_y_bottom

        span_x = max(1.0 - 2.0 * mx, 1e-4)
        span_y = max(1.0 - my_top - my_bot, 1e-4)

        rx = (norm_x - mx) / span_x
        ry = (norm_y - my_top) / span_y
        rx = max(0.0, min(1.0, rx))
        ry = max(0.0, min(1.0, ry))

        sx, sy = self._smoother.update(rx, ry)
        px = int(max(0, min(self.screen_width - 1, round(sx * (self.screen_width - 1)))))
        py = int(max(0, min(self.screen_height - 1, round(sy * (self.screen_height - 1)))))
        return px, py

    def move_cursor(self, norm_x: float, norm_y: float) -> tuple[int, int]:
        px, py = self.map_to_screen(norm_x, norm_y)
        if self.enabled and self._pyautogui is not None:
            try:
                self._pyautogui.moveTo(px, py)
            except Exception:
                pass
        return px, py

    def left_click(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        if t - self._last_click_time < self.config.click_cooldown:
            return False
        self._last_click_time = t
        if self.enabled and self._pyautogui is not None:
            try:
                self._pyautogui.click()
            except Exception:
                return False
        return True

    def double_click(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        if t - self._last_double_click_time < self.config.double_click_cooldown:
            return False
        self._last_double_click_time = t
        self._last_click_time = t
        if self.enabled and self._pyautogui is not None:
            try:
                self._pyautogui.doubleClick()
            except Exception:
                return False
        return True

    def right_click(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        if t - self._last_right_click_time < self.config.right_click_cooldown:
            return False
        self._last_right_click_time = t
        if self.enabled and self._pyautogui is not None:
            try:
                self._pyautogui.rightClick()
            except Exception:
                return False
        return True

    def scroll(self, delta_y: float) -> bool:
        if abs(delta_y) < self.config.scroll_deadzone:
            return False
        clicks = int(-delta_y * self.config.scroll_sensitivity)
        if clicks == 0:
            return False
        clicks = max(-360, min(360, clicks))
        if self.enabled and self._pyautogui is not None:
            try:
                self._pyautogui.scroll(clicks)
            except Exception:
                return False
        return True

    def zoom(self, direction: int, now: float | None = None) -> bool:
        if direction == 0:
            return False
        t = time.monotonic() if now is None else now
        if t - self._last_zoom_time < self.config.zoom_cooldown:
            return False
        self._last_zoom_time = t
        step = 120 if direction > 0 else -120
        if self.enabled and self._pyautogui is not None:
            try:
                self._pyautogui.keyDown("ctrl")
                try:
                    self._pyautogui.scroll(step)
                finally:
                    self._pyautogui.keyUp("ctrl")
            except Exception:
                return False
        return True

    def reset_cursor_smoother(self) -> None:
        self._smoother.reset()
