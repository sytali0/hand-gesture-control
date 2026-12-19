from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum

from config import AppConfig
from src.air_canvas import AirCanvas
from src.gesture_recognizer import (
    GESTURE_LABELS_TR,
    GestureStabilizer,
    GestureType,
    HandAnalysis,
    analyze_hand,
)
from src.hand_tracker import TrackedHand
from src.ocr_engine import AirOcrEngine, OcrResult
from src.screen_controller import ScreenController
from src.smoothing import AdaptivePointSmoother, ScalarSmoother
from src.volume_controller import VolumeController


class AppMode(Enum):
    CONTROL = "CONTROL"
    DRAW = "DRAW"
    MEDIA_ZOOM = "MEDIA_ZOOM"
    PAUSED = "PAUSED"


MODE_LABELS_TR: dict[AppMode, str] = {
    AppMode.CONTROL: "EKRAN",
    AppMode.DRAW: "YAZI",
    AppMode.MEDIA_ZOOM: "SES & ZOOM",
    AppMode.PAUSED: "DURAKLATILDI",
}

MODE_CYCLE: tuple[AppMode, ...] = (
    AppMode.CONTROL,
    AppMode.DRAW,
    AppMode.MEDIA_ZOOM,
)


@dataclass(frozen=True)
class HudButton:
    id: str
    label: str
    rect: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    color: tuple[int, int, int]
    active: bool = False
    is_swatch: bool = False


@dataclass
class HudState:
    mode: AppMode
    previous_mode: AppMode
    active_gesture_label: str = "El Algılanmadı"
    status_toast: str = ""
    toast_alpha: float = 0.0
    hold_progress: float = 0.0
    hold_label: str = ""
    hold_center: tuple[int, int] | None = None
    volume_percent: int = 50
    is_muted: bool = False
    zoom_indicator: str = ""
    ocr_busy: bool = False
    ocr_text: str = ""
    ocr_confidence: float = 0.0
    ocr_copied: bool = False
    buttons: list[HudButton] = field(default_factory=list)
    active_color: tuple[int, int, int] = (255, 220, 0)
    eraser_active: bool = False
    cursor_preview: tuple[int, int] | None = None
    frame_width: int = 1280
    frame_height: int = 720


class ModeManager:
    """State machine translating hand analyses into screen, canvas, OCR, volume & zoom actions."""

    def __init__(
        self,
        config: AppConfig,
        screen: ScreenController,
        canvas: AirCanvas,
        volume: VolumeController,
        ocr: AirOcrEngine,
        initial_mode: AppMode = AppMode.CONTROL,
    ) -> None:
        self.config = config
        self.screen = screen
        self.canvas = canvas
        self.volume = volume
        self.ocr = ocr

        self.mode = initial_mode
        self._previous_active_mode = (
            initial_mode if initial_mode != AppMode.PAUSED else AppMode.CONTROL
        )

        self._stabilizer = GestureStabilizer(window_size=3)
        self._draw_smoother = AdaptivePointSmoother(min_alpha=0.22, max_alpha=0.80, speed_scale=0.06)
        self._vol_smoother = ScalarSmoother(alpha=0.35)
        self._zoom_dist_smoother = ScalarSmoother(alpha=0.35)

        self._toast_text = ""
        self._toast_until = 0.0
        self._zoom_indicator = ""
        self._zoom_indicator_until = 0.0

        # Hold-to-confirm state
        self._hold_action: str | None = None
        self._hold_start = 0.0
        self._last_mode_switch_time = 0.0
        self._last_mute_time = 0.0
        self._last_ocr_time = 0.0
        self._last_hud_btn_time = 0.0

        # Motion anchors
        self._scroll_anchor_y: float | None = None
        self._zoom_pair_anchor: float | None = None
        self._zoom_single_anchor_y: float | None = None

    def show_toast(self, message: str, now: float | None = None) -> None:
        t = time.monotonic() if now is None else now
        self._toast_text = message
        self._toast_until = t + self.config.toast_duration_seconds

    def set_mode(self, new_mode: AppMode, now: float | None = None) -> None:
        if new_mode == self.mode:
            return
        if self.mode != AppMode.PAUSED:
            self._previous_active_mode = self.mode
        self.mode = new_mode
        if new_mode != AppMode.PAUSED:
            self._previous_active_mode = new_mode

        self.canvas.end_stroke()
        self._draw_smoother.reset()
        self.screen.reset_cursor_smoother()
        self._vol_smoother.reset()
        self._zoom_dist_smoother.reset()
        self._scroll_anchor_y = None
        self._zoom_pair_anchor = None
        self._zoom_single_anchor_y = None
        self._reset_hold()
        self._stabilizer.reset()

        self.show_toast(f"Mod: {MODE_LABELS_TR[new_mode]}", now=now)

    def cycle_mode(self, now: float | None = None) -> None:
        base = self._previous_active_mode if self.mode == AppMode.PAUSED else self.mode
        try:
            idx = MODE_CYCLE.index(base)
        except ValueError:
            idx = 0
        self.set_mode(MODE_CYCLE[(idx + 1) % len(MODE_CYCLE)], now=now)

    def toggle_pause(self, now: float | None = None) -> None:
        if self.mode == AppMode.PAUSED:
            self.set_mode(self._previous_active_mode, now=now)
        else:
            self._previous_active_mode = self.mode
            self.set_mode(AppMode.PAUSED, now=now)

    def _reset_hold(self) -> None:
        self._hold_action = None
        self._hold_start = 0.0

    def _update_hold(self, action_key: str, duration: float, now: float) -> float:
        if self._hold_action != action_key:
            self._hold_action = action_key
            self._hold_start = now
            return 0.0
        elapsed = now - self._hold_start
        return max(0.0, min(1.0, elapsed / max(duration, 1e-3)))

    def trigger_ocr(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        if t - self._last_ocr_time < self.config.ocr_cooldown:
            return False
        ocr_img = self.canvas.render_for_ocr(padding=48)
        if ocr_img is None:
            self.show_toast("Önce havada yazı yazın", now=t)
            return False

        def _on_done(res: OcrResult) -> None:
            if res.error:
                self.show_toast("OCR hatası oluştu")
            elif res.text:
                self.show_toast(f"Metin: {res.text[:28]}")
            else:
                self.show_toast("Metin algılanamadı")

        started = self.ocr.recognize_async(ocr_img, on_complete=_on_done)
        if started:
            self._last_ocr_time = t
            self.show_toast("Yazı metne çevriliyor...", now=t)
        return started

    def _build_buttons(self, frame_w: int) -> list[HudButton]:
        buttons: list[HudButton] = []
        # Top mode tabs
        tab_w = 156
        tab_h = 44
        gap = 12
        start_x = 18
        y1 = 10
        mode_defs = (
            ("mode_control", "EKRAN", AppMode.CONTROL, (255, 190, 50)),
            ("mode_draw", "YAZI", AppMode.DRAW, (120, 235, 110)),
            ("mode_media", "SES & ZOOM", AppMode.MEDIA_ZOOM, (235, 130, 255)),
        )
        for i, (btn_id, label, target_mode, accent) in enumerate(mode_defs):
            x1 = start_x + i * (tab_w + gap)
            buttons.append(
                HudButton(
                    id=btn_id,
                    label=label,
                    rect=(x1, y1, x1 + tab_w, y1 + tab_h),
                    color=accent,
                    active=(self.mode == target_mode),
                )
            )

        # Draw toolbar (only in DRAW mode)
        if self.mode == AppMode.DRAW:
            ty1, ty2 = 72, 116
            cx = 18
            for color_name, bgr in self.config.palette:
                buttons.append(
                    HudButton(
                        id=f"color_{color_name}",
                        label=color_name,
                        rect=(cx, ty1, cx + 44, ty2),
                        color=bgr,
                        active=(not self.canvas.eraser_active and self.canvas.color == bgr),
                        is_swatch=True,
                    )
                )
                cx += 54

            cx += 10
            action_defs = (
                ("tool_eraser", "SİLGİ", (150, 150, 255), self.canvas.eraser_active, 92),
                ("tool_undo", "GERİ AL", (190, 190, 190), False, 102),
                ("tool_clear", "TEMİZLE", (80, 90, 240), False, 104),
                ("tool_ocr", "OKU", (80, 220, 255), self.ocr.is_busy, 92),
                ("tool_save", "KAYDET", (90, 225, 130), False, 104),
            )
            for btn_id, label, col, active, width in action_defs:
                if cx + width > frame_w - 14:
                    break
                buttons.append(
                    HudButton(
                        id=btn_id,
                        label=label,
                        rect=(cx, ty1, cx + width, ty2),
                        color=col,
                        active=active,
                    )
                )
                cx += width + 10

        return buttons

    def _hit_test_button(
        self,
        px: int,
        py: int,
        buttons: list[HudButton],
        now: float,
    ) -> bool:
        if now - self._last_hud_btn_time < self.config.hud_button_cooldown:
            return False
        for btn in buttons:
            x1, y1, x2, y2 = btn.rect
            if x1 <= px <= x2 and y1 <= py <= y2:
                self._last_hud_btn_time = now
                self._handle_button_press(btn.id, now)
                return True
        return False

    def _handle_button_press(self, btn_id: str, now: float) -> None:
        if btn_id == "mode_control":
            self.set_mode(AppMode.CONTROL, now=now)
        elif btn_id == "mode_draw":
            self.set_mode(AppMode.DRAW, now=now)
        elif btn_id == "mode_media":
            self.set_mode(AppMode.MEDIA_ZOOM, now=now)
        elif btn_id.startswith("color_"):
            name = btn_id.replace("color_", "", 1)
            for pal_name, bgr in self.config.palette:
                if pal_name == name:
                    self.canvas.set_color(bgr)
                    self.show_toast(f"Renk: {pal_name}", now=now)
                    break
        elif btn_id == "tool_eraser":
            new_state = not self.canvas.eraser_active
            self.canvas.set_eraser(new_state)
            self.show_toast("Silgi Açık" if new_state else "Kalem Açık", now=now)
        elif btn_id == "tool_undo":
            if self.canvas.undo():
                self.show_toast("Son çizgi geri alındı", now=now)
        elif btn_id == "tool_clear":
            self.canvas.clear()
            self.show_toast("Tahta temizlendi", now=now)
        elif btn_id == "tool_ocr":
            self.trigger_ocr(now=now)
        elif btn_id == "tool_save":
            path = self.canvas.save_png(self.config.outputs_dir)
            self.show_toast(f"Kaydedildi: {path.name}", now=now)

    def handle_key(self, key_code: int, now: float | None = None) -> bool:
        """Handle OpenCV key code. Returns False when the app should exit."""
        t = time.monotonic() if now is None else now
        if key_code < 0:
            return True
        key = key_code & 0xFF
        if key in (ord("q"), ord("Q"), 27):  # Q or ESC
            return False
        if key == ord("1"):
            self.set_mode(AppMode.CONTROL, now=t)
        elif key == ord("2"):
            self.set_mode(AppMode.DRAW, now=t)
        elif key == ord("3"):
            self.set_mode(AppMode.MEDIA_ZOOM, now=t)
        elif key == ord(" "):
            self.toggle_pause(now=t)
        elif key in (ord("c"), ord("C")):
            self.canvas.clear()
            self.show_toast("Tahta temizlendi", now=t)
        elif key in (ord("z"), ord("Z")):
            if self.canvas.undo():
                self.show_toast("Geri alındı", now=t)
        elif key in (ord("s"), ord("S")):
            path = self.canvas.save_png(self.config.outputs_dir)
            self.show_toast(f"Kaydedildi: {path.name}", now=t)
        elif key in (ord("t"), ord("T")):
            self.trigger_ocr(now=t)
        elif key in (ord("m"), ord("M")):
            muted = self.volume.toggle_mute()
            self.show_toast("Ses Kapatıldı" if muted else "Ses Açıldı", now=t)
        return True

    def update(
        self,
        hands: list[TrackedHand],
        frame_w: int,
        frame_h: int,
        now: float | None = None,
    ) -> HudState:
        t = time.monotonic() if now is None else now
        buttons = self._build_buttons(frame_w)

        state = HudState(
            mode=self.mode,
            previous_mode=self._previous_active_mode,
            volume_percent=self.volume.get_volume_percent(),
            is_muted=self.volume.is_muted(),
            ocr_busy=self.ocr.is_busy,
            ocr_text=self.ocr.latest_result.text if self.ocr.latest_result else "",
            ocr_confidence=self.ocr.latest_result.confidence if self.ocr.latest_result else 0.0,
            ocr_copied=self.ocr.copied_to_clipboard,
            buttons=buttons,
            active_color=self.canvas.color,
            eraser_active=self.canvas.eraser_active,
            frame_width=frame_w,
            frame_height=frame_h,
        )

        if t < self._toast_until:
            state.status_toast = self._toast_text
            remaining = self._toast_until - t
            state.toast_alpha = min(1.0, remaining / 0.35)

        if t < self._zoom_indicator_until:
            state.zoom_indicator = self._zoom_indicator

        if self.mode == AppMode.PAUSED:
            state.active_gesture_label = "Kontrol Duraklatıldı (SPACE ile devam)"
            self._reset_hold()
            return state

        if not hands:
            self.canvas.end_stroke()
            self._draw_smoother.reset()
            self.screen.reset_cursor_smoother()
            self._scroll_anchor_y = None
            self._zoom_pair_anchor = None
            self._zoom_single_anchor_y = None
            self._reset_hold()
            self._stabilizer.reset()
            return state

        in_volume_mode = self.mode == AppMode.MEDIA_ZOOM
        analyses = [
            analyze_hand(
                h,
                pinch_ratio_threshold=self.config.pinch_ratio_threshold,
                volume_mode=in_volume_mode,
            )
            for h in hands
        ]

        # Dual-hand zoom handling in MEDIA_ZOOM mode
        if self.mode == AppMode.MEDIA_ZOOM and len(analyses) >= 2:
            self._handle_two_hand_zoom(analyses[0], analyses[1], state, t)
            return state
        else:
            self._zoom_pair_anchor = None
            self._zoom_dist_smoother.reset()

        primary = analyses[0]
        raw_gesture = primary.gesture
        # Continuous gestures bypass majority delay for lower latency
        if raw_gesture in (GestureType.POINT, GestureType.VOLUME_PINCH, GestureType.ROCK):
            gesture = raw_gesture
            self._stabilizer.update(raw_gesture)
        else:
            gesture = self._stabilizer.update(raw_gesture)

        state.active_gesture_label = GESTURE_LABELS_TR.get(gesture, "Nötr")
        idx_px = (int(primary.index_tip[0] * frame_w), int(primary.index_tip[1] * frame_h))
        state.cursor_preview = idx_px

        # Check top mode tab / toolbar touch with index or two fingers
        if gesture in (GestureType.POINT, GestureType.TWO_FINGERS):
            top_limit = self.config.draw_toolbar_bottom if self.mode == AppMode.DRAW else self.config.top_bar_height + 6
            if idx_px[1] <= top_limit:
                self.canvas.end_stroke()
                self._hit_test_button(idx_px[0], idx_px[1], buttons, t)
                self._reset_hold()
                return state

        # Global 4-finger hold to cycle modes
        if gesture == GestureType.FOUR_FINGERS and (t - self._last_mode_switch_time >= self.config.mode_switch_cooldown):
            self.canvas.end_stroke()
            progress = self._update_hold("cycle_mode", self.config.mode_switch_hold_seconds, t)
            state.hold_progress = progress
            state.hold_label = "Mod Değiştiriliyor"
            state.hold_center = idx_px
            if progress >= 1.0:
                self._last_mode_switch_time = t
                self.cycle_mode(now=t)
            return state

        # Route to active mode handler
        if self.mode == AppMode.CONTROL:
            self._update_control_mode(primary, gesture, state, t)
        elif self.mode == AppMode.DRAW:
            self._update_draw_mode(primary, gesture, idx_px, state, t)
        elif self.mode == AppMode.MEDIA_ZOOM:
            self._update_media_mode(primary, gesture, idx_px, state, t)

        # Refresh volume & OCR flags after possible mutations
        state.volume_percent = self.volume.get_volume_percent()
        state.is_muted = self.volume.is_muted()
        state.ocr_busy = self.ocr.is_busy
        state.mode = self.mode
        return state

    def _update_control_mode(
        self,
        analysis: HandAnalysis,
        gesture: GestureType,
        state: HudState,
        now: float,
    ) -> None:
        self._reset_hold()
        ix, iy = analysis.index_tip

        if gesture == GestureType.POINT:
            self._scroll_anchor_y = None
            self.screen.move_cursor(ix, iy)
        elif gesture == GestureType.PINCH_INDEX:
            self._scroll_anchor_y = None
            if self.screen.left_click(now=now):
                self.show_toast("Sol Tık", now=now)
        elif gesture == GestureType.PINCH_MIDDLE:
            self._scroll_anchor_y = None
            if self.screen.double_click(now=now):
                self.show_toast("Çift Tık (Dosya Aç)", now=now)
        elif gesture == GestureType.PINCH_RING:
            self._scroll_anchor_y = None
            if self.screen.right_click(now=now):
                self.show_toast("Sağ Tık", now=now)
        elif gesture == GestureType.TWO_FINGERS:
            if self._scroll_anchor_y is None:
                self._scroll_anchor_y = iy
            else:
                delta_y = iy - self._scroll_anchor_y
                if self.screen.scroll(delta_y):
                    self._scroll_anchor_y = iy
        else:
            self._scroll_anchor_y = None

    def _update_draw_mode(
        self,
        analysis: HandAnalysis,
        gesture: GestureType,
        idx_px: tuple[int, int],
        state: HudState,
        now: float,
    ) -> None:
        if gesture == GestureType.POINT:
            self._reset_hold()
            sx, sy = self._draw_smoother.update(float(idx_px[0]), float(idx_px[1]))
            self.canvas.add_point(int(round(sx)), int(round(sy)))
            return

        # Pen lifted on any other gesture
        self.canvas.end_stroke()
        self._draw_smoother.reset()

        if gesture == GestureType.OPEN_PALM:
            progress = self._update_hold("clear_canvas", self.config.clear_hold_seconds, now)
            state.hold_progress = progress
            state.hold_label = "Tahta Temizleniyor"
            state.hold_center = idx_px
            if progress >= 1.0:
                self.canvas.clear()
                self._reset_hold()
                self.show_toast("Tahta temizlendi", now=now)
        elif gesture == GestureType.THUMBS_UP:
            progress = self._update_hold("ocr_read", self.config.ocr_hold_seconds, now)
            state.hold_progress = progress
            state.hold_label = "OCR Başlatılıyor"
            state.hold_center = idx_px
            if progress >= 1.0:
                self._reset_hold()
                self.trigger_ocr(now=now)
        else:
            self._reset_hold()

    def _update_media_mode(
        self,
        analysis: HandAnalysis,
        gesture: GestureType,
        idx_px: tuple[int, int],
        state: HudState,
        now: float,
    ) -> None:
        if gesture == GestureType.FIST:
            self._zoom_single_anchor_y = None
            if now - self._last_mute_time >= self.config.mute_cooldown:
                progress = self._update_hold("mute_toggle", self.config.mute_hold_seconds, now)
                state.hold_progress = progress
                state.hold_label = "Ses Kapat / Aç"
                state.hold_center = idx_px
                if progress >= 1.0:
                    self._last_mute_time = now
                    self._reset_hold()
                    muted = self.volume.toggle_mute()
                    self.show_toast("Ses Kapatıldı" if muted else "Ses Açıldı", now=now)
            return

        if gesture == GestureType.ROCK:
            self._reset_hold()
            iy = analysis.index_tip[1]
            if self._zoom_single_anchor_y is None:
                self._zoom_single_anchor_y = iy
                return
            delta = self._zoom_single_anchor_y - iy  # Moving up = zoom in (+)
            if abs(delta) >= self.config.zoom_single_hand_deadzone:
                direction = 1 if delta > 0 else -1
                if self.screen.zoom(direction, now=now):
                    self._zoom_single_anchor_y = iy
                    self._zoom_indicator = "Büyüt (+)" if direction > 0 else "Küçült (-)"
                    self._zoom_indicator_until = now + 0.6
                    self.show_toast(self._zoom_indicator, now=now)
            return

        self._zoom_single_anchor_y = None
        self._reset_hold()

        if gesture == GestureType.VOLUME_PINCH:
            lo = self.config.vol_min_ratio
            hi = self.config.vol_max_ratio
            raw_pct = ((analysis.thumb_index_ratio - lo) / max(hi - lo, 1e-4)) * 100.0
            raw_pct = max(0.0, min(100.0, raw_pct))
            smooth_pct = self._vol_smoother.update(raw_pct)
            self.volume.set_volume_percent(smooth_pct)

    def _handle_two_hand_zoom(
        self,
        left_hand: HandAnalysis,
        right_hand: HandAnalysis,
        state: HudState,
        now: float,
    ) -> None:
        self._reset_hold()
        lx, ly = left_hand.index_tip
        rx, ry = right_hand.index_tip
        dist = math.hypot(rx - lx, ry - ly)
        smooth_dist = self._zoom_dist_smoother.update(dist)

        state.active_gesture_label = "Çift El Zoom (Yaklaştır / Uzaklaştır)"
        if self._zoom_pair_anchor is None:
            self._zoom_pair_anchor = smooth_dist
            return

        delta = smooth_dist - self._zoom_pair_anchor
        if abs(delta) >= self.config.zoom_deadzone:
            direction = 1 if delta > 0 else -1
            if self.screen.zoom(direction, now=now):
                self._zoom_pair_anchor = smooth_dist
                self._zoom_indicator = "Büyüt (+)" if direction > 0 else "Küçült (-)"
                self._zoom_indicator_until = now + 0.6
                self.show_toast(self._zoom_indicator, now=now)
