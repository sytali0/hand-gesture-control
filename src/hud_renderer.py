from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import AppConfig
from src.mode_manager import AppMode, HudState


def _bgr_to_rgb(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return (color[2], color[1], color[0])


class HudRenderer:
    """Translucent HUD renderer with Pillow-based crisp Turkish Unicode typography."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._font_cache: dict[tuple[int, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    def _get_font(self, size: int, bold: bool = False):
        key = (size, bold)
        if key in self._font_cache:
            return self._font_cache[key]

        candidates = (
            [
                Path("C:/Windows/Fonts/segoeuib.ttf"),
                Path("C:/Windows/Fonts/arialbd.ttf"),
                Path("C:/Windows/Fonts/calibrib.ttf"),
            ]
            if bold
            else [
                Path("C:/Windows/Fonts/segoeui.ttf"),
                Path("C:/Windows/Fonts/arial.ttf"),
                Path("C:/Windows/Fonts/calibri.ttf"),
            ]
        )

        font = None
        for path in candidates:
            if path.exists():
                try:
                    font = ImageFont.truetype(str(path), size=size)
                    break
                except Exception:
                    continue
        if font is None:
            font = ImageFont.load_default()
        self._font_cache[key] = font
        return font

    def render(self, frame_bgr: np.ndarray, state: HudState, fps: float) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        out = frame_bgr.copy()

        # Subtle dark backdrop for top bar
        bar_h = self.config.draw_toolbar_bottom if state.mode == AppMode.DRAW else self.config.top_bar_height
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 22, 30), -1)
        cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

        # Active tracking frame guide in CONTROL mode
        if state.mode == AppMode.CONTROL:
            x1 = int(self.config.frame_margin_x * w)
            y1 = int(self.config.frame_margin_y_top * h)
            x2 = int((1.0 - self.config.frame_margin_x) * w)
            y2 = int((1.0 - self.config.frame_margin_y_bottom) * h)
            self._draw_corner_box(out, x1, y1, x2, y2, (255, 200, 70), length=28, thickness=2)

        # Volume bar in MEDIA_ZOOM mode
        if state.mode == AppMode.MEDIA_ZOOM:
            self._draw_volume_bar(out, w, h, state.volume_percent, state.is_muted)

        # Circular hold progress indicator near hand
        if state.hold_progress > 0.0 and state.hold_center is not None:
            cx, cy = state.hold_center
            radius = 34
            cv2.circle(out, (cx, cy), radius, (50, 50, 60), 5, cv2.LINE_AA)
            angle = int(360 * min(1.0, state.hold_progress))
            cv2.ellipse(
                out,
                (cx, cy),
                (radius, radius),
                -90,
                0,
                angle,
                (0, 230, 255),
                6,
                cv2.LINE_AA,
            )

        # Cursor preview dot
        if state.cursor_preview is not None and state.mode != AppMode.PAUSED:
            dot_col = state.active_color if state.mode == AppMode.DRAW and not state.eraser_active else (0, 235, 255)
            cv2.circle(out, state.cursor_preview, 8, dot_col, 2, cv2.LINE_AA)

        # Convert to Pillow for crisp Turkish text & button badges
        pil_img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).convert("RGBA")
        txt_layer = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(txt_layer)

        font_btn = self._get_font(16, bold=True)
        font_small = self._get_font(14, bold=False)
        font_badge = self._get_font(15, bold=True)
        font_ocr = self._get_font(22, bold=True)
        font_toast = self._get_font(19, bold=True)

        # Draw buttons
        for btn in state.buttons:
            x1, y1, x2, y2 = btn.rect
            rgb = _bgr_to_rgb(btn.color)
            if btn.is_swatch:
                draw.rounded_rectangle((x1, y1, x2, y2), radius=8, fill=(*rgb, 240))
                if btn.active:
                    draw.rounded_rectangle((x1 - 3, y1 - 3, x2 + 3, y2 + 3), radius=10, outline=(255, 255, 255, 255), width=3)
            else:
                bg_alpha = 235 if btn.active else 170
                bg_rgb = rgb if btn.active else (42, 48, 62)
                text_rgb = (16, 20, 26) if btn.active else (240, 244, 250)
                border_rgb = (*rgb, 255)
                draw.rounded_rectangle(
                    (x1, y1, x2, y2),
                    radius=10,
                    fill=(*bg_rgb, bg_alpha),
                    outline=border_rgb,
                    width=2,
                )
                self._draw_centered_text(draw, (x1, y1, x2, y2), btn.label, font_btn, (*text_rgb, 255))

        # FPS & status pill on top right
        fps_text = f"{fps:.0f} FPS"
        draw.rounded_rectangle((w - 110, 14, w - 16, 50), radius=8, fill=(32, 38, 50, 210), outline=(90, 110, 140, 200), width=1)
        self._draw_centered_text(draw, (w - 110, 14, w - 16, 50), fps_text, font_badge, (130, 240, 160, 255))

        # Active gesture pill next to FPS
        g_box = (w - 430, 14, w - 122, 50)
        draw.rounded_rectangle(g_box, radius=8, fill=(30, 34, 46, 210), outline=(100, 120, 155, 180), width=1)
        self._draw_centered_text(draw, g_box, state.active_gesture_label[:30], font_small, (235, 242, 252, 255))

        # Hold label above ring
        if state.hold_progress > 0.0 and state.hold_center is not None and state.hold_label:
            cx, cy = state.hold_center
            lw = 200
            lbox = (max(8, cx - lw // 2), max(bar_h + 6, cy - 68), min(w - 8, cx + lw // 2), max(bar_h + 36, cy - 40))
            draw.rounded_rectangle(lbox, radius=8, fill=(18, 22, 32, 220))
            self._draw_centered_text(draw, lbox, state.hold_label, font_small, (0, 235, 255, 255))

        # Bottom hint bar / OCR result banner
        if state.mode == AppMode.DRAW and (state.ocr_busy or state.ocr_text):
            b_box = (24, h - 98, w - 24, h - 42)
            draw.rounded_rectangle(b_box, radius=12, fill=(18, 24, 34, 225), outline=(80, 220, 255, 220), width=2)
            if state.ocr_busy:
                draw.text((44, h - 84), "Yazı metne çevriliyor...", font=font_ocr, fill=(100, 230, 255, 255))
            else:
                conf_pct = int(round(state.ocr_confidence * 100))
                copied_tag = "  •  Panoya kopyalandı" if state.ocr_copied else ""
                draw.text(
                    (44, h - 85),
                    f"Tanınan Metin: {state.ocr_text}",
                    font=font_ocr,
                    fill=(245, 250, 255, 255),
                )
                draw.text(
                    (w - 290, h - 79),
                    f"Güven: %{conf_pct}{copied_tag}",
                    font=font_small,
                    fill=(130, 245, 165, 255),
                )

        # Volume label in MEDIA_ZOOM
        if state.mode == AppMode.MEDIA_ZOOM:
            vol_label = "SESSİZ" if state.is_muted else f"%{state.volume_percent}"
            vcol = (255, 110, 110, 255) if state.is_muted else (120, 245, 170, 255)
            self._draw_centered_text(draw, (w - 86, h // 2 + 128, w - 14, h // 2 + 160), vol_label, font_badge, vcol)

        # Toast banner
        if state.status_toast and state.toast_alpha > 0.0:
            alpha = int(230 * max(0.0, min(1.0, state.toast_alpha)))
            tw = min(w - 80, max(240, len(state.status_toast) * 13 + 60))
            tx1 = (w - tw) // 2
            ty1 = bar_h + 16
            tbox = (tx1, ty1, tx1 + tw, ty1 + 44)
            draw.rounded_rectangle(tbox, radius=12, fill=(24, 30, 44, alpha), outline=(0, 220, 255, alpha), width=2)
            self._draw_centered_text(draw, tbox, state.status_toast, font_toast, (245, 250, 255, alpha))

        # Bottom compact hotkey guide
        footer_text = "1: Ekran   2: Yazı   3: Ses & Zoom   SPACE: Duraklat   T: OCR   C: Temizle   S: Kaydet   M: Sessiz   Q: Çıkış"
        draw.rectangle((0, h - 30, w, h), fill=(15, 18, 26, 200))
        self._draw_centered_text(draw, (0, h - 30, w, h), footer_text, font_small, (205, 215, 230, 240))

        # PAUSED veil
        if state.mode == AppMode.PAUSED:
            draw.rectangle((0, bar_h, w, h - 30), fill=(15, 18, 26, 135))
            pbox = (w // 2 - 220, h // 2 - 42, w // 2 + 220, h // 2 + 42)
            draw.rounded_rectangle(pbox, radius=16, fill=(28, 34, 48, 235), outline=(255, 195, 70, 255), width=3)
            self._draw_centered_text(draw, pbox, "DURAKLATILDI  (SPACE: Devam)", font_toast, (255, 215, 110, 255))

        combined = Image.alpha_composite(pil_img, txt_layer).convert("RGB")
        return cv2.cvtColor(np.array(combined), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _draw_centered_text(
        draw: ImageDraw.ImageDraw,
        box: tuple[int, int, int, int],
        text: str,
        font,
        fill: tuple[int, int, int, int],
    ) -> None:
        x1, y1, x2, y2 = box
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = x1 + (x2 - x1 - tw) / 2
        ty = y1 + (y2 - y1 - th) / 2 - bbox[1]
        draw.text((tx, ty), text, font=font, fill=fill)

    @staticmethod
    def _draw_corner_box(
        img: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: tuple[int, int, int],
        length: int = 24,
        thickness: int = 2,
    ) -> None:
        cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness, cv2.LINE_AA)

    @staticmethod
    def _draw_volume_bar(
        img: np.ndarray,
        w: int,
        h: int,
        percent: int,
        muted: bool,
    ) -> None:
        bx1, bx2 = w - 64, w - 34
        by1, by2 = h // 2 - 120, h // 2 + 120
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (40, 44, 58), -1)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (180, 195, 220), 2)
        fill_ratio = 0.0 if muted else max(0.0, min(1.0, percent / 100.0))
        fill_h = int((by2 - by1) * fill_ratio)
        fill_color = (90, 90, 255) if muted else (110, 235, 130)
        if fill_h > 0:
            cv2.rectangle(img, (bx1 + 2, by2 - fill_h), (bx2 - 2, by2 - 2), fill_color, -1)
