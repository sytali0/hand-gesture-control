from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


@dataclass
class AppConfig:
    # Camera & Window
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    window_name: str = "El Hareketleriyle Ekran Kontrolü"

    # MediaPipe Hand Landmarker
    model_path: Path = field(default_factory=lambda: BASE_DIR / "assets" / "hand_landmarker.task")
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    max_hands: int = 2
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.5
    min_presence_confidence: float = 0.5

    # Active screen mapping zone (normalized 0..1 inside mirrored frame)
    frame_margin_x: float = 0.14
    frame_margin_y_top: float = 0.18
    frame_margin_y_bottom: float = 0.20

    # Normalized (hand-scale relative) gesture thresholds
    pinch_ratio_threshold: float = 0.38
    vol_min_ratio: float = 0.25
    vol_max_ratio: float = 1.65

    # Timing / Debounce / Hold-to-confirm (seconds)
    click_cooldown: float = 0.35
    double_click_cooldown: float = 0.75
    right_click_cooldown: float = 0.60
    scroll_sensitivity: float = 1400.0
    scroll_deadzone: float = 0.008

    mute_hold_seconds: float = 0.80
    mute_cooldown: float = 1.10

    clear_hold_seconds: float = 1.00
    mode_switch_hold_seconds: float = 0.90
    mode_switch_cooldown: float = 1.20

    ocr_hold_seconds: float = 0.85
    ocr_cooldown: float = 1.50

    hud_button_cooldown: float = 0.65

    zoom_deadzone: float = 0.025
    zoom_single_hand_deadzone: float = 0.032
    zoom_cooldown: float = 0.08

    # Drawing palette (BGR tuples for OpenCV)
    palette: tuple[tuple[str, tuple[int, int, int]], ...] = (
        ("Mavi", (255, 220, 0)),
        ("Yeşil", (80, 235, 110)),
        ("Sarı", (0, 225, 255)),
        ("Kırmızı", (70, 70, 255)),
        ("Beyaz", (245, 245, 245)),
    )
    default_brush_thickness: int = 6
    eraser_thickness: int = 36
    glow_enabled: bool = True

    # Layout metrics (pixels relative to 1280x720)
    top_bar_height: int = 64
    draw_toolbar_bottom: int = 128

    # Output directory
    outputs_dir: Path = field(default_factory=lambda: BASE_DIR / "outputs")
    toast_duration_seconds: float = 1.8
