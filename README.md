<a id="top"></a>

# Hand Gesture Screen Control & Air-Writing (OCR)

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%20API-0F9D58)
![OCR](https://img.shields.io/badge/OCR-RapidOCR%20ONNX-FF6F00)
![Platform](https://img.shields.io/badge/OS-Windows%2010%2F11-0078D6?logo=windows&logoColor=white)

> 🇬🇧 **English** | [🇹🇷 Türkçe](#-türkçe)

A real-time Python computer vision application that tracks 21 hand landmarks from a webcam to enable **air-writing converted to text (OCR)**, **cursor/screen control**, **file & folder launching**, **Windows master volume management**, and **zoom control**.

## Key Features

- **Real-Time Hand Tracking:** Tracks 1–2 hands using the Python 3.12-compatible **MediaPipe Tasks API (`HandLandmarker`, `RunningMode.VIDEO`)**.
- **Air-Writing Canvas (`DRAW` / `YAZI` Mode):** Smoothed index-fingertip drawing with a glow trail, color picker (5 colors), eraser, undo, clear board, and PNG export.
- **Handwriting to Text (OCR):** Asynchronously converts air-drawn strokes to text via **`rapidocr-onnxruntime`**, displays the result in the HUD, copies it (Unicode-safe) to the Windows clipboard, and appends it to `outputs/recognized_text.txt`.
- **Screen & File Control (`CONTROL` / `EKRAN` Mode):** Windows DPI-aware mouse cursor movement, left click, **double-click to open files/folders**, right click, and vertical scrolling.
- **Volume & Zoom Control (`MEDIA` / `SES & ZOOM` Mode):** Live Windows master volume (`0%–100%`) and mute toggle via **`pycaw`**, plus two-hand or single-hand zoom (`Ctrl + Scroll`).
- **Conflict-Free Modes & Safety:** Critical actions (mode switch, board clear, mute toggle, OCR trigger) use **hold-to-confirm rings** to prevent accidental activation.

## Requirements & Installation

- **OS:** Windows 10 / 11 *(required for Windows Core Audio / `pycaw` and DPI awareness)*
- **Python:** 3.12+
- **Hardware:** Built-in or USB webcam

```powershell
git clone https://github.com/sytali0/hand-gesture-control.git
cd hand-gesture-control

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Note:** The MediaPipe hand model `assets/hand_landmarker.task` (~7.8 MB) is downloaded automatically on first run. `rapidocr-onnxruntime` models are also cached locally during the first OCR pass.

## Usage

```powershell
.\.venv\Scripts\python.exe main.py
```

### Optional CLI Flags

| Flag | Description |
| :--- | :--- |
| `--camera 1` | Select camera index (default: `0`) |
| `--width 1280 --height 720` | Set webcam capture resolution |
| `--mode control \| draw \| media` | Start directly in the specified mode (default: `control`) |
| `--no-os-control` | Disable real mouse, volume, and zoom actions for safe preview |
| `--self-test` | Verify MediaPipe, RapidOCR, VolumeController, and HUD without opening the camera |

## Gesture Guide

The app separates interactions into **3 modes** (`EKRAN` / Screen, `YAZI` / Draw, `SES & ZOOM` / Media) plus a safety pause state (`DURAKLATILDI`).

### Global Gestures
| Gesture | Action | Timing |
| :--- | :--- | :--- |
| **Touch top HUD mode buttons** *(index or two fingers)* | Switch directly between modes | `0.65 s` hover/dwell |
| **4 fingers open** *(thumb folded)* | Cycle to next mode (`EKRAN → YAZI → SES & ZOOM`) | **`0.9 s`** hold-to-confirm |

### Mode 1 — `EKRAN` (Screen & File Control)
| Gesture | Action | Details |
| :--- | :--- | :--- |
| **Index finger up only** | Move cursor | Adaptive velocity smoothing + DPI-aware mapping |
| **Thumb + Index pinch** | Left click | `0.35 s` debounce |
| **Thumb + Middle pinch** | **Double click (open file/folder)** | `0.75 s` cooldown |
| **Thumb + Ring pinch** | Right click | `0.60 s` cooldown |
| **Index + Middle up + vertical move** | Scroll page | Proportional vertical scrolling |

### Mode 2 — `YAZI` (Air-Writing & OCR)
| Gesture | Action | Details |
| :--- | :--- | :--- |
| **Index finger up only** | Draw / write in the air | Smoothed glow stroke |
| **Index + Middle up** *(or touch toolbar)* | Lift pen / select tool | Toolbar: **5 colors, Eraser, Undo, Clear, OCR, Save PNG** |
| **5 fingers open** | Clear entire canvas | **`1.0 s`** hold-to-confirm |
| **Thumb up** | **Trigger OCR** | **`0.85 s`** hold-to-confirm; copies to clipboard & saves text |

### Mode 3 — `SES & ZOOM` (Volume & Zoom)
| Gesture | Action | Details |
| :--- | :--- | :--- |
| **One hand: Thumb ↔ Index distance** | Master volume (**`0%–100%`**) | Live continuous adjustment |
| **One hand: Fist** | Mute / Unmute | **`0.8 s`** hold-to-confirm |
| **Two hands: distance between index tips** | **Zoom In / Out (`Ctrl + Scroll`)** | Apart = zoom in (`+`), closer = zoom out (`-`) |
| **One hand fallback: Index + Pinky (`ROCK`) + vertical move** | Zoom In / Out | Up = zoom in, down = zoom out |

## Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `1` / `2` / `3` | Switch to `EKRAN` / `YAZI` / `SES & ZOOM` |
| `SPACE` | Pause / Resume control |
| `T` | Run OCR on canvas |
| `C` / `Z` / `S` | Clear / Undo / Save PNG to `outputs/` |
| `M` | Toggle Mute / Unmute |
| `Q` or `ESC` | Safe exit |

## Project Structure

```text
hand-gesture-control/
├── main.py                      # Entry point, CLI arguments, and main camera loop
├── config.py                    # Thresholds, cooldowns, colors, and layout settings
├── requirements.txt             # Python dependencies
├── assets/                      # hand_landmarker.task (auto-downloaded on first run)
├── outputs/                     # Saved PNG drawings and recognized_text.txt
├── src/
│   ├── hand_tracker.py          # MediaPipe Tasks HandLandmarker (VIDEO mode) & skeleton drawing
│   ├── gesture_recognizer.py    # 21-landmark finger/pinch detection & GestureStabilizer
│   ├── smoothing.py             # Velocity-adaptive 2D and scalar smoothing filters
│   ├── air_canvas.py            # Air-writing layer, glow, undo, PNG & OCR preprocessing
│   ├── ocr_engine.py            # Async RapidOCR engine & Unicode Windows clipboard copy
│   ├── screen_controller.py     # DPI-aware cursor, click, double-click, scroll & zoom
│   ├── volume_controller.py     # PyCaw Windows volume & mute control
│   ├── mode_manager.py          # Mode transitions, hold-to-confirm & virtual button logic
│   └── hud_renderer.py          # Pillow + Segoe UI Turkish HUD & indicators
└── tests/                       # Automated unit and OCR integration tests
```

## Verification & Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe main.py --self-test
```

## Safety Notes
- Hand distances are **scale-normalized** by wrist-to-middle-MCP length, keeping pinch and volume thresholds consistent across camera distances.
- Press **`SPACE`** or move the cursor to the top-left corner (`PyAutoGUI` fail-safe) to halt control immediately.
- Zoom (`Ctrl + Scroll`) runs inside `try/finally` so the `Ctrl` key is never left stuck.

---

## 🇹🇷 Türkçe

[⬆️ Back to English / İngilizce'ye Dön](#top)

Web kamerası üzerinden gerçek zamanlı el algılama ve 21 eklem noktası takibi yapan; havada yazı yazıp yazıyı metne çeviren (**OCR**), ekran/fare kontrolü sağlayan, dosya/klasör açabilen, Windows ses seviyesini yöneten ve büyütme/küçültme (**Zoom**) yapabilen Python bilgisayarlı görü uygulaması.

### Öne Çıkan Özellikler
- **Gerçek Zamanlı El Takibi:** Python 3.12 uyumlu modern **MediaPipe Tasks API (`HandLandmarker`, `RunningMode.VIDEO`)** ile 1–2 el iskelet takibi.
- **Havada Yazı Yazma & İz Çıkarma (`YAZI` Modu):** İşaret parmağının ucunu yumuşatarak parlak (glow efektli) iz bırakma, renk seçimi, silgi, geri alma (`undo`), tahta temizleme ve PNG kayıt.
- **Yazıyı Metne Çevirme (OCR):** **`rapidocr-onnxruntime`** ile havada yazılan çizgileri asenkron olarak metne dönüştürür, ekranda gösterir, Unicode-güvenli biçimde Windows panosuna kopyalar ve `outputs/recognized_text.txt` dosyasına kaydeder.
- **Ekran ve Dosya Yönetimi (`EKRAN` Modu):** Windows DPI farkındalıklı fare imleci, sol tık, **çift tıkla dosya/klasör açma**, sağ tık ve sayfa kaydırma (`scroll`).
- **Ses ve Yakınlaştırma Kontrolü (`SES & ZOOM` Modu):** **`pycaw`** ile canlı Windows ana ses düzeyi (`%0–%100`), sesi kapat/aç (`Mute/Unmute`), çift el veya tek el ile büyütme/küçültme (`Ctrl + Scroll`).
- **Çakışmasız Mod Sistemi & Güvenlik:** Kritik işlemler (mod değişimi, tahta temizleme, sesi kapatma, OCR başlatma) yanlış tetiklenmeyi önleyen **basılı tutma onay halkası (hold-to-confirm)** ile korunur.

### Kurulum ve Çalıştırma
```powershell
git clone https://github.com/sytali0/hand-gesture-control.git
cd hand-gesture-control
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

- İsteğe bağlı parametreler: `--camera 1`, `--width 1280 --height 720`, `--mode control|draw|media`, `--no-os-control`, `--self-test`.
- Testler: `.\.venv\Scripts\python.exe -m pytest -v` ve `.\.venv\Scripts\python.exe main.py --self-test`.

### Mod Özeti ve Klavye Kısayolları
- **`EKRAN` Modu:** Sadece işaret = imleç · Baş+İşaret kıstırma = sol tık · Baş+Orta = çift tık (dosya açma) · Baş+Yüzük = sağ tık · İşaret+Orta dikey = kaydırma.
- **`YAZI` Modu:** Sadece işaret = havada çiz · İşaret+Orta = kalemi kaldır / araç seç (5 renk, `SİLGİ`, `GERİ AL`, `TEMİZLE`, `OKU`, `KAYDET`) · 5 parmak (`1.0 sn`) = temizle · Başparmak yukarı (`0.85 sn`) = OCR.
- **`SES & ZOOM` Modu:** Tek el Baş↔İşaret = ses (`%0–%100`) · Yumruk (`0.8 sn`) = sessize al/aç · Çift el işaret mesafesi veya `ROCK` hareketi = Zoom (`Ctrl + Scroll`).
- **Genel:** `4 parmak açık` (`0.9 sn`) = sonraki mod · **Kısayollar:** `1/2/3` mod · `SPACE` duraklat · `T` OCR · `C` temizle · `Z` geri al · `S` kaydet · `M` sessiz · `Q/ESC` çıkış.

### Güvenlik ve İpuçları
- El mesafesi ölçümleri bilek–orta parmak kökü uzunluğuna göre **ölçek-normalize** edilir.
- İmleç kontrolünü anında durdurmak için **`SPACE`** tuşunu veya `PyAutoGUI` fail-safe (imleci sol üst köşeye götürme) özelliğini kullanabilirsiniz.
- Zoom işlemi (`Ctrl + Scroll`) her zaman `try/finally` bloğunda çalışır; `Ctrl` tuşu hiçbir koşulda basılı kalmaz.
