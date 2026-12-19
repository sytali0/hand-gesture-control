# El Hareketleriyle Ekran Kontrolü ve Havada Yazı (OCR)

Web kamerası üzerinden gerçek zamanlı el algılama ve 21 eklem noktası takibi yapan; havada yazı yazıp yazıyı metne çeviren (**OCR**), ekran/fare kontrolü sağlayan, dosya/klasör açabilen, Windows ses seviyesini yöneten ve büyütme/küçültme (**Zoom**) yapabilen Python bilgisayarlı görü uygulaması.

## Öne Çıkan Özellikler

- **Gerçek Zamanlı El Takibi:** Python 3.12 uyumlu modern **MediaPipe Tasks API (`HandLandmarker`, `RunningMode.VIDEO`)** ile 1–2 el iskelet takibi.
- **Havada Yazı Yazma & İz Çıkarma (`YAZI` Modu):** İşaret parmağının ucunu yumuşatarak parlak (glow efektli) iz bırakma, renk seçimi, silgi, geri alma (`undo`), tahta temizleme ve PNG kayıt.
- **Yazıyı Metne Çevirme (OCR):** **`rapidocr-onnxruntime`** ile havada yazılan çizgileri asenkron olarak metne dönüştürür, ekranda gösterir, Unicode-güvenli biçimde Windows panosuna kopyalar ve `outputs/recognized_text.txt` dosyasına kaydeder.
- **Ekran ve Dosya Yönetimi (`EKRAN` Modu):** Windows DPI farkındalıklı fare imleci, sol tık, **çift tıkla dosya/klasör açma**, sağ tık ve sayfa kaydırma (`scroll`).
- **Ses ve Yakınlaştırma Kontrolü (`SES & ZOOM` Modu):** **`pycaw`** ile canlı Windows ana ses düzeyi (`%0–%100`), sesi kapat/aç (`Mute/Unmute`), çift el veya tek el ile büyütme/küçültme (`Ctrl + Scroll`).
- **Çakışmasız Mod Sistemi & Güvenlik:** Kritik işlemler (mod değişimi, tahta temizleme, sesi kapatma, OCR başlatma) yanlış tetiklenmeyi önleyen **basılı tutma onay halkası (hold-to-confirm)** ile korunur.

## Gereksinimler ve Kurulum

- **İşletim Sistemi:** Windows 10 / 11 *(Windows Core Audio / `pycaw` ve DPI farkındalığı nedeniyle)*
- **Python:** 3.12+
- **Donanım:** Dahili veya harici web kamerası

```powershell
git clone https://github.com/sytali0/hand-gesture-control.git
cd hand-gesture-control

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Not:** `assets/hand_landmarker.task` MediaPipe el algılama modeli (~7.8 MB) ilk çalıştırmada otomatik olarak indirilir. `rapidocr-onnxruntime` modelleri de ilk OCR çalıştırmasında yerel olarak önbelleğe alınır.

## Çalıştırma

```powershell
.\.venv\Scripts\python.exe main.py
```

### İsteğe Bağlı Komut Satırı Parametreleri

| Parametre | Açıklama |
|---|---|
| `--camera 1` | Farklı bir kamera indeksi seçer (varsayılan: `0`) |
| `--width 1280 --height 720` | Kamera çözünürlüğünü belirler |
| `--mode control \| draw \| media` | Uygulamayı seçilen modda başlatır (varsayılan: `control`) |
| `--no-os-control` | Gerçek fare, ses ve zoom kontrolünü kapatarak güvenli önizleme sağlar |
| `--self-test` | Kamera açmadan MediaPipe, RapidOCR, VolumeController ve HUD bileşenlerini test eder |

---

## Hangi El Hareketi Ne Yapar?

Uygulama, aynı parmak hareketinin çakışmaması için **3 ayrı mod** (`EKRAN`, `YAZI`, `SES & ZOOM`) ve bir güvenlik durumu (`DURAKLATILDI`) kullanır.

### Genel Hareketler (Tüm Modlarda)

| El Hareketi | İşlev | Not / Süre |
|---|---|---|
| **Üst HUD mod butonlarına dokunma** *(işaret veya iki parmak ile)* | `EKRAN` / `YAZI` / `SES & ZOOM` moduna geçiş | `0.65 sn` buton bekleme |
| **4 parmak açık** *(başparmak kapalı)* | Sıradaki moda geçiş (`EKRAN → YAZI → SES & ZOOM`) | **`0.9 sn`** basılı tutma (onay halkası) |

### Mod 1 — `EKRAN` (Ekran ve Dosya Yönetimi)

| El Hareketi | İşlev | Teknik Detay |
|---|---|---|
| **Sadece işaret parmağı yukarı** | Fare imlecini hareket ettir | Aktif kamera çerçevesi → ekran çözünürlüğü (adaptif yumuşatma + DPI uyumlu) |
| **Başparmak + İşaret kıstırma** | Sol tık | `0.35 sn` debounce |
| **Başparmak + Orta kıstırma** | **Çift tık (dosya / klasör açma)** | `0.75 sn` cooldown |
| **Başparmak + Yüzük kıstırma** | Sağ tık | `0.60 sn` cooldown |
| **İşaret + Orta yukarı + dikey hareket** | Sayfa kaydırma (Scroll) | Yukarı/aşağı hareketle orantılı kaydırma |

### Mod 2 — `YAZI` (Havada Yazı, İz Çıkarma ve OCR)

| El Hareketi | İşlev | Teknik Detay |
|---|---|---|
| **Sadece işaret parmağı yukarı** | Havada yazı yaz / iz bırak | Yumuşatılmış, glow efektli kesintisiz çizgi |
| **İşaret + Orta parmak yukarı** *(veya üst araç çubuğuna dokunma)* | Kalemi kaldır / araç seç | İz bırakmadan gezinme; üst çubuktan **5 renk, `SİLGİ`, `GERİ AL`, `TEMİZLE`, `OKU` (OCR), `KAYDET`** seçimi |
| **5 parmak açık** | Tahtayı tamamen temizle | **`1.0 sn`** basılı tutma (onay halkası) |
| **Başparmak yukarı** | **OCR — Havadaki yazıyı metne çevir** | **`0.85 sn`** basılı tutma; metni HUD'da gösterir, panoya kopyalar ve `outputs/recognized_text.txt` dosyasına ekler |

### Mod 3 — `SES & ZOOM` (Ses ve Yakınlaştırma Kontrolü)

| El Hareketi | İşlev | Teknik Detay |
|---|---|---|
| **Tek el: Başparmak ↔ İşaret mesafesi** *(orta, yüzük, serçe kapalı)* | Windows ana ses seviyesi (**`%0–%100`**) | İki parmağı açıp yaklaştırarak canlı ses ayarı |
| **Tek el: Yumruk** | Sesi kapat / aç (**Mute / Unmute**) | **`0.8 sn`** basılı tutma (onay halkası) |
| **Çift el: İki elin işaret parmağı uçları arası mesafe** | **Büyütme / Küçültme (Zoom In / Out)** | İki eli uzaklaştır = büyüt (`+`), yaklaştır = küçült (`-`) (`Ctrl + Scroll`) |
| **Tek el yedek: İşaret + Serçe yukarı (`ROCK`) + dikey hareket** | Tek elle Zoom In / Out | Yukarı hareket büyütür (`+`), aşağı hareket küçültür (`-`) |

---

## Klavye Kısayolları

| Tuş | İşlev |
|---|---|
| `1` | `EKRAN` moduna geç |
| `2` | `YAZI` moduna geç |
| `3` | `SES & ZOOM` moduna geç |
| `SPACE` | Kontrolü duraklat / devam ettir (`DURAKLATILDI`) |
| `T` | Havadaki yazıyı OCR ile metne çevir |
| `C` | Çizim tahtasını temizle |
| `Z` | Son çizgiyi geri al (Undo) |
| `S` | Çizimi `outputs/` klasörüne PNG olarak kaydet |
| `M` | Sesi kapat / aç (Mute / Unmute) |
| `Q` veya `ESC` | Güvenli çıkış |

## Proje Yapısı

```text
hand-gesture-control/
├── main.py                      # Giriş noktası, CLI argümanları ve ana kamera döngüsü
├── config.py                    # Eşik değerleri, cooldown süreleri, renkler ve düzen ayarları
├── requirements.txt             # Python bağımlılıkları
├── assets/                      # hand_landmarker.task (ilk çalıştırmada otomatik indirilir)
├── outputs/                     # Kaydedilen PNG çizimler ve recognized_text.txt
├── src/
│   ├── hand_tracker.py          # MediaPipe Tasks HandLandmarker (VIDEO modu) & iskelet çizimi
│   ├── gesture_recognizer.py    # 21 eklemden parmak/kıstırma algılama & GestureStabilizer
│   ├── smoothing.py             # Hıza duyarlı adaptif 2D ve skaler yumuşatma filtreleri
│   ├── air_canvas.py            # Havada yazı katmanı, glow, undo, PNG ve OCR ön işleme
│   ├── ocr_engine.py            # Asenkron RapidOCR motoru & Windows Unicode pano kopyalama
│   ├── screen_controller.py     # DPI uyumlu imleç, tık, çift tık, scroll ve Ctrl+Scroll zoom
│   ├── volume_controller.py     # PyCaw Windows ses & Mute kontrolü
│   ├── mode_manager.py          # Mod geçişleri, hold-to-confirm ve sanal buton mantığı
│   └── hud_renderer.py          # Pillow + Segoe UI Türkçe HUD ve göstergeler
└── tests/                       # Otomatik birim ve OCR entegrasyon testleri
```

## Doğrulama ve Testler

```powershell
# Otomatik birim ve RapidOCR entegrasyon testleri
.\.venv\Scripts\python.exe -m pytest -v

# Kamera açmadan bileşen sağlık kontrolü
.\.venv\Scripts\python.exe main.py --self-test
```

## Güvenlik ve İpuçları

- El mesafesi ölçümleri bilek–orta parmak kökü uzunluğuna göre **ölçek-normalize** edilir; kameraya yaklaşıp uzaklaşsanız da kıstırma ve ses eşikleri tutarlı kalır.
- İmleç kontrolünü anında durdurmak için **`SPACE`** tuşunu veya `PyAutoGUI` fail-safe (imleci sol üst köşeye götürme) özelliğini kullanabilirsiniz.
- Zoom işlemi (`Ctrl + Scroll`) her zaman `try/finally` bloğunda çalışır; `Ctrl` tuşu hiçbir koşulda basılı kalmaz.
