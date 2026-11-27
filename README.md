<div align="center">

# 💊 RoboDost-Medicine-Vision

### Görme Engelli Bireyler İçin Yardımcı İlaç Kutusu Tanıma, Türkçe Sarı Eczane Etiketi Çözümleyici ve Planlı Doz Güvenlik Sistemi
*Assistive Medicine Box Detection, Turkish Yellow Pharmacy Label Parser & Scheduled Dose Safety System for the Visually Impaired*

[![License](https://img.shields.io/badge/Code%20License-Apache%202.0-2563eb.svg)](LICENSE)
[![Detector](https://img.shields.io/badge/YOLOv8-Custom%20Medicine%20Box%20Detector-16a34a.svg)](#arch-tr)
[![OCR & NLP](https://img.shields.io/badge/Turkish%20Rx%20Parser-Yellow%20Pharmacy%20Sticker%20OCR-f59e0b.svg)](#patterns-tr)
[![Safety Shield](https://img.shields.io/badge/Safety-Wrong--Box%20%26%20Duplicate--Dose%20Guard-dc2626.svg)](#features-tr)
[![Edge AI](https://img.shields.io/badge/Edge%20AI-Jetson%20Orin%20Nano%20%7C%20PC-76b900.svg)](#ros2-tr)
[![ROS2](https://img.shields.io/badge/ROS2-Humble%20%7C%20Jazzy-22314e.svg)](package.xml)
[![Release](https://img.shields.io/badge/Release-v1.0.0%20Weights-0ea5e9.svg)](https://github.com/feyyazekici/RoboDost-Medicine-Vision/releases)

**Geliştirici / Author:** Abdullah Feyyaz Ekici

[**🇹🇷 Türkçe Dokümantasyon**](#tr-docs) • [**🇬🇧 English Documentation**](#en-docs) • [**🏗️ Mimari**](#arch-tr) • [**🚀 Hızlı Kurulum**](#quickstart-tr) • [**🔌 ROS2 Arayüzü**](#ros2-tr) • [**📚 Atıf / Citation**](#citation)

</div>

---

<a id="tr-docs"></a>

# 🇹🇷 Türkçe Dokümantasyon

## 1. Problem Tanımı ve Motivasyon

Görme engelli ve az gören bireylerin günlük ilaç kullanımında karşılaştığı en kritik risk yalnızca kutu adını okuyamamak değildir:
1. **Braille İçermeyen Sarı Eczane Etiketleri:** Türkiye'de eczaneler ilaç kutularına hastaya özel dozaj talimatlarını içeren **sarı etiketler** (*ör. "SABAH 1 AKŞAM 1 TOK"*, *"12 SAAT ARAYLA"*, *"KAHVALTIDAN YARIM SAAT ÖNCE"*) yapıştırır. Bu etiketler hiçbir zaman Braille (kabartma) alfabesiyle basılmaz.
2. **Sonradan Görme Kaybında Düşük Braille Okuryazarlığı:** İleri yaşta veya sonradan görme kaybı yaşayan bireylerin büyük çoğunluğu Braille kutu yazılarını okuyamaz.
3. **Yanlış Kutu ve Çift Doz Tehlikesi:** Benzer boyutlu ilaç kutuları kolayca karıştırılabilir; ilaç saatinde yanlış kutunun alınması veya aynı dozun iki kez içilmesi ciddi sağlık riski doğurur.

**RoboDost-Medicine-Vision**, hem **bağımsız masaüstü/dizüstü uygulaması** hem de **NVIDIA Jetson Orin Nano** gibi gömülü platformları hedefleyen bir **ROS2 Humble/Jazzy paketi (`robodost_medicine`)** olarak çalışan uçtan uca yardımcı bilgisayarla görme boru hattı sunar.

---

<a id="arch-tr"></a>

## 2. Asenkron Çok İş Parçacıklı Mimari

```mermaid
flowchart TB
    A["Kamera Akışı (25–30 FPS Ana İş Parçacığı)"] --> B["YOLOv8 İlaç Kutusu Tespiti\n(models/best.pt veya TensorRT FP16 .engine)"]
    B --> C["Laplacian Netlik ve Sesli Kadraj Yönlendirme\n('Yaklaştırın / Sağa kaydırın / Sabit tutun')"]
    C --> D["Çift Geçişli HSV Sarı Etiket Bölütleme\n(< 1 ms, Gölgeye Dayanıklı V >= 32)"]
    D --> E["Engelsiz Arka Plan OCR İş Parçacığı\n(LAB CLAHE İyileştirme + EasyOCR TR/EN)"]
    E --> F["Yazı Boyu Ağırlıklı Kutu Marka Eşleştirme\n(RapidFuzz Token-Set + 2B HSV Renk Histogramı)"]
    E --> G["TurkishPrescriptionParser\n(Doz Aralığı, Adet, Aç/Tok Kuralı ve Klinik Notlar)"]
    F & G --> H["Kişisel SQLite Ecza Dolabı (MedVaultDB)"]
    H --> I["Zamanlanmış Hatırlatma Servisi ve Güvenlik Kalkanı\n(Yanlış Kutu Uyarısı + Çift Doz Koruması + TTS)"]
```

<a id="features-tr"></a>

## 3. Temel Yetenekler

1. **Sıfır Donmalı Asenkron Görüntü & OCR Boru Hattı (`AccessibleMedicinePipeline`):**
   * YOLOv8 kutu tespiti, Laplacian bulanıklık elemesi ve gerçek zamanlı sesli kadraj yönlendirmesini ana iş parçacığında **25–30 FPS** çalıştırırken, çift dilli `EasyOCR` (`tr`, `en`) + `CLAHE` kontrast iyileştirme işlemini arka plan iş parçacığına devreder.
2. **Gölgeye Dayanıklı Çift Geçişli HSV Sarı Etiket Dedektörü (`YellowLabelDetector`):**
   * Tespit edilen ilaç kutusu içindeki sarı eczane etiketlerini `< 1 ms` sürede böler (`V = 32` gölge seviyesine kadar dayanıklı). Kutu ticari adı okunmadan önce sarı etiket bölgesini otomatik maskeleyerek el yazısı/baskı dozaj metinlerinin marka eşleştirmesini bozmasını engeller.
3. **Klinik Tutarlı Türkçe Reçete Çözümleyici (`TurkishPrescriptionParser`):**
   * Yalnızca *"tok karnına"* ifadesinden keyfi alarm saati uydurmaz; doz periyotlarını (`6 / 8 / 12 / 24 saat`), günlük sıklıkları (`2X1`, `GÜNDE 3 DEFA`), ilaç formlarını (*tablet, kapsül, saşe, damla, flakon*) ve klinik uyarıları (*mide koruyucu, kas gevşetici, antibiyotik, çiğnemeden yutunuz*) çıkarır.
   * **Tek-Çapa Takvim Genişletme:** Kullanıcı 12 saat aralıklı bir ilaç için yalnızca ilk doz saatini (`"10:30"` veya sesli `"sabah 10 buçuk"`) verdiğinde sistem tüm 24 saatlik döngüyü (`["10:30", "22:30"]`) otomatik hesaplar.
4. **Kişisel Yerel `SQLite` Ecza Dolabı (`MedVaultDB`):**
   * Çok-kareli kayıt moduyla ilacın ticari adını, mg bilgisini, 2B HSV renk histogramını ve çözümlenmiş sarı etiket kurallarını yerel `medvault.db` veritabanında saklar. Sonraki günlerde kutunun **etiketsiz arka yüzü** gösterilse bile tüm kullanım talimatları hatırlanır ve seslendirilir.
5. **Yanlış Kutu ve Çift Doz Güvenlik Kalkanı (`MedicationReminderService`):**
   * Aktif hatırlatma penceresinde kullanıcı farklı bir ilaç kutusu gösterirse anında uyarı (**"DİKKAT! Yanlış ilaç kutusu"**) verir; halihazırda alınmış bir doz tekrar okutulursa çift doz uyarısı yapar.
   * Kamera ve GPU kapalıyken 7/24 arka plan takibi yapan ultra-hafif `idle_reminder_daemon.py` (`~%0 CPU`, `~15 MB RAM`) servisini içerir.

---

<a id="patterns-tr"></a>

## 4. Desteklenen Türkçe Sarı Etiket ve Sesli Saat Örnekleri

| Sarı Eczane Etiketi Metni | Çözümlenen Yapısal Çıktı | Kullanıcı Saat Girişi | Üretilen Takvim |
| :--- | :--- | :--- | :---: |
| `SABAH 1 AKŞAM 1 TOK KARNINA` | `Sabah 1, Akşam 1 — tok karnına (12 saat aralıklı)` | `"09:00"` | `09:00, 21:00` |
| `3X1 AÇ KARNINA ANTİBİYOTİK` | `Günde 3 defa (8 saat aralıklı, 1 tablet) — aç karnına, antibiyotik` | `"08:00"` | `08:00, 16:00, 00:00` |
| `KAHVALTIDAN YARIM SAAT ÖNCE 1 DEFA MİDE KORUYUCU` | `Günde 1 defa — kahvaltıdan 30 dk önce, mide koruyucu` | `"sabah 8 buçuk"` | `08:30` |
| `12 SAAT ARAYLA ÇİĞNEMEDEN SUYLA YUTUNUZ` | `12 saat arayla (günde 2 defa) — çiğnemeden suyla yutunuz` | `"10:30"` | `10:30, 22:30` |
| `AĞRI KESİCİ TOK` | `Tok karnına, ağrı kesici (gerektikçe)` | `"yok"` / `""` | *(Sabit alarm yok)* |

---

## 5. Depo Yapısı ve Ağırlık Yönetimi

```text
RoboDost-Medicine-Vision/
├── models/
│   ├── best.pt                          # Eğitilmiş YOLOv8 ilaç kutusu dedektörü (18,7 MB)
│   └── export_tensorrt.py               # Jetson Orin Nano FP16 TensorRT (.engine) dönüştürücü
├── robodost_medicine/
│   ├── __init__.py
│   ├── pipeline.py                      # Asenkron YOLOv8 + CLAHE OCR + Kadraj Yönlendirme motoru
│   ├── yellow_label.py                  # Çift geçişli HSV etiket bölütleme ve Türkçe reçete/saat çözümleyici
│   ├── database.py                      # SQLite kişisel ecza dolabı (MedVaultDB) ve doz kayıtları
│   ├── reminder_service.py              # Planlı hatırlatma, yanlış kutu ve çift doz koruma servisi
│   ├── medicine_node.py                 # ROS2 kamera doğrulama, kayıt ve TTS yayın düğümü
│   └── reminder_daemon_node.py          # ROS2 sıfır-GPU 7/24 bekleme hatırlatma düğümü
├── pc_medicine_demo.py                  # Bağımsız PC canlı kamera uygulaması (ROS2 gerektirmez)
├── idle_reminder_daemon.py              # Bağımsız 7/24 arka plan hatırlatma servisi
├── package.xml & setup.py               # ROS2 ament_python derleme yapılandırması
├── requirements.txt                     # Python çalışma zamanı bağımlılıkları
└── LICENSE, NOTICE, CITATION.cff
```

> **Ağırlık Depolama Politikası:** Temel `v1.0.0` dedektör ağırlığı (`models/best.pt`, `18,7 MB`) tek komutla çevrimdışı kurulum için repoda yer almakta ve [**GitHub Releases (`v1.0.0`)**](https://github.com/feyyazekici/RoboDost-Medicine-Vision/releases) altında arşivlenmektedir. Sonraki model sürümleri (`v1.1+`) yalnızca GitHub Releases üzerinden dağıtılacaktır.

---

<a id="quickstart-tr"></a>

## 6. Hızlı Kurulum ve ROS2 Dağıtımı

### A) Bağımsız PC / Dizüstü Çalıştırma (ROS2 Gerektirmez)
```bash
git clone https://github.com/feyyazekici/RoboDost-Medicine-Vision.git
cd RoboDost-Medicine-Vision
pip install -r requirements.txt

# EasyOCR'ın headless OpenCV kurulumu sonrası GUI pencere desteğini geri yükleyin:
pip uninstall -y opencv-python-headless && pip install --force-reinstall --no-deps opencv-python

python pc_medicine_demo.py
```
* **Pencere İçi Klavye Kontrolleri:** **`[e]`** Yeni kutu kaydet (4 kare çekim) • **`[s]`** Doz saatini ayarla/güncelle/iptal et • **`[t]`** Anlık hatırlatma ve yanlış kutu doğrulama testi • **`[l]`** Ecza dolabını listele • **`[q]`** Çıkış.

<a id="ros2-tr"></a>

### B) ROS2 Humble / Jazzy ve NVIDIA Jetson Orin Nano Entegrasyonu
```bash
cd ~/ros2_ws/src
git clone https://github.com/feyyazekici/RoboDost-Medicine-Vision.git
cd ~/ros2_ws
colcon build --packages-select robodost_medicine
source install/setup.bash

# (İsteğe Bağlı) FP16 TensorRT motoru üretimi (models/best.engine, CUDA varsa otomatik algılanır):
python3 src/RoboDost-Medicine-Vision/models/export_tensorrt.py

# 1) 7/24 Bekleme (IDLE) Hatırlatma Servisi (Kamera & GPU kapalıyken ~%0 CPU):
ros2 run robodost_medicine reminder_daemon

# 2) Görsel Kutu/Etiket Doğrulama ve Kayıt Düğümü:
ros2 run robodost_medicine medicine_node
```

#### ROS2 Topic Arayüzü (TTS, STT ve LLM Entegrasyonu)
| Topic Adı | Mesaj Türü | Yön | Açıklama |
| :--- | :--- | :---: | :--- |
| `/camera/image_raw` | `sensor_msgs/Image` | Giriş | Ham robot kamera görüntü akışı |
| **`/robodost/tts_speak`** | **`std_msgs/String`** | **Çıkış** | Alt akış TTS motorları (ör. Piper) için doğal Türkçe seslendirme metni |
| `/robodost/medication_reminder` | `std_msgs/String` | Çıkış | Yapılandırılmış JSON hatırlatma olayı (`wake_camera: true` tetikleyicili) |
| `/robodost/vision_update` | `VisionUpdate` / `String` | Çıkış | Tanınan ilaç adı ve güven skoru |
| **`/robodost/medicine_command`** | **`std_msgs/String`** | **Giriş** | Komut kanalı: `"ENROLL:AUGMENTIN 1000 MG\|09:30"`, `"SET_TIME:AUGMENTIN\|10:30"`, `"SET_TIME:PAROL\|iptal"`, `"DEMO_REMINDER"` |

---
---

<a id="en-docs"></a>

# 🇬🇧 English Documentation

## 1. Problem Statement & Motivation

Medication mismanagement poses a severe daily hazard for blind and low-vision individuals:
1. **Non-Braille Pharmacist Dosage Stickers:** In Türkiye, pharmacists attach custom **yellow stickers** (*e.g., "SABAH 1 AKŞAM 1 TOK"*, *"12 SAAT ARAYLA"*, *"KAHVALTIDAN YARIM SAAT ÖNCE"*) onto medicine boxes. These stickers carry patient-specific dosage rules that are never embossed in Braille.
2. **Low Braille Literacy in Late-Onset Vision Loss:** The vast majority of older adults and individuals with acquired visual impairment cannot read Braille packaging.
3. **Wrong-Box & Double-Dosing Hazards:** Similar box dimensions easily lead to taking the wrong medication at a scheduled hour or accidentally taking the same dose twice.

**RoboDost-Medicine-Vision** provides an end-to-end assistive computer vision pipeline that runs both as a **standalone desktop/laptop application** and as a **ROS2 Humble/Jazzy package (`robodost_medicine`)** targeting embedded platforms such as **NVIDIA Jetson Orin Nano**.

---

<a id="arch-en"></a>

## 2. Asynchronous Multi-Thread Architecture

```mermaid
flowchart TB
    A["Camera Stream (25–30 FPS Main Thread)"] --> B["YOLOv8 Medicine Box Detection\n(models/best.pt or TensorRT FP16 .engine)"]
    B --> C["Laplacian Sharpness & Audio Framing Guidance\n('Move closer / Shift right / Hold steady')"]
    C --> D["Dual-Pass HSV Yellow Sticker Segmentation\n(< 1 ms, Shadow-Resilient V >= 32)"]
    D --> E["Non-Blocking Background OCR Worker Thread\n(LAB CLAHE Enhancement + EasyOCR TR/EN)"]
    E --> F["Font-Height Weighted Box Brand Matching\n(RapidFuzz Token-Set + 2D HSV Color Histogram)"]
    E --> G["TurkishPrescriptionParser\n(Interval Hours, Dose Count, Meal Rule & Clinical Notes)"]
    F & G --> H["Personal SQLite Medicine Vault (MedVaultDB)"]
    H --> I["Scheduled Reminder Daemon & Safety Shield\n(Wrong-Box Alert + Duplicate-Dose Guard + TTS Output)"]
```

<a id="features-en"></a>

## 3. Core Capabilities

1. **Zero-Freeze Asynchronous Vision & OCR Pipeline (`AccessibleMedicinePipeline`):**
   * Runs YOLOv8 detection, Laplacian blur rejection, and real-time framing guidance at **25–30 FPS** on the main thread while delegating bilingual `EasyOCR` (`tr`, `en`) + `CLAHE` contrast enhancement to a background worker thread.
2. **Shadow-Resilient Dual-Pass HSV Yellow Sticker Detector (`YellowLabelDetector`):**
   * Segments yellow pharmacy dosage stickers inside detected medicine boxes in `< 1 ms` (tolerant to backlighting and shadows down to `V = 32`). Automatically masks out the sticker region before reading box trade names so handwritten/printed dosage words never pollute brand matching.
3. **Clinically Grounded Turkish Prescription Parser (`TurkishPrescriptionParser`):**
   * Never invents arbitrary alarm timestamps from *"after meals"* alone; extracts dosing intervals (`6h / 8h / 12h / 24h`), daily frequencies (`2X1`, `GÜNDE 3 DEFA`), dosage forms (*tablet, capsule, sachet, drops, vial*), and clinical warnings (*gastric protector, muscle relaxant, antibiotic, swallow whole*).
   * **Single-Anchor Schedule Expansion:** When a user provides only their first dose time (e.g., `"10:30"` or spoken Turkish `"sabah 10 buçuk"`) for an every-12-hour medication, the system automatically computes the full 24-hour cycle (`["10:30", "22:30"]`).
4. **Personal Local `SQLite` Medicine Vault (`MedVaultDB`):**
   * Multi-frame enrollment stores trade name, mg strength, 2D HSV color histogram, and parsed yellow-sticker instructions locally in `medvault.db`. Even if the **unlabeled back side** of the box is shown on subsequent days, full instructions are recalled and spoken.
5. **Wrong-Box & Duplicate-Dose Safety Shield (`MedicationReminderService`):**
   * Issues an immediate warning (**"WARNING! Wrong medicine box"**) if the user holds up a different medication during an active reminder window, and warns against duplicate intake if an already-verified dose is scanned again.
   * Includes an ultra-lightweight `idle_reminder_daemon.py` (`~0% CPU`, `~15 MB RAM` with camera/GPU powered off) for 24/7 background monitoring.

---

<a id="patterns-en"></a>

## 4. Supported Turkish Sticker & Voice Schedule Examples

| Yellow Pharmacy Sticker Text | Parsed Structured Output | User Time Input | Generated Schedule |
| :--- | :--- | :--- | :---: |
| `SABAH 1 AKŞAM 1 TOK KARNINA` | `Morning 1, Evening 1 — after meals (12h interval)` | `"09:00"` | `09:00, 21:00` |
| `3X1 AÇ KARNINA ANTİBİYOTİK` | `3x daily (every 8h, 1 tablet) — before meals, antibiotic` | `"08:00"` | `08:00, 16:00, 00:00` |
| `KAHVALTIDAN YARIM SAAT ÖNCE 1 DEFA MİDE KORUYUCU` | `1x daily — 30 min before breakfast, gastric protector` | `"sabah 8 buçuk"` | `08:30` |
| `12 SAAT ARAYLA ÇİĞNEMEDEN SUYLA YUTUNUZ` | `Every 12h (2x daily) — swallow whole with water` | `"10:30"` | `10:30, 22:30` |
| `AĞRI KESİCİ TOK` | `After meals, analgesic (PRN)` | `"yok"` / `""` | *(No fixed alarm)* |

---

## 5. Repository Structure & Weight Management

```text
RoboDost-Medicine-Vision/
├── models/
│   ├── best.pt                          # Trained YOLOv8 medicine box detector (18.7 MB)
│   └── export_tensorrt.py               # Jetson Orin Nano FP16 TensorRT (.engine) exporter
├── robodost_medicine/
│   ├── __init__.py
│   ├── pipeline.py                      # Asynchronous YOLOv8 + CLAHE OCR + Framing Guidance engine
│   ├── yellow_label.py                  # Dual-pass HSV sticker segmenter & Turkish Rx/time parser
│   ├── database.py                      # SQLite personal medicine vault (MedVaultDB) & dose logs
│   ├── reminder_service.py              # Scheduled reminders, wrong-box & duplicate-dose guard
│   ├── medicine_node.py                 # ROS2 camera verification, enrollment & TTS publisher node
│   └── reminder_daemon_node.py          # ROS2 zero-GPU 24/7 idle reminder watchdog node
├── pc_medicine_demo.py                  # Standalone PC live camera application (no ROS2 required)
├── idle_reminder_daemon.py              # Standalone 24/7 background reminder daemon
├── package.xml & setup.py               # ROS2 ament_python build configuration
├── requirements.txt                     # Python runtime dependencies
└── LICENSE, NOTICE, CITATION.cff
```

> **Weight Storage Policy:** The baseline `v1.0.0` detector checkpoint (`models/best.pt`, `18.7 MB`) is included for single-command offline setup and archived under [**GitHub Releases (`v1.0.0`)**](https://github.com/feyyazekici/RoboDost-Medicine-Vision/releases). Subsequent checkpoints (`v1.1+`) are distributed exclusively via GitHub Releases.

---

<a id="quickstart-en"></a>

## 6. Quick Start & ROS2 Deployment

### A) Standalone PC / Laptop Execution (No ROS2 Required)
```bash
git clone https://github.com/feyyazekici/RoboDost-Medicine-Vision.git
cd RoboDost-Medicine-Vision
pip install -r requirements.txt

# Re-enable OpenCV GUI window support after EasyOCR's headless dependency install:
pip uninstall -y opencv-python-headless && pip install --force-reinstall --no-deps opencv-python

python pc_medicine_demo.py
```
* **In-Window Keyboard Controls:** **`[e]`** Enroll new box (4-frame capture) • **`[s]`** Set/update/clear dose schedule • **`[t]`** Trigger instant reminder & wrong-box verification test • **`[l]`** List vault contents • **`[q]`** Quit.

<a id="ros2-en"></a>

### B) ROS2 Humble / Jazzy & NVIDIA Jetson Orin Nano Integration
```bash
cd ~/ros2_ws/src
git clone https://github.com/feyyazekici/RoboDost-Medicine-Vision.git
cd ~/ros2_ws
colcon build --packages-select robodost_medicine
source install/setup.bash

# (Optional) Export FP16 TensorRT engine (models/best.engine, auto-detected when CUDA is available):
python3 src/RoboDost-Medicine-Vision/models/export_tensorrt.py

# 1) 24/7 Idle Reminder Watchdog (~0% CPU while camera & GPU are off):
ros2 run robodost_medicine reminder_daemon

# 2) Visual Box/Sticker Verification & Enrollment Node:
ros2 run robodost_medicine medicine_node
```

#### ROS2 Topic Interface (TTS, STT & LLM Integration)
| Topic Name | Message Type | Direction | Description |
| :--- | :--- | :---: | :--- |
| `/camera/image_raw` | `sensor_msgs/Image` | Input | Raw robot camera image stream |
| **`/robodost/tts_speak`** | **`std_msgs/String`** | **Output** | Natural Turkish speech output for downstream TTS engines (e.g., Piper) |
| `/robodost/medication_reminder` | `std_msgs/String` | Output | Structured JSON reminder event (includes `wake_camera: true` trigger) |
| `/robodost/vision_update` | `VisionUpdate` / `String` | Output | Recognized medication name and confidence score |
| **`/robodost/medicine_command`** | **`std_msgs/String`** | **Input** | Control channel: `"ENROLL:AUGMENTIN 1000 MG\|09:30"`, `"SET_TIME:AUGMENTIN\|10:30"`, `"SET_TIME:PAROL\|iptal"`, `"DEMO_REMINDER"` |

---

## 📄 Lisans ve Bildirimler / License & Notice

* **Kaynak Kodu / Source Code:** [Apache License 2.0](LICENSE) — Copyright © 2026 **Abdullah Feyyaz Ekici**.
* **Üçüncü Parti Lisanslar ve Tıbbi Feragatname / Third-Party Licenses & Medical Disclaimer:** Çalışma zamanı bağımlılıkları (Ultralytics YOLO lisans koşulları dahil) ve tıbbi cihaz olmayan yardımcı sistem feragatnamesi için lütfen [NOTICE](NOTICE) dosyasını inceleyiniz.

---

<a id="citation"></a>

## 📚 Atıf / Citation

**RoboDost-Medicine-Vision** projesini çalışmalarınızda veya robotik projelerinizde kullanırsanız lütfen aşağıdaki şekilde atıf yapınız / If you use **RoboDost-Medicine-Vision** in your research or robotics project, please cite:

```bibtex
@software{ekici2026robodost_medicine,
  author       = {Ekici, Abdullah Feyyaz},
  title        = {RoboDost-Medicine-Vision: Accessible Personal Medicine Enrollment, Turkish Pharmacy Label Parser, and Scheduled Safety Verification},
  year         = {2026},
  version      = {1.0.0},
  url          = {https://github.com/feyyazekici/RoboDost-Medicine-Vision},
  license      = {Apache-2.0}
}
```
