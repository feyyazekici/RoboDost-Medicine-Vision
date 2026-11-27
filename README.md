<div align="center">

# 💊 RoboDost-Medicine-Vision

### Assistive Medicine Box Detection, Turkish Yellow Pharmacy Label Parser & Scheduled Dose Safety System for the Visually Impaired

[![License](https://img.shields.io/badge/Code%20License-Apache%202.0-2563eb.svg)](LICENSE)
[![Detector](https://img.shields.io/badge/YOLOv8-Custom%20Medicine%20Box%20Detector-16a34a.svg)](#arch-en)
[![OCR & NLP](https://img.shields.io/badge/Turkish%20Rx%20Parser-Yellow%20Pharmacy%20Sticker%20OCR-f59e0b.svg)](#patterns-en)
[![Safety Shield](https://img.shields.io/badge/Safety-Wrong--Box%20%26%20Duplicate--Dose%20Guard-dc2626.svg)](#features-en)
[![Edge AI](https://img.shields.io/badge/Edge%20AI-Jetson%20Orin%20Nano%20%7C%20PC-76b900.svg)](#ros2-en)
[![ROS2](https://img.shields.io/badge/ROS2-Humble%20%7C%20Jazzy-22314e.svg)](package.xml)
[![Release](https://img.shields.io/badge/Release-v1.0.0%20Weights-0ea5e9.svg)](https://github.com/feyyazekici/RoboDost-Medicine-Vision/releases)

**Author:** Abdullah Feyyaz Ekici

[**🇬🇧 English Documentation**](#en-docs) • [**🇹🇷 Türkçe Dokümantasyon**](#tr-docs) • [**🏗️ Architecture**](#arch-en) • [**🚀 Quick Start**](#quickstart-en) • [**🔌 ROS2 Interface**](#ros2-en) • [**📚 Citation**](#citation)

</div>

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

## 5. Repository Structure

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
---

<a id="tr-docs"></a>

# 🇹🇷 Türkçe Dokümantasyon

## 1. Problem Tanımı ve Motivasyon

Görme engelli ve az gören bireylerin ilaç kullanımında karşılaştığı en kritik tehlike yalnızca kutu adını okuyamamak değildir:
1. Türkiye'de eczanelerin ilaç kutularına sonradan yapıştırdığı **sarı kullanım etiketlerindeki** (*"SABAH 1 AKŞAM 1 TOK"*, *"12 SAAT ARAYLA"*) kişiye özel dozaj talimatları **Braille (kabartma) değildir**,
2. Sonradan görme kaybı yaşayan bireylerin büyük çoğunluğu Braille okuyamaz,
3. Benzer boyutlu kutuların karıştırılması (**yanlış ilaç içme**) veya mükerrer doz alınması ciddi sağlık riski oluşturur.

**RoboDost-Medicine-Vision**, hem **bağımsız bilgisayar uygulaması** hem de **ROS2 Humble/Jazzy paketi (`robodost_medicine`)** olarak çalışan uçtan uca bir yardımcı bilgisayarla görme ve doz güvenlik sistemidir.

---

## 2. Temel Özellikler

1. **Asenkron (Sıfır Donmalı) Çift İş Parçacıklı Boru Hattı (`AccessibleMedicinePipeline`):**
   * YOLOv8 kutu tespiti, Laplacian bulanıklık filtresi ve sesli kadraj yönlendirmesi (*"Kutuyu yaklaştırın / Sağa kaydırın / Sabit tutun"*) ana iş parçacığında **25–30 FPS** çalışırken, `CLAHE` + `EasyOCR` işlemi arka plan iş parçacığında yürütülür.
2. **Gölgeye Dayanıklı HSV Sarı Etiket Bölütleme (`YellowLabelDetector`):**
   * Kutu içinde `< 1 ms` sürede çift geçişli HSV maskeleme yaparak (`V = 32` gölge seviyesine kadar) sarı eczane etiketini ayırır; kutu adı okunurken sarı etiketi maskeleyerek metin karışmasını önler.
3. **Türkçe Reçete ve Doğal Sesli Saat Çözümleyici (`TurkishPrescriptionParser`):**
   * *"Tok karnına"* ifadesinden keyfi saat üretmez; **doz periyodunu (`6 / 8 / 12 / 24 saat`)**, ilaç formunu ve özel uyarıları çıkarır. Kullanıcı yalnızca ilk doz saatini (`"10:30"` veya `"sabah 10 buçuk"`) verdiğinde tüm günlük döngüyü (`["10:30", "22:30"]`) otomatik hesaplar *(Örnek tablo için yukarıdaki [Section 4](#patterns-en) bölümüne bakınız).*
4. **Kişisel `SQLite` Ecza Dolabı (`MedVaultDB`) & Yanlış Kutu / Çift Doz Kalkanı:**
   * Çok-kareli kayıt moduyla ilacın adını, mg bilgisini, renk histogramını ve sarı etiket kuralını yerel `medvault.db` veritabanına kaydeder; ilaç saatinde yanlış kutu gösterilirse sesli güvenlik uyarısı üretir.

---

## 3. Hızlı Kurulum ve Çalıştırma

### A) PC / Dizüstü Bağımsız Çalıştırma (ROS2 Gerektirmez)
```bash
git clone https://github.com/feyyazekici/RoboDost-Medicine-Vision.git
cd RoboDost-Medicine-Vision
pip install -r requirements.txt
pip uninstall -y opencv-python-headless && pip install --force-reinstall --no-deps opencv-python
python pc_medicine_demo.py
```

### B) ROS2 Humble / Jazzy ve NVIDIA Jetson Orin Nano Entegrasyonu
```bash
cd ~/ros2_ws/src
git clone https://github.com/feyyazekici/RoboDost-Medicine-Vision.git
cd ~/ros2_ws
colcon build --packages-select robodost_medicine
source install/setup.bash

# (İsteğe Bağlı) YOLOv8 FP16 TensorRT motoru üretimi (CUDA varsa otomatik algılanır):
python3 src/RoboDost-Medicine-Vision/models/export_tensorrt.py

# 1) 7/24 Bekleme (IDLE) Hatırlatma Servisi (~0% CPU):
ros2 run robodost_medicine reminder_daemon

# 2) Görsel Doğrulama ve Kayıt Düğümü:
ros2 run robodost_medicine medicine_node
```

---

## 📄 License & Notice / Lisans ve Bildirimler

* **Source Code / Kaynak Kodu:** [Apache License 2.0](LICENSE) — Copyright © 2026 **Abdullah Feyyaz Ekici**.
* **Third-Party Licenses & Medical Disclaimer:** Please review [NOTICE](NOTICE) regarding runtime dependencies (including Ultralytics YOLO licensing terms) and the assistive non-medical-device disclaimer.

---

<a id="citation"></a>

## 📚 Citation / Atıf

If you use **RoboDost-Medicine-Vision** in your research or robotics project, please cite / Çalışmalarınızda kullanırsanız lütfen aşağıdaki şekilde atıf yapınız:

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
