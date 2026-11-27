<div align="center">

# 💊 RoboDost-Medicine-Vision

### Assistive Medicine Box Detection, Turkish Yellow Pharmacy Label Parser & Scheduled Dose Safety System for the Visually Impaired

[![Code License](https://img.shields.io/badge/License-Apache%202.0-2563eb.svg)](LICENSE)
[![Detector](https://img.shields.io/badge/YOLOv8-Custom%20Medicine%20Box%20Detector-16a34a.svg)](#mimari-ve-çalışma-akışı)
[![OCR & NLP](https://img.shields.io/badge/Turkish%20Rx%20Parser-Yellow%20Pharmacy%20Sticker%20OCR-f59e0b.svg)](#desteklenen-sarı-etiket-ve-sesli-saat-kalıpları)
[![Safety Shield](https://img.shields.io/badge/Safety-Wrong--Box%20%26%20Duplicate--Dose%20Guard-dc2626.svg)](#temel-özellikler)
[![Edge AI](https://img.shields.io/badge/Edge%20AI-Jetson%20Orin%20Nano%20%7C%20PC-76b900.svg)](#b-robot-ekibi-için-ros2--nvidia-jetson-orin-nano-entegrasyonu)
[![ROS2](https://img.shields.io/badge/ROS2-Humble%20%7C%20Jazzy-22314e.svg)](package.xml)

**Author / Geliştirici:** Abdullah Feyyaz Ekici

[**🇹🇷 Türkçe Dokümantasyon**](#-türkçe-dokümantasyon) • [**🇬🇧 English Documentation**](#-english-documentation) • [**🏗️ Architecture**](#-mimari-ve-çalışma-akışı) • [**🚀 Quick Start**](#-hızlı-kurulum-ve-çalıştırma) • [**📚 Citation**](#-atıf--citation)

</div>

---

# 🇹🇷 Türkçe Dokümantasyon

## 🎯 Problem Tanımı ve Motivasyon

Görme engelli ve az gören bireylerin günlük ilaç kullanımında karşılaştığı en kritik risk yalnızca ilaç kutusunun adını ayırt edememek değildir:
1. Türkiye'de eczanelerin ilaç kutularının üzerine sonradan yapıştırdığı **sarı renkli kullanım etiketlerindeki** (*"SABAH 1 AKŞAM 1 TOK"*, *"12 SAAT ARAYLA"*, *"KAHVALTIDAN YARIM SAAT ÖNCE"*) kişiye özel dozaj talimatları **Braille (kabartma) değildir**,
2. İleri yaşta veya sonradan görme kaybı yaşayan bireylerin büyük çoğunluğu kutu üzerindeki kabartma yazıları okuyamaz,
3. Benzer boyutlu kutuların karıştırılması (**yanlış ilaç içme**) veya ilacın içilip içilmediğinin unutulması (**mükerrer doz alma**) ciddi sağlık tehlikesi yaratır.

**RoboDost-Medicine-Vision**, bu problemi uçtan uca çözmek üzere tasarlanmış; hem **bağımsız masaüstü/dizüstü uygulaması** hem de yardımcı robotlar (**NVIDIA Jetson Orin Nano + ROS2 Humble/Jazzy**) üzerinde tak-çalıştır düğüm olarak çalışan asenkron bir yardımcı bilgisayarla görme (assistive computer vision) sistemidir.

---

## 🏗️ Mimari ve Çalışma Akışı

```mermaid
flowchart TB
    A["Kamera Akışı (25–30 FPS Ana İş Parçacığı)"] --> B["YOLOv8 İlaç Kutusu Tespiti\n(models/best.pt / TensorRT FP16)"]
    B --> C["Laplacian Keskinlik & Sesli Kadraj Kılavuzu\n('Yaklaştırın / Sağa Kaydırın / Sabit Tutun')"]
    C --> D["Çift Geçişli HSV Sarı Etiket Bölütleme\n(< 1 ms, Gölgeye Dayanıklı V >= 32)"]
    D --> E["Bloklamayan Arka Plan OCR İş Parçacığı\n(CLAHE LAB İyileştirme + EasyOCR TR/EN)"]
    E --> F["Kutu Başlığı Ağırlıklı Eşleştirme\n(Punto Boyutu Ağırlığı + RapidFuzz + HSV Histogram)"]
    E --> G["TurkishPrescriptionParser\n(Periyot, Doz Adedi, Aç/Tok & Özel Uyarı Çözümleme)"]
    F & G --> H["Kişisel SQLite Ecza Dolabı (MedVaultDB)"]
    H --> I["Saatli Doz Servisi & Güvenlik Kalkanı\n(Yanlış Kutu Uyarısı + Çift Doz Engeli + Piper TTS)"]
```

---

## ✨ Temel Özellikler

1. **Asenkron (Sıfır Donmalı) Çift İş Parçacıklı Boru Hattı (`AccessibleMedicinePipeline`):**
   * Kamera akışı ve YOLOv8 kutu tespiti ana iş parçacığında **25–30 FPS** hızında kesintisiz çalışırken, ağır Türkçe/İngilizce OCR işlemi arka plan iş parçacığında (`worker thread`) yürütülür; arayüz veya robot kamera akışı hiçbir zaman donmaz.
2. **Gölgeye Dayanıklı Sarı Eczane Etiketi Bölütleme (`YellowLabelDetector`):**
   * Tespit edilen ilaç kutusu içinde `< 1 ms` sürede çift geçişli HSV renk maskelemesi yaparak (ters ışık ve gölge altında `V = 32` parlaklığa kadar) sarı eczane etiketini kutu tasarımından ayırır. Kutu adı okunurken sarı etiket bölgesi maskelenerek yanlış metin karışması önlenir.
3. **Tıbbi Prensiplere Uygun Türkçe Reçete Çözümleyici (`TurkishPrescriptionParser`):**
   * *"Tok karnına"* gibi ifadelerden keyfi sabit saat uydurmak yerine **doz aralığını (`6 / 8 / 12 / 24 saat`)**, günlük kullanım sıklığını, ilaç formunu (*tablet, kapsül, saşe, damla, flakon*) ve özel notları (*mide koruyucu, kas gevşetici, antibiyotik, çiğnemeden yutunuz*) çıkarır.
   * **Tek Başlangıç Saatinden Otomatik Döngü Hesabı:** Örneğin sarı etiketinde `12 SAAT ARAYLA` veya `2X1` yazan bir antibiyotik için kullanıcı yalnızca ilk dozu içeceği saati (`"10:30"` veya sesli `"sabah 10 buçuk"`) söylediğinde sistem tüm günün doz takvimini (`["10:30", "22:30"]`) otomatik oluşturur.
4. **Kişisel Lokal `SQLite` Ecza Dolabı (`MedVaultDB`):**
   * Çok-kareli kayıt modu (`Enrollment`) ile ilacın ticari adını, miligramını, 2B HSV renk histogramını ve sarı etiket talimatını yerel `medvault.db` veritabanına kaydeder. Sonraki günlerde kutunun **sarı etiketsiz arka yüzü** kameraya tutulsa bile kayıtlı kullanım talimatını eksiksiz seslendirir.
5. **Yanlış İlaç ve Mükerrer Doz Güvenlik Kalkanı (`MedicationReminderService`):**
   * İlaç saati geldiğinde sesli bildirim üretir ve kutunun kameraya gösterilerek doğrulanmasını ister.
   * Kullanıcı o saatte içmesi gereken ilaç yerine **başka bir ilaç kutusunu** gösterirse **"DİKKAT! Yanlış ilaç kutusu"** uyarısı verir; kısa süre önce doğrulanmış bir ilacı tekrar gösterirse **çift doz uyarısı** üretir.
   * Robot bekleme (`IDLE`) modundayken kamera ve GPU kapalı halde **`~%0 CPU`** tüketen bağımsız `idle_reminder_daemon.py` servisi 7/24 nöbet tutar.

---

## 📋 Desteklenen Sarı Etiket ve Sesli Saat Kalıpları

| Eczane Sarı Etiket Örneği | Çözümlenen Yapısal Çıktı | Kullanıcı Saat Girdisi | Otomatik Alarm Takvimi |
| :--- | :--- | :--- | :---: |
| `SABAH 1 AKŞAM 1 TOK KARNINA` | `Sabah 1 adet, Akşam 1 adet — tok karnına (12 sa)` | `"09:00"` | `09:00, 21:00` |
| `3X1 AÇ KARNINA ANTİBİYOTİK` | `Günde 3 kez (8 saat arayla 1 adet) — aç karnına` | `"08:00"` | `08:00, 16:00, 00:00` |
| `KAHVALTIDAN YARIM SAAT ÖNCE 1 DEFA MİDE KORUYUCU` | `Günde 1 kez — kahvaltıdan yarım saat önce, mide koruyucu` | `"sabah 8 buçuk"` | `08:30` |
| `12 SAAT ARAYLA ÇİĞNEMEDEN SUYLA YUTUNUZ` | `12 saat arayla (günde 2 kez) — çiğnemeden suyla yutunuz` | `"10:30"` | `10:30, 22:30` |
| `AĞRI KESİCİ TOK` | `Tok karnına, ağrı kesici` | `"yok"` / `""` | *(Alarmsız / İhtiyaç halinde)* |

---

## 📂 Depo Klasör Yapısı

```text
RoboDost-Medicine-Vision/
├── models/
│   ├── best.pt                          # Eğitilmiş YOLOv8 ilaç kutusu tespit modeli (18.7 MB)
│   └── export_tensorrt.py               # Jetson Orin Nano FP16 TensorRT (.engine) dönüştürücü
├── robodost_medicine/
│   ├── __init__.py
│   ├── pipeline.py                      # Asenkron YOLOv8 + CLAHE OCR + Kadraj Kılavuzu motoru
│   ├── yellow_label.py                  # HSV sarı etiket bölütleme & Türkçe reçete/saat çözümleyici
│   ├── database.py                      # SQLite kişisel ecza dolabı (MedVaultDB) ve doz geçmişi
│   ├── reminder_service.py              # Saatli alarm, yanlış kutu ve mükerrer doz güvenlik servisi
│   ├── medicine_node.py                 # ROS2 kamera okuma, sesli yönlendirme ve kayıt düğümü
│   └── reminder_daemon_node.py          # ROS2 ultra-hafif 7/24 bekleme (IDLE) hatırlatma düğümü
├── pc_medicine_demo.py                  # ROS2 gerektirmeyen bağımsız PC canlı kamera uygulaması
├── idle_reminder_daemon.py              # Bağımsız PC/Robot 7/24 arka plan hatırlatma servisi
├── package.xml & setup.py               # Standart ROS2 ament_python paket yapılandırması
├── requirements.txt                     # Python bağımlılıkları
├── LICENSE                              # Apache-2.0 açık kaynak lisansı
└── CITATION.cff                         # Akademik atıf üstverisi
```

---

## 🚀 Hızlı Kurulum ve Çalıştırma

### A) PC / Laptop Üzerinde Bağımsız Çalıştırma (ROS2 Gerektirmez)
```bash
git clone https://github.com/feyyazekici/RoboDost-Medicine-Vision.git
cd RoboDost-Medicine-Vision
pip install -r requirements.txt

# Not: EasyOCR kurulum sırasında penceresiz opencv-python-headless yüklediği için GUI kamera penceresini etkinleştirin:
pip uninstall -y opencv-python-headless && pip install --force-reinstall --no-deps opencv-python

python pc_medicine_demo.py
```

#### ⌨️ Etkileşimli Klavye Kontrolleri (`pc_medicine_demo.py`)
* **`[e]`** — **Yeni İlaç Kayıt Modu (`Enrollment`):** Kutuyu 4 net kare boyunca tarayıp kutu adını, renk imzasını ve sarı etiket talimatını `medvault.db` veritabanına kaydeder.
* **`[s]`** — **Saat / Periyot Ayarı:** Kayıtlı bir ilacın içme saatini günceller, sarı etiketteki periyoda göre otomatik hesaplar veya alarmı kapatır.
* **`[t]`** — **Canlı Alarm & Yanlış Kutu Simülasyonu:** Demo ve testler için anlık ilaç vakti tetikler (doğru kutu onayı ve yanlış kutu güvenlik uyarısını canlı test etmenizi sağlar).
* **`[l]`** — **Ecza Dolabı Listesi:** Kayıtlı tüm ilaçları, doz kurallarını ve saatlerini konsolda listeler.
* **`[q]`** — Çıkış.

---

### B) Robot Ekibi İçin ROS2 & NVIDIA Jetson Orin Nano Entegrasyonu

Whisper STT, Merkezi LLM ve Piper TTS modülleri hiçbir özel derleme bağımlılığına ihtiyaç duymadan doğrudan standart `std_msgs/String` ve `sensor_msgs/Image` kanallarıyla haberleşir:

```bash
cd ~/ros2_ws/src
git clone https://github.com/feyyazekici/RoboDost-Medicine-Vision.git
cd ~/ros2_ws
colcon build --packages-select robodost_medicine
source install/setup.bash

# (İsteğe Bağlı) Jetson Orin Nano üzerinde YOLOv8 FP16 TensorRT hızlandırması:
python3 src/RoboDost-Medicine-Vision/models/export_tensorrt.py

# 1) 7/24 Bekleme (IDLE) Hatırlatma Servisi (Kamera/GPU kapalıyken ~0% CPU):
ros2 run robodost_medicine reminder_daemon

# 2) Kamera ile İlaç Okuma, Kayıt ve Güvenlik Doğrulama Düğümü:
ros2 run robodost_medicine medicine_node
```

#### 🔌 ROS2 Haberleşme Arayüzü (TTS, STT ve LLM Ekibi İçin)
| Topic Adı | Mesaj Tipi | Yön | Açıklama |
| :--- | :--- | :---: | :--- |
| `/camera/image_raw` | `sensor_msgs/Image` | Giriş | Robot kamerasından gelen ham görüntü akışı |
| **`/robodost/tts_speak`** | **`std_msgs/String`** | **Çıkış** | **Piper TTS motorunun doğrudan seslendireceği Türkçe cümle** (kadraj yönlendirmesi, sarı etiket talimatı, doğru/yanlış ilaç uyarısı) |
| `/robodost/medication_reminder` | `std_msgs/String` | Çıkış | Vakti gelen ilacın yapılandırılmış JSON bildirimi (LLM bağlamı için) |
| `/robodost/vision_update` | `VisionUpdate` / `String` | Çıkış | Anlık tespit edilen ilaç adı ve eşleşme güven skoru |
| **`/robodost/medicine_command`** | **`std_msgs/String`** | **Giriş** | STT/LLM komut kanalı: `"ENROLL:AUGMENTIN 1000 MG\|09:30"`, `"SET_TIME:AUGMENTIN\|10:30"`, `"SET_TIME:PAROL\|iptal"`, `"DEMO_REMINDER"` |

---
---

# 🇬🇧 English Documentation

## 🎯 Overview

**RoboDost-Medicine-Vision** is an assistive computer vision and medication safety framework designed for blind and visually impaired individuals, running both as a **standalone PC application** and as a **plug-and-play ROS2 package (`robodost_medicine`)** on **NVIDIA Jetson Orin Nano**.

In Türkiye, pharmacists attach custom **yellow dosage stickers** (*e.g., "1 morning, 1 evening after meals"*, *"every 12 hours"*) onto medicine boxes. These stickers lack Braille, and most individuals with late-onset vision loss do not read Braille. **RoboDost-Medicine-Vision** combines a custom **YOLOv8 medicine box detector (`models/best.pt`)**, a sub-millisecond shadow-resilient **HSV Yellow Label Segmenter**, an **asynchronous non-blocking bilingual OCR worker (`EasyOCR` + `CLAHE`)**, a **Turkish Prescription NLP Parser**, and a **local `SQLite` Personal Medicine Vault (`MedVaultDB`)** with real-time **Wrong-Box and Duplicate-Dose Safety Shields**.

### Key Highlights
* **Non-Blocking 25–30 FPS Vision Loop:** YOLOv8 detection, Laplacian blur filtering, and audio framing guidance (*"Move closer"*, *"Shift right"*, *"Hold steady"*) run at full camera frame rate while OCR executes asynchronously in a background thread.
* **Dual-Pass HSV Yellow Sticker Isolation & Font-Height Weighted Box Matching:** Masks out the yellow sticker during box-brand OCR so handwritten/printed dosage words never pollute brand matching, while prioritizing large-font trade names and filtering out pharmaceutical company stopwords (`Sandoz`, `Pfizer`, `Abdi İbrahim`, etc.).
* **Smart Period Expansion:** Never invents arbitrary alarm times from *"after meals"* alone; instead extracts clinical intervals (`6h / 8h / 12h / 24h`) and expands a single user-chosen start time (e.g. `"10:30"` or spoken Turkish `"sabah 10 buçuk"`) into the full 24-hour schedule (`["10:30", "22:30"]`).
* **Wrong-Medicine & Double-Dose Guard:** Alerts the user immediately if they hold up the wrong medicine box during a scheduled reminder window or attempt to take an already-verified dose twice.

### Quick Start (English)
```bash
git clone https://github.com/feyyazekici/RoboDost-Medicine-Vision.git
cd RoboDost-Medicine-Vision
pip install -r requirements.txt
pip uninstall -y opencv-python-headless && pip install --force-reinstall --no-deps opencv-python
python pc_medicine_demo.py
```

---

## 📄 Lisans / License

Bu proje **Apache License 2.0** açık kaynak lisansı altında **Abdullah Feyyaz Ekici** tarafından lisanslanmıştır. Ayrıntılar için [LICENSE](LICENSE) dosyasına bakınız.

---

## 📚 Atıf / Citation

Bu yazılımı veya mimariyi akademik çalışmalarınızda ya da yardımcı robotik projelerinizde kullanırsanız lütfen aşağıdaki şekilde atıf yapınız / If you use **RoboDost-Medicine-Vision** in your research or robotics project, please cite:

```bibtex
@software{ekici2026robodost_medicine,
  author       = {Ekici, Abdullah Feyyaz},
  title        = {RoboDost-Medicine-Vision: Accessible Personal Medicine Enrollment, Turkish Pharmacy Label Parser, and Scheduled Safety Verification},
  year         = {2026},
  version      = {1.0.0},
  license      = {Apache-2.0}
}
```
