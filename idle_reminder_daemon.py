"""
ROBODOST Boşta Bekleme (Idle) Modu Arka Plan İlaç Alarm Servisi (Kamerasız & ROS2 Bağımsız).
- Kamera, OpenCV, YOLO veya PyTorch YÜKLEMEZ (~0% CPU, ~15 MB RAM).
- Robot veya PC bekleme (idle) durumundayken tek başına çalışır; 'medvault.db' içindeki
  kullanıcı ilaç saatlerini takip eder ve vakti geldiğinde ses/LLM grubunun bağlayabileceği
  callback / JSON olayını tetikler.

Kullanım:
    python idle_reminder_daemon.py
"""
import datetime
import json
import time
from robodost_medicine.database import MedVaultDB
from robodost_medicine.reminder_service import MedicationReminderService


def on_alarm_triggered(speech_tr: str, payload: dict):
    """
    Diğer grup (Piper TTS / Merkezi LLM) kendi seslendirme fonksiyonunu doğrudan buraya bağlayabilir
    veya ROS2 ortamında 'ros2 run robodost_medicine reminder_daemon' düğümünü kullanabilir.
    """
    payload_out = dict(payload)
    payload_out["wake_camera_for_verification"] = True
    print("\n" + "=" * 78)
    print(f"⏰ [{datetime.datetime.now().strftime('%H:%M:%S')}] İLAÇ SAATİ ALARMI (IDLE MODU - KAMERA KAPALI)")
    print(f"🔊 [TTS METNİ] : {speech_tr}")
    print(f"📡 [JSON OLAY] : {json.dumps(payload_out, ensure_ascii=False)}")
    print("=" * 78 + "\n")


def main():
    db = MedVaultDB(db_path="medvault.db", seed_defaults=True)
    service = MedicationReminderService(db, on_voice_alert=on_alarm_triggered)

    print("=" * 78)
    print("🌙 ROBODOST Idle (Kamerasız) İlaç Hatırlatma Servisi Aktif!")
    print(f"📂 Veritabanı: {db.db_path}")
    scheduled = [m for m in db.list_medicines() if m.schedule_times]
    if scheduled:
        print("📅 Aktif Saatli İlaçlar:")
        for m in scheduled:
            print(f"   • {m.name:20s} -> {', '.join(m.schedule_times)} ({m.usage_instruction or 'Talimat yok'})")
    else:
        print("ℹ️ Henüz saat kurulmuş ilaç yok (pc_medicine_demo.py içinde [S] ile veya veritabanından ekleyebilirsiniz).")
    print("⏳ Sistem saati dinleniyor... (Çıkış: Ctrl+C)")
    print("=" * 78)

    try:
        while True:
            service.check_clock()
            time.sleep(5.0)
    except KeyboardInterrupt:
        print("\n🛑 Idle hatırlatma servisi durduruldu.")


if __name__ == "__main__":
    main()
