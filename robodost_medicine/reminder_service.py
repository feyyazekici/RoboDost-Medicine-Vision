import datetime
from typing import Callable
from .database import MedVaultDB, MedicineRecord


class MedicationReminderService:
    """
    Robotun sistem saatine göre (veya demo tetiklemesiyle) ilaç vakitlerini takip eden,
    diğer ekip arkadaşlarının (Piper TTS / LLM grubu) tek bir callback veya ROS2 topic ile
    doğrudan seslendirebileceği Türkçe uyarı cümlelerini üreten servis katmanı.
    """

    def __init__(
        self,
        db: MedVaultDB,
        on_voice_alert: Callable[[str, dict], None] | None = None,
    ):
        self.db = db
        self.on_voice_alert = on_voice_alert

    @staticmethod
    def build_reminder_speech(med: MedicineRecord, hhmm: str) -> str:
        instr = f" ({med.usage_instruction})" if med.usage_instruction else ""
        return (
            f"İlaç saati hatırlatması. Saat {hhmm}. "
            f"{med.name} ilacınızı alma vaktiniz geldi{instr}. "
            f"Güvenli doğrulama için lütfen ilaç kutusunu kameraya gösterin."
        )

    def check_clock(self, now_dt: datetime.datetime | None = None) -> list[tuple[str, dict]]:
        """Periyodik olarak (örn. saniyede veya dakikada bir) çağrılır; vakti gelen ilaç uyarılarını üretir."""
        now = now_dt or datetime.datetime.now()
        due = self.db.get_due_reminders(now_dt=now)
        emitted: list[tuple[str, dict]] = []

        for med, hhmm in due:
            speech = self.build_reminder_speech(med, hhmm)
            payload = {
                "event": "MEDICATION_REMINDER",
                "medicine_id": med.id,
                "medicine_name": med.name,
                "scheduled_time": hhmm,
                "usage_instruction": med.usage_instruction,
                "meal_rule": med.meal_rule,
                "tts_text": speech,
            }
            if self.on_voice_alert:
                self.on_voice_alert(speech, payload)
            emitted.append((speech, payload))
        return emitted

    def trigger_demo_reminder(self, medicine_index: int = 0) -> tuple[str, dict] | None:
        """
        Jüri / sunum demolarında saat 09:00 veya 20:00 olmasını beklemeden
        kayıtlı bir ilaç için anlık sistem saati uyarısı simüle eder!
        """
        meds = self.db.list_medicines()
        if not meds:
            return None
        med = meds[medicine_index % len(meds)]
        now = datetime.datetime.now()
        hhmm = now.strftime("%H:%M")

        # Bugünün aktif bekleyen doz listesine ekle (yanlış kutu / doğru kutu testi yapılabilsin diye)
        with self.db._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO dose_logs (medicine_id, scheduled_date, scheduled_time, notified_at, confirmed_taken_at) "
                "VALUES (?, ?, ?, ?, '')",
                (med.id, now.strftime("%Y-%m-%d"), hhmm, now.isoformat(timespec="seconds")),
            )
            conn.commit()

        speech = self.build_reminder_speech(med, hhmm)
        payload = {
            "event": "MEDICATION_REMINDER_DEMO",
            "medicine_id": med.id,
            "medicine_name": med.name,
            "scheduled_time": hhmm,
            "usage_instruction": med.usage_instruction,
            "meal_rule": med.meal_rule,
            "tts_text": speech,
        }
        if self.on_voice_alert:
            self.on_voice_alert(speech, payload)
        return speech, payload

    def evaluate_recognized_medicine(self, recognized_med: MedicineRecord) -> tuple[str, str]:
        """
        Kamerada bir ilaç kutusu kesin olarak tanındığında:
        1) Aktif bekleyen bir ilaç saati varsa DOĞRU kutu mu YANLIŞ kutu mu kontrol eder!
        2) Kısa süre önce zaten içildiyse mükerrer doz uyarısı verir!
        3) Normal sorgulamaysa ilacın adını ve kayıtlı sarı etiket talimatını seslendirir!
        Dönüş: (durum_kodu, seslendirilecek_turkce_cumle)
        """
        pending = self.db.get_pending_unconfirmed_doses()

        if pending:
            # Bekleyen dozlar arasında eldeki ilaç var mı?
            for p_med, s_time in pending:
                if p_med.id == recognized_med.id:
                    self.db.confirm_dose_taken(recognized_med.id, s_time)
                    instr = recognized_med.usage_instruction or "reçete talimatınıza uygun şekilde"
                    return (
                        "DOSE_CONFIRMED",
                        f"Doğru ilaç onaylandı: {recognized_med.name}. Saat {s_time} dozunuzu {instr} alabilirsiniz.",
                    )

            # Eldeki kutu bekleyen ilaçtan FARKLI! (Kritik hasta güvenliği uyarısı)
            expected_med, exp_time = pending[0]
            return (
                "WRONG_MEDICINE_WARNING",
                f"Dikkat! Elinizdeki kutu {recognized_med.name}. "
                f"Ancak saat {exp_time} dozunuz için {expected_med.name} almanız gerekiyor!",
            )

        # Mükerrer doz kontrolü (son 3 saat içinde zaten onaylandı mı?)
        recent_hhmm = self.db.was_recently_taken_today(recognized_med.id, within_minutes=180)
        if recent_hhmm:
            return (
                "DUPLICATE_DOSE_WARNING",
                f"Uyarı: Bu ilaç {recognized_med.name}. Bugün saat {recent_hhmm} civarında bu ilacı zaten doğruladınız.",
            )

        # Standart bilgi okuma (Sarı etiket talimatıyla birlikte)
        if recognized_med.usage_instruction:
            return (
                "IDENTIFIED",
                f"{recognized_med.name}. Kayıtlı eczane etiketi talimatınız: {recognized_med.usage_instruction}.",
            )
        return ("IDENTIFIED", f"{recognized_med.name} tespit edildi.")
