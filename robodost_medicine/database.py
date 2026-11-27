import contextlib
import datetime
import json
import os
import re
import sqlite3
from dataclasses import dataclass
import numpy as np

from .yellow_label import normalize_tr_ascii, build_schedule_from_user_input


@dataclass
class MedicineRecord:
    id: int
    name: str
    norm_name: str
    brand: str
    dosage_mg: str
    ocr_keywords: list[str]
    yellow_label_raw: str
    usage_instruction: str
    meal_rule: str
    interval_hours: int | None
    schedule_times: list[str]      # Sadece kullanıcının belirlediği gerçek alarm saatleri! (Boşsa: ihtiyaç halinde / alarmsız)
    color_hist: np.ndarray | None


class MedVaultDB:
    """
    Görme engelli bireyin kişisel ilaçlarını, sarı eczane etiketi talimatlarını ve
    KULLANICI TARAFINDAN BELİRLENEN ilaç içme saatlerini tutan yerel SQLite veritabanı.
    """

    # Varsayılan başlangıç kayıtlarında sabit saat dayatılmaz ([] = alarmsız, sadece kamerada tanıma ve talimat okuma);
    # antibiyotik gibi periyodik ilaçlarda interval_hours tutulur ve kullanıcı kendi saatini kolayca ayarlar!
    DEFAULT_SEED_MEDICINES = [
        ("PAROL 500 MG", "Tok karnına (Ağrı kesici / İhtiyaç halinde)", "Tok karnına", None, []),
        ("MAJEZIK 100 MG", "Tok karnına", "Tok karnına", 12, []),
        ("ASPIRIN 100 MG", "Günde 1 kez — tok karnına", "Tok karnına", 24, []),
        ("NEUROBLISS 500 MG", "Günde 1 kez — tok karnına", "Tok karnına", 24, []),
        ("AUGMENTIN 1000 MG", "12 saat arayla (günde 2 kez) — tok karnına (Antibiyotik)", "Tok karnına", 12, []),
    ]

    def __init__(self, db_path: str = "medvault.db", seed_defaults: bool = True):
        self.db_path = os.path.abspath(db_path)
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_schema()
        if seed_defaults and self.count_medicines() == 0:
            for name, instr, meal, iv_hr, times in self.DEFAULT_SEED_MEDICINES:
                self.enroll_or_update_medicine(
                    name=name,
                    usage_instruction=instr,
                    meal_rule=meal,
                    interval_hours=iv_hr,
                    schedule_times=times,
                )

    def _connect(self):
        return contextlib.closing(sqlite3.connect(self.db_path))

    def _init_schema(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS medicines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    norm_name TEXT NOT NULL UNIQUE,
                    brand TEXT NOT NULL,
                    dosage_mg TEXT DEFAULT '',
                    ocr_keywords_json TEXT DEFAULT '[]',
                    yellow_label_raw TEXT DEFAULT '',
                    usage_instruction TEXT DEFAULT '',
                    meal_rule TEXT DEFAULT 'Belirtilmedi',
                    interval_hours INTEGER DEFAULT NULL,
                    schedule_times_json TEXT DEFAULT '[]',
                    color_hist_json TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                )
            """)
            # Eski tabloda interval_hours yoksa sessizce ekle
            cols = [r[1] for r in conn.execute("PRAGMA table_info(medicines)").fetchall()]
            if "interval_hours" not in cols:
                conn.execute("ALTER TABLE medicines ADD COLUMN interval_hours INTEGER DEFAULT NULL")

            conn.execute("""
                CREATE TABLE IF NOT EXISTS dose_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    medicine_id INTEGER NOT NULL,
                    scheduled_date TEXT NOT NULL,
                    scheduled_time TEXT NOT NULL,
                    notified_at TEXT DEFAULT '',
                    confirmed_taken_at TEXT DEFAULT '',
                    UNIQUE(medicine_id, scheduled_date, scheduled_time),
                    FOREIGN KEY(medicine_id) REFERENCES medicines(id) ON DELETE CASCADE
                )
            """)
            conn.commit()

    def count_medicines(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM medicines").fetchone()
            return int(row[0]) if row else 0

    def enroll_or_update_medicine(
        self,
        name: str,
        ocr_keywords: list[str] | None = None,
        yellow_label_raw: str = "",
        usage_instruction: str = "",
        meal_rule: str = "Belirtilmedi",
        interval_hours: int | None = None,
        schedule_times: list[str] | None = None,
        color_hist: np.ndarray | None = None,
    ) -> int:
        norm_name = normalize_tr_ascii(name)
        tokens = norm_name.split()
        brand = tokens[0] if tokens else norm_name
        nums = re.findall(r"\d+", norm_name)
        dosage_mg = nums[0] if nums else ""

        kw_clean = sorted({normalize_tr_ascii(k) for k in (ocr_keywords or []) if len(k.strip()) >= 3})
        hist_str = json.dumps(color_hist.flatten().round(5).tolist()) if color_hist is not None else ""
        now_iso = datetime.datetime.now().isoformat(timespec="seconds")

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, ocr_keywords_json, yellow_label_raw, usage_instruction, meal_rule, "
                "interval_hours, schedule_times_json, color_hist_json FROM medicines WHERE norm_name = ?",
                (norm_name,),
            ).fetchone()

            if existing:
                med_id, old_kw, old_raw, old_instr, old_meal, old_iv, old_times, old_hist = existing
                merged_kw = sorted(set(json.loads(old_kw or "[]")) | set(kw_clean))
                final_raw = yellow_label_raw or old_raw
                final_instr = usage_instruction or old_instr
                final_meal = meal_rule if meal_rule != "Belirtilmedi" else old_meal
                final_iv = interval_hours if interval_hours is not None else old_iv
                final_times = sorted(set(schedule_times)) if schedule_times is not None else json.loads(old_times or "[]")
                final_hist = hist_str or old_hist

                conn.execute(
                    """
                    UPDATE medicines
                    SET name = ?, ocr_keywords_json = ?, yellow_label_raw = ?, usage_instruction = ?,
                        meal_rule = ?, interval_hours = ?, schedule_times_json = ?, color_hist_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        name.strip(),
                        json.dumps(merged_kw, ensure_ascii=False),
                        final_raw,
                        final_instr,
                        final_meal,
                        final_iv,
                        json.dumps(final_times),
                        final_hist,
                        now_iso,
                        med_id,
                    ),
                )
                conn.commit()
                return int(med_id)

            times_init = sorted(set(schedule_times)) if schedule_times else []
            cur = conn.execute(
                """
                INSERT INTO medicines (
                    name, norm_name, brand, dosage_mg, ocr_keywords_json,
                    yellow_label_raw, usage_instruction, meal_rule, interval_hours,
                    schedule_times_json, color_hist_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name.strip(),
                    norm_name,
                    brand,
                    dosage_mg,
                    json.dumps(kw_clean, ensure_ascii=False),
                    yellow_label_raw,
                    usage_instruction,
                    meal_rule,
                    interval_hours,
                    json.dumps(times_init),
                    hist_str,
                    now_iso,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def set_user_schedule(self, medicine_query: str | int, user_time_input: str) -> tuple[MedicineRecord | None, list[str]]:
        """
        Kullanıcının bir ilaç için kendi içme saatini ayarlamasını veya iptal etmesini sağlar.
        Örn:
          • set_user_schedule("AUGMENTIN", "09:30") -> İlacın interval_hours=12 olduğu için otomatik ['09:30', '21:30'] kaydeder!
          • set_user_schedule("AUGMENTIN", "10:00, 22:00") -> ['10:00', '22:00'] kaydeder!
          • set_user_schedule("PAROL", "iptal") -> [] (saatli alarmı kapatır)
        """
        med = self.find_medicine(medicine_query)
        if med is None:
            return None, []

        new_times = build_schedule_from_user_input(user_time_input, interval_hours=med.interval_hours)
        now_iso = datetime.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                "UPDATE medicines SET schedule_times_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(new_times), now_iso, med.id),
            )
            conn.commit()

        updated = self.find_medicine(med.id)
        return updated, new_times

    def find_medicine(self, query: str | int) -> MedicineRecord | None:
        meds = self.list_medicines()
        if isinstance(query, int) or (isinstance(query, str) and query.strip().isdigit()):
            target_id = int(query)
            return next((m for m in meds if m.id == target_id), None)

        q_norm = normalize_tr_ascii(str(query))
        for m in meds:
            if m.norm_name == q_norm or m.brand == q_norm or q_norm in m.norm_name or m.brand in q_norm:
                return m
        return None

    def list_medicines(self) -> list[MedicineRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, norm_name, brand, dosage_mg, ocr_keywords_json, yellow_label_raw, "
                "usage_instruction, meal_rule, interval_hours, schedule_times_json, color_hist_json "
                "FROM medicines ORDER BY id ASC"
            ).fetchall()

        records: list[MedicineRecord] = []
        for r in rows:
            hist_arr = np.array(json.loads(r[11]), dtype=np.float32) if r[11] else None
            records.append(
                MedicineRecord(
                    id=int(r[0]),
                    name=r[1],
                    norm_name=r[2],
                    brand=r[3],
                    dosage_mg=r[4],
                    ocr_keywords=json.loads(r[5] or "[]"),
                    yellow_label_raw=r[6] or "",
                    usage_instruction=r[7] or "",
                    meal_rule=r[8] or "Belirtilmedi",
                    interval_hours=int(r[9]) if r[9] is not None else None,
                    schedule_times=json.loads(r[10] or "[]"),
                    color_hist=hist_arr,
                )
            )
        return records

    def get_due_reminders(
        self,
        now_dt: datetime.datetime | None = None,
        window_minutes: int = 15,
    ) -> list[tuple[MedicineRecord, str]]:
        """Yalnızca kullanıcının saat tanımladığı (schedule_times dolu olan) ilaçlar için vakti geldiğinde uyarı üretir."""
        now = now_dt or datetime.datetime.now()
        today_str = now.strftime("%Y-%m-%d")
        now_mins = now.hour * 60 + now.minute
        due_list: list[tuple[MedicineRecord, str]] = []

        with self._connect() as conn:
            for med in self.list_medicines():
                if not med.schedule_times:
                    continue
                for hhmm in med.schedule_times:
                    try:
                        hh, mm = map(int, hhmm.split(":"))
                    except ValueError:
                        continue
                    sched_mins = hh * 60 + mm
                    diff = now_mins - sched_mins
                    if 0 <= diff <= window_minutes:
                        row = conn.execute(
                            "SELECT notified_at FROM dose_logs "
                            "WHERE medicine_id = ? AND scheduled_date = ? AND scheduled_time = ?",
                            (med.id, today_str, hhmm),
                        ).fetchone()
                        if row is None:
                            conn.execute(
                                "INSERT INTO dose_logs (medicine_id, scheduled_date, scheduled_time, notified_at) VALUES (?, ?, ?, ?)",
                                (med.id, today_str, hhmm, now.isoformat(timespec="seconds")),
                            )
                            conn.commit()
                            due_list.append((med, hhmm))
        return due_list

    def get_pending_unconfirmed_doses(self, today_str: str | None = None) -> list[tuple[MedicineRecord, str]]:
        date_s = today_str or datetime.datetime.now().strftime("%Y-%m-%d")
        med_by_id = {m.id: m for m in self.list_medicines()}
        pending: list[tuple[MedicineRecord, str]] = []

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT medicine_id, scheduled_time FROM dose_logs "
                "WHERE scheduled_date = ? AND notified_at != '' AND confirmed_taken_at = ''",
                (date_s,),
            ).fetchall()
            for m_id, s_time in rows:
                if int(m_id) in med_by_id:
                    pending.append((med_by_id[int(m_id)], s_time))
        return pending

    def confirm_dose_taken(self, medicine_id: int, scheduled_time: str, today_str: str | None = None) -> bool:
        date_s = today_str or datetime.datetime.now().strftime("%Y-%m-%d")
        now_iso = datetime.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT confirmed_taken_at FROM dose_logs WHERE medicine_id = ? AND scheduled_date = ? AND scheduled_time = ?",
                (medicine_id, date_s, scheduled_time),
            ).fetchone()
            if row and row[0]:
                return False
            if row is None:
                conn.execute(
                    "INSERT INTO dose_logs (medicine_id, scheduled_date, scheduled_time, notified_at, confirmed_taken_at) VALUES (?, ?, ?, ?, ?)",
                    (medicine_id, date_s, scheduled_time, now_iso, now_iso),
                )
            else:
                conn.execute(
                    "UPDATE dose_logs SET confirmed_taken_at = ? WHERE medicine_id = ? AND scheduled_date = ? AND scheduled_time = ?",
                    (now_iso, medicine_id, date_s, scheduled_time),
                )
            conn.commit()
            return True

    def was_recently_taken_today(self, medicine_id: int, within_minutes: int = 180, now_dt: datetime.datetime | None = None) -> str | None:
        now = now_dt or datetime.datetime.now()
        date_s = now.strftime("%Y-%m-%d")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT confirmed_taken_at FROM dose_logs WHERE medicine_id = ? AND scheduled_date = ? AND confirmed_taken_at != ''",
                (medicine_id, date_s),
            ).fetchall()
        for (ts_str,) in rows:
            try:
                taken_dt = datetime.datetime.fromisoformat(ts_str)
                diff_m = (now - taken_dt).total_seconds() / 60.0
                if 0 <= diff_m <= within_minutes:
                    return taken_dt.strftime("%H:%M")
            except ValueError:
                continue
        return None
