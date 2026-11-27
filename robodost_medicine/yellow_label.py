import datetime
import re
from dataclasses import dataclass, field
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


_TR_UPPER_MAP = str.maketrans({
    "İ": "I", "ı": "I", "i": "I",
    "Ş": "S", "ş": "S",
    "Ğ": "G", "ğ": "G",
    "Ü": "U", "ü": "U",
    "Ö": "O", "ö": "O",
    "Ç": "C", "ç": "C",
})


def normalize_tr_ascii(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_TR_UPPER_MAP).upper()).strip()


@dataclass
class ParsedPrescription:
    raw_text: str
    interval_hours: int | None = None        # Örn: Antibiyotik '12 saat arayla' / '2x1' -> 12, '3x1' -> 8
    doses_per_day: int = 0                   # Günde kaç kez (1, 2, 3, 4)
    meal_rule: str = "Belirtilmedi"          # "Tok karnına" / "Aç karnına" / "Belirtilmedi"
    dose_amount: str = "1 tablet"            # Örn: "1 tablet", "1 kapsül"
    human_summary_tr: str = ""               # TTS'in okuyacağı doğal Türkçe kullanım talimatı


class TurkishPrescriptionParser:
    """
    Türkiye'deki sarı eczane etiketlerindeki kullanım talimatlarını ('TOK KARNINA', 'SABAH 1 AKSAM 1',
    '12 SAAT ARAYLA', '2X1') çözümler.
    ÖNEMLİ TIBBİ PRENSİP:
      'Tok karnına' gibi ifadeler tek başına sabit alarm saati dayatmaz!
      Bunun yerine periyot bilgisini (örn. 12 saat / 8 saat arayla) çıkarır; gerçek alarm saatini
      kullanıcı kendi yaşam düzenine göre belirler (veya ilk doz saatini verince sistem aralığı otomatik hesaplar).
    """

    @classmethod
    def parse(cls, ocr_lines: list[str] | str) -> ParsedPrescription:
        raw = " ".join(ocr_lines) if isinstance(ocr_lines, list) else str(ocr_lines)
        norm = normalize_tr_ascii(raw)
        if not norm:
            return ParsedPrescription(raw_text="")

        time_labels_tr: list[str] = []
        doses_per_day = 0
        interval_hours: int | None = None

        # 1) Açık vakit kelimeleri (SABAH / ÖĞLE / AKŞAM / GECE)
        slot_patterns = [
            (r"\bSABAH\b(?:\s*(\d+))?", "Sabah"),
            (r"\bOGLEN?\b(?:\s*(\d+))?", "Öğle"),
            (r"\bAKSAM\b(?:\s*(\d+))?", "Akşam"),
            (r"\b(?:GECE|YATARKEN)\b(?:\s*(\d+))?", "Gece yatarken"),
        ]
        for pat, tr_name in slot_patterns:
            m = re.search(pat, norm)
            if m:
                qty = m.group(1) or "1"
                doses_per_day += 1
                time_labels_tr.append(f"{tr_name} {qty} adet")

        # 2) Açık saat aralığı ifadeleri (örn. "12 SAAT ARAYLA", "8 SAATTE BIR")
        hr_match = re.search(r"\b(6|8|12|24)\s*SAAT", norm)
        if hr_match:
            interval_hours = int(hr_match.group(1))
            doses_per_day = max(doses_per_day, 24 // interval_hours)

        # 3) NxM kalıpları (örn. 2X1, 3 X 1, GÜNDE 2 DEFA)
        nxm = re.search(r"\b([1-4])\s*[X\*]\s*([1-3])\b", norm)
        per_dose_qty = "1"
        if nxm:
            freq = int(nxm.group(1))
            per_dose_qty = nxm.group(2)
            doses_per_day = max(doses_per_day, freq)
            if interval_hours is None and freq in (1, 2, 3, 4):
                interval_hours = 24 // freq
            if not time_labels_tr:
                if freq == 1:
                    time_labels_tr = [f"Günde 1 kez ({per_dose_qty} adet)"]
                else:
                    time_labels_tr = [f"Günde {freq} kez ({interval_hours} saat arayla {per_dose_qty} adet)"]
        elif not time_labels_tr and interval_hours:
            time_labels_tr = [f"{interval_hours} saat arayla (günde {24 // interval_hours} kez)"]

        if doses_per_day == 2 and interval_hours is None:
            interval_hours = 12
        elif doses_per_day == 3 and interval_hours is None:
            interval_hours = 8

        # 4) Aç / Tok / Kahvaltı & Yemek öncesi-sonrası detaylı zamanlama
        if re.search(r"KAHVALTIDAN\s*(?:YARIM\s*SAAT|30\s*DK|1\s*SAAT)?\s*ONCE", norm):
            meal_rule = "Kahvaltıdan yarım saat önce (Aç karnına)"
        elif re.search(r"YEMEKTEN\s*1\s*SAAT\s*ONCE", norm):
            meal_rule = "Yemekten 1 saat önce (Aç karnına)"
        elif re.search(r"YEMEKTEN\s*(?:YARIM\s*SAAT|30\s*DK)\s*ONCE", norm):
            meal_rule = "Yemekten yarım saat önce (Aç karnına)"
        elif re.search(r"\bTOK\b|YEMEKTEN\s*SONRA", norm):
            meal_rule = "Tok karnına"
        elif re.search(r"\bAC\b|YEMEKTEN\s*ONCE", norm):
            meal_rule = "Aç karnına"
        else:
            meal_rule = "Belirtilmedi"

        # 4b) Günde 1 defa kalıbı (1X1 yazmadan 'GÜNDE 1 DEFA / 1 KEZ' yazan etiketler için)
        if not time_labels_tr and re.search(r"GUNDE\s*1\s*(?:DEFA|KEZ|TANE)|1\s*KEZ\s*KULLAN", norm):
            doses_per_day = max(doses_per_day, 1)
            interval_hours = interval_hours or 24
            time_labels_tr = ["Günde 1 kez (1 adet)"]
        elif not time_labels_tr and re.search(r"GUNDE\s*2\s*(?:DEFA|KEZ)", norm):
            doses_per_day = max(doses_per_day, 2)
            interval_hours = interval_hours or 12
            time_labels_tr = ["Günde 2 kez (12 saat arayla)"]
        elif not time_labels_tr and re.search(r"GUNDE\s*3\s*(?:DEFA|KEZ)", norm):
            doses_per_day = max(doses_per_day, 3)
            interval_hours = interval_hours or 8
            time_labels_tr = ["Günde 3 kez (8 saat arayla)"]

        # 4c) Etiket üzerindeki ilaç amacı ve özel uyarılar (Mide koruyucu, kas gevşetici, iğne/kas içi vb.)
        extra_notes: list[str] = []
        if "MIDE KORUYUCU" in norm:
            extra_notes.append("mide koruyucu")
        elif "KAS GEVSETICI" in norm or "GEVSETICI" in norm:
            extra_notes.append("kas gevşetici")
        elif "AGRI KESICI" in norm:
            extra_notes.append("ağrı kesici")
        elif "ANTIBIYOTIK" in norm:
            extra_notes.append("antibiyotik")
        if "KAS ICINE" in norm or "KABADAN" in norm or "ENJEKSIYON" in norm:
            extra_notes.append("kas içine uygulanır")
        if "CIGNEME" in norm:
            extra_notes.append("çiğnemeden suyla yutunuz")

        # 5) İlaç formu
        form_word = "tablet"
        for cand, tr_f in (
            ("IGNE", "iğne/flakon"), ("FLAKON", "flakon"), ("AMPUL", "ampul"),
            ("KAPSUL", "kapsül"), ("OLCEK", "ölçek"), ("KASIK", "ölçek"),
            ("DAMLA", "damla"), ("SASE", "saşe"),
        ):
            if cand in norm:
                form_word = tr_f
                break
        dose_amount = f"{per_dose_qty} {form_word}"

        parts = []
        if time_labels_tr:
            parts.append(", ".join(time_labels_tr))
        if meal_rule != "Belirtilmedi":
            parts.append(meal_rule.lower())
        if extra_notes:
            parts.append(", ".join(extra_notes))

        # Yalnızca gerçek reçete/dozaj anahtar kelimeleri yakalandıysa talimat üret;
        # aksi halde kutu üzerindeki rastgele kelimelerin ('nluk Çözelti' vb.) talimat sanılmasını önle!
        summary = " — ".join(parts) if parts else ""
        return ParsedPrescription(
            raw_text=raw.strip(),
            interval_hours=interval_hours,
            doses_per_day=doses_per_day,
            meal_rule=meal_rule,
            dose_amount=dose_amount,
            human_summary_tr=summary,
        )


def build_schedule_from_user_input(
    user_time_input: str,
    interval_hours: int | None = None,
) -> list[str]:
    """
    Kullanıcının belirttiği saat girdisini (klavyeden veya Whisper STT/LLM üzerinden gelen metni)
    standart ['HH:MM', ...] saat listesine çevirir.

    Desteklenen Örnekler:
      • Çoklu açık saat : "08:30, 20:30" veya "09.00 21.00" -> ['08:30', '20:30']
      • Tek başlangıç saati + aralık (Antibiyotik kolaylığı!):
        Kullanıcı sadece ilk içeceği saati ("10:30") yazar ve ilacın sarı etiketinde
        12 saat arayla (veya komutta "10:30 12 saat arayla") bilgisi varsa -> otomatik ['10:30', '22:30'] üretir!
      • Doğal Türkçe sesli komut: "sabah 9 buçuk akşam 9 buçuk" -> ['09:30', '21:30']
      • İptal / Alarm yok: "", "yok", "iptal", "kapat" -> []
    """
    raw = user_time_input.strip()
    if not raw:
        return []

    norm = normalize_tr_ascii(raw)
    if norm in {"YOK", "IPTAL", "KAPAT", "SIL", "HAYIR", "NONE", "OFF"}:
        return []

    # Komut içinde "12 SAAT ARAYLA" veya "8 SAAT ARAYLA" geçiyorsa aralığı yakala
    explicit_iv = re.search(r"\b(6|8|12)\s*SAAT\s*(?:ARAYLA|ARA|BIR)?", norm)
    if explicit_iv:
        interval_hours = int(explicit_iv.group(1))
        # Saat aramasıyla karışmaması için bu ifadeyi metinden çıkar
        norm_for_times = norm[:explicit_iv.start()] + " " + norm[explicit_iv.end():]
    else:
        norm_for_times = norm

    extracted_minutes: list[int] = []

    # 1) Standart HH:MM veya HH.MM kalıpları (örn. 08:30, 20.30, 9:00)
    for m in re.finditer(r"\b([01]?\d|2[0-3])[:\.]([0-5]\d)\b", norm_for_times):
        hh, mm = int(m.group(1)), int(m.group(2))
        extracted_minutes.append(hh * 60 + mm)

    # 2) Doğal Türkçe sesli saat ifadeleri (örn. "SABAH 9 BUCUK", "AKSAM 10", "GECE 11 BUCUK")
    if not extracted_minutes:
        natural_pat = re.finditer(
            r"(?:(SABAH|OGLE|AKSAM|GECE)\s+)?(\d{1,2})(?:\s*(BUCUK))?(?:\s*DA|\s*DE|\s*TA|\s*TE)?\b",
            norm_for_times,
        )
        for m in natural_pat:
            period, h_str, half = m.group(1), m.group(2), m.group(3)
            hh = int(h_str)
            if hh > 23:
                continue
            if period in ("AKSAM", "GECE") and 1 <= hh <= 11:
                hh += 12
            elif period == "OGLE" and 1 <= hh <= 4:
                hh += 12
            mm = 30 if half else 0
            if period or half or len(norm_for_times.split()) <= 3:
                extracted_minutes.append((hh % 24) * 60 + mm)

    if not extracted_minutes:
        return []

    # Eğer kullanıcı TEK bir başlangıç saati verdiyse ve ilaç periyodikse (örn. 12 veya 8 saat arayla antibiyotik),
    # diğer doz saatlerini 24 saatlik döngüde otomatik hesapla!
    if len(extracted_minutes) == 1 and interval_hours in (6, 8, 12):
        start_m = extracted_minutes[0]
        count = 24 // interval_hours
        extracted_minutes = [(start_m + k * interval_hours * 60) % (24 * 60) for k in range(count)]

    formatted = sorted({f"{(m // 60) % 24:02d}:{m % 60:02d}" for m in extracted_minutes})
    return formatted


class YellowLabelDetector:
    """
    Ters ışık / gölge altında bile (V=32..70) sarı eczane etiketini kaçırmamak için
    HSV + CIELAB (b-kanalı sarılık farkı) birleşik bölütlemesi uygular.
    """

    def __init__(
        self,
        hsv_lower: tuple[int, int, int] = (19, 38, 45),
        hsv_upper: tuple[int, int, int] = (44, 255, 255),
        min_area_ratio: float = 0.04,
    ):
        self.hsv_lower = np.array(hsv_lower, dtype=np.uint8)
        self.hsv_upper = np.array(hsv_upper, dtype=np.uint8)
        self.min_area_ratio = float(min_area_ratio)

    def detect_yellow_roi(self, box_bgr: np.ndarray) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
        if cv2 is None or box_bgr is None or box_bgr.size == 0:
            return None, None

        h, w = box_bgr.shape[:2]
        box_area = float(h * w)
        if box_area < 400:
            return None, None

        hsv = cv2.cvtColor(box_bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(box_bgr, cv2.COLOR_BGR2LAB)
        a_channel = lab[:, :, 1]
        b_channel = lab[:, :, 2].astype(np.float32)
        b_median = float(np.median(b_channel))

        mask_hsv = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        # Cilt tonunu (alın/parmak) ve kahverengi/turuncu kutu logolarını (a > 133 = kırmızımsı) kesin olarak dışla!
        mask_lab = ((a_channel <= 133) & (b_channel > max(135.0, b_median + 8.0))).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask_hsv, mask_lab)

        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None

        best_cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(best_cnt)
        # Sarı etiket kutunun tamamından büyük olamaz (%65'ten büyükse geçersiz)
        if area < box_area * self.min_area_ratio or area > box_area * 0.65:
            return None, None

        x, y, cw, ch = cv2.boundingRect(best_cnt)
        aspect = cw / float(max(1, ch))
        if aspect < 0.35 or aspect > 5.5:
            return None, None

        pad_x = max(4, int(0.03 * cw))
        pad_y = max(6, int(0.06 * ch))
        x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
        x2, y2 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)
        return box_bgr[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)
