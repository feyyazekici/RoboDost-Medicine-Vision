import collections
import os
import re
import threading
import cv2
import easyocr
import numpy as np
from ultralytics import YOLO

try:
    from rapidfuzz import fuzz
except ImportError:
    from thefuzz import fuzz

try:
    import torch
    _HAS_CUDA = bool(torch.cuda.is_available())
except ImportError:
    _HAS_CUDA = False

from .database import MedVaultDB, MedicineRecord
from .yellow_label import (
    YellowLabelDetector,
    TurkishPrescriptionParser,
    normalize_tr_ascii,
    build_schedule_from_user_input,
)
from .reminder_service import MedicationReminderService


_PACKAGING_STOPWORDS = {
    "TABLET", "ENTERIK", "KAPLI", "FILM", "KAPSUL", "SR", "FORT", "FORTE",
    "MG", "ML", "GR", "MCG", "ADET", "KUTU", "ORAL", "ICIN", "KULLANIM",
    "ECZANE", "ECZANESI", "UYARI", "GUNDE", "SABAH", "AKSAM", "TOK", "AC",
    "TANE", "DEFA", "SAAT", "ONCE", "SONRA", "SUYLA", "YUTULUR",
    "ENJEKSIYONLUK", "COZELTI", "STERIL", "AMPUL", "FLAKON", "ICINE", "UYGULANIR",
    # Üretici firma adları (ilaç ticari adı yerine seçilmemesi için)
    "SANDOZ", "SANDOI", "SANOFI", "PFIZER", "BAYER", "NOVARTIS", "ROCHE",
    "ABDI", "IBRAHIM", "BILIM", "DEVA", "NOBEL", "ATABAY", "SANTA", "FARMA",
    "ILAC", "SANAYI", "TICARET",
}

_HUD_ASCII_MAP = str.maketrans({
    "İ": "I", "ı": "i", "Ş": "S", "ş": "s", "Ğ": "G", "ğ": "g",
    "Ü": "U", "ü": "u", "Ö": "O", "ö": "o", "Ç": "C", "ç": "c",
    "—": "-", "–": "-",
})


def _hud_ascii(text: str) -> str:
    return text.translate(_HUD_ASCII_MAP)


def _resolve_yolo_model(preferred_path: str = "") -> str:
    candidates = []
    if preferred_path:
        candidates.append(preferred_path)

    pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _HAS_CUDA:
        candidates.extend([
            os.path.join(pkg_root, "models", "best.engine"),
            "models/best.engine",
            "best.engine",
        ])
    candidates.extend([
        os.path.join(pkg_root, "models", "best.pt"),
        "models/best.pt",
        "best.pt",
    ])

    try:
        from ament_index_python.packages import get_package_share_directory
        share_dir = get_package_share_directory("robodost_medicine")
        if _HAS_CUDA:
            candidates.append(os.path.join(share_dir, "models", "best.engine"))
        candidates.append(os.path.join(share_dir, "models", "best.pt"))
    except Exception:
        pass

    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return preferred_path or "models/best.pt"


def _enhance_lightweight(img_bgr: np.ndarray, upscale: float = 1.0) -> np.ndarray:
    """CPU dostu hızlı kontrast iyileştirme (pencereyi asla yavaşlatmaz)."""
    work = img_bgr
    if upscale > 1.05:
        work = cv2.resize(work, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


class AccessibleMedicinePipeline:
    """
    ASENKRON (Arka Plan İş Parçacıklı) Akıllı İlaç ve Sarı Etiket Boru Hattı:
    - Kamera ve YOLO ana thread'de akıcı 25-30 FPS çalışır (Pencere ASLA 'Yanıt Vermiyor' olmaz!).
    - Ağır EasyOCR işlemi arka planda ayrı bir worker thread'de çalışır; sonuç hazır oldukça ekranı günceller.
    """

    def __init__(
        self,
        model_path: str = "",
        db_path: str = "medvault.db",
        use_gpu: bool | None = None,
        ocr_every_n_frames: int = 2,
        blur_threshold: float = 35.0,
        on_voice_alert=None,
    ):
        self.use_gpu = _HAS_CUDA if use_gpu is None else (bool(use_gpu) and _HAS_CUDA)
        self.device = 0 if self.use_gpu else "cpu"
        self.resolved_model_path = _resolve_yolo_model(model_path)

        print(f"💊 [AccessibleMedicinePipeline] YOLO yükleniyor: {self.resolved_model_path} (Cihaz: {self.device})")
        self.model = YOLO(self.resolved_model_path)
        self.reader = easyocr.Reader(["tr", "en"], gpu=self.use_gpu)

        self.db = MedVaultDB(db_path=db_path, seed_defaults=True)
        self.yellow_detector = YellowLabelDetector()
        self.reminder_service = MedicationReminderService(self.db, on_voice_alert=on_voice_alert)

        self.blur_threshold = float(blur_threshold)
        self._frame_idx = 0
        self._empty_streak = 0

        # Arka plan OCR senkronizasyon kilitleri (Ana kamera akışını sıfır bloklama!)
        self._lock = threading.Lock()
        self._ocr_busy = False
        self._pending_tts_queue: collections.deque[tuple[str, str]] = collections.deque(maxlen=4)

        # Arka plan OCR sonuç önbelleği
        self._matched_med: MedicineRecord | None = None
        self._matched_score: int = 0
        self._vote_window: collections.deque[int | None] = collections.deque(maxlen=4)
        self._last_spoken_med_id: int | None = None
        self._last_unmatched_preview: str = ""
        self._last_yellow_summary: str = ""
        self._last_yellow_raw: str = ""
        self._last_status_banner: str = ""
        self._last_box_polys: list[np.ndarray] = []
        self._last_yellow_polys: list[np.ndarray] = []

        # Çok-kareli Kayıt (Enrollment) tamponu
        self.enroll_active: bool = False
        self.enroll_target_name: str = ""
        self.enroll_user_time_str: str = ""
        self.enroll_frames_target: int = 4
        self._enroll_box_texts: list[str] = []
        self._enroll_yellow_texts: list[str] = []
        self._enroll_hists: list[np.ndarray] = []
        self._enroll_collected: int = 0

    @staticmethod
    def compute_hsv_hist(roi_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist.flatten().astype(np.float32)

    @staticmethod
    def compute_sharpness(roi_bgr: np.ndarray) -> float:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def evaluate_framing_guidance(
        box_xyxy: tuple[int, int, int, int],
        frame_shape: tuple[int, int, int],
        sharpness: float,
        blur_thresh: float,
    ) -> str:
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = box_xyxy
        area_ratio = ((x2 - x1) * (y2 - y1)) / float(max(1, h * w))
        margin = 8

        if area_ratio < 0.04:
            return "Kutuyu kameraya biraz yaklastirin"
        if x1 <= margin:
            return "Kutuyu biraz saga kaydirin"
        if x2 >= w - margin:
            return "Kutuyu biraz sola kaydirin"
        if y1 <= margin or y2 >= h - margin:
            return "Kutuyu kadrajin ortasina alin"
        if sharpness < blur_thresh:
            return "Hareket bulanikligi var, sabit tutun"
        return "Kadraj net, arka planda okunuyor"

    def start_enrollment(self, medicine_name: str = "", user_schedule_input: str = "", target_samples: int = 4):
        with self._lock:
            self.enroll_active = True
            self.enroll_target_name = medicine_name.strip()
            self.enroll_user_time_str = user_schedule_input.strip()
            self.enroll_frames_target = max(3, int(target_samples))
            self._enroll_box_texts.clear()
            self._enroll_yellow_texts.clear()
            self._enroll_hists.clear()
            self._enroll_collected = 0
            self._last_status_banner = ""
        print(f"📝 [KAYIT MODU AKTİF] Kutuyu sabit tutun ({self.enroll_frames_target} kare toplanacak)...")

    @staticmethod
    def _infer_drug_name_from_box_tokens(box_texts: list[str]) -> str:
        if not box_texts:
            return "YENI ILAC"
        joined = normalize_tr_ascii(" ".join(box_texts))
        tokens = re.findall(r"[A-Z]{3,}|\d{1,4}", joined)
        brand_candidates = [t for t in tokens if t.isalpha() and len(t) >= 4 and t not in _PACKAGING_STOPWORDS]
        if not brand_candidates:
            return "YENI ILAC"
        best_brand = collections.Counter(brand_candidates).most_common(1)[0][0]
        m_dose = re.search(rf"\b{re.escape(best_brand)}\b[^0-9A-Z]*(\d{{1,4}})\b", joined)
        if m_dose:
            return f"{best_brand} {m_dose.group(1)} MG"
        return best_brand

    def _match_against_vault(self, box_texts: list[str], roi_hist: np.ndarray) -> tuple[MedicineRecord | None, int]:
        if not box_texts:
            return None, 0
        ocr_norm = normalize_tr_ascii(" ".join(box_texts))
        if len(ocr_norm) < 3:
            return None, 0

        vault = self.db.list_medicines()
        best_med: MedicineRecord | None = None
        best_score = 0

        for med in vault:
            brand_sc = float(fuzz.ratio(med.brand, ocr_norm) if len(ocr_norm) < len(med.brand) - 1 else fuzz.partial_ratio(med.brand, ocr_norm))
            kw_bonus = 0.0
            if med.ocr_keywords:
                kw_hits = sum(1 for kw in med.ocr_keywords if len(kw) >= 5 and kw not in _PACKAGING_STOPWORDS and kw in ocr_norm)
                kw_bonus = min(14.0, kw_hits * 5.0)
            if brand_sc < 78.0 and kw_bonus < 10.0:
                continue

            full_sc = float(fuzz.token_set_ratio(med.norm_name, ocr_norm))
            score = (0.65 * brand_sc + 0.35 * max(full_sc, 95.0)) if (med.dosage_mg and med.dosage_mg in ocr_norm) else (0.88 * brand_sc + 0.12 * full_sc)
            score += kw_bonus * 0.35

            if med.color_hist is not None and med.color_hist.shape == roi_hist.shape:
                if float(cv2.compareHist(med.color_hist, roi_hist, cv2.HISTCMP_CORREL)) > 0.65:
                    score += 4.0

            score_int = int(round(min(100.0, score)))
            if score_int > best_score:
                best_score = score_int
                best_med = med

        return best_med, best_score

    def _run_ocr_background_job(
        self,
        roi_copy: np.ndarray,
        yellow_copy: np.ndarray | None,
        y_rect: tuple[int, int, int, int] | None,
    ):
        """Arka plan thread'inde çalışır; ana kamera penceresini ASLA dondurmaz!"""
        try:
            box_clean = roi_copy.copy()
            if y_rect is not None:
                yx1, yy1, yx2, yy2 = y_rect
                cv2.rectangle(box_clean, (yx1, yy1), (yx2, yy2), (245, 245, 245), -1)

            # Aşırı büyütme yapmadan hızlı ve temiz OCR (CPU'da ~0.35 sn, arka planda!)
            box_scale = 1.3 if box_clean.shape[0] < 200 else 1.0
            box_enh = _enhance_lightweight(box_clean, upscale=box_scale)
            raw_box_ocr = self.reader.readtext(box_enh, detail=1)

            box_texts: list[str] = []
            box_polys: list[np.ndarray] = []
            for bbox, txt, sc in raw_box_ocr:
                if sc >= 0.28 and len(txt.strip()) >= 2:
                    pts_b = (np.array(bbox, dtype=np.float32) / box_scale).astype(np.int32)
                    font_h = int(np.max(pts_b[:, 1]) - np.min(pts_b[:, 1]))
                    # Büyük puntolu ana ilaç başlığına (örn. Panto, Muscoril) küçük alt yazılara göre öncelik ağırlığı ver
                    repeat_w = 3 if font_h >= 24 else 1
                    for _ in range(repeat_w):
                        box_texts.append(txt.strip())
                    box_polys.append(pts_b)

            yellow_texts: list[str] = []
            yellow_polys: list[np.ndarray] = []
            if yellow_copy is not None and yellow_copy.size > 0 and y_rect is not None:
                # Sarı etiketi maksimum 420px genişliğe ölçekle (hem hızlı hem net)
                yh, yw = yellow_copy.shape[:2]
                y_scale = min(1.8, max(1.0, 380.0 / float(max(1, yw))))
                y_enh = _enhance_lightweight(yellow_copy, upscale=y_scale)
                raw_y_ocr = self.reader.readtext(y_enh, detail=1)
                yx1, yy1, _, _ = y_rect
                for bbox, txt, sc in raw_y_ocr:
                    if sc >= 0.32 and len(txt.strip()) >= 2:
                        yellow_texts.append(txt.strip())
                        pts = (np.array(bbox, dtype=np.float32) / y_scale).astype(np.int32)
                        pts[:, 0] += yx1
                        pts[:, 1] += yy1
                        yellow_polys.append(pts)

            roi_hist = self.compute_hsv_hist(roi_copy)

            with self._lock:
                self._last_box_polys = box_polys
                self._last_yellow_polys = yellow_polys

                if yellow_texts:
                    parsed_y = TurkishPrescriptionParser.parse(yellow_texts)
                    raw_preview = " ".join(yellow_texts)
                    if raw_preview != self._last_yellow_raw:
                        print(f"🟨 [SARI ETİKET OKUNDU]: Ham='{raw_preview}'  ==>  Çözüm='{parsed_y.human_summary_tr}'")
                    self._last_yellow_summary = parsed_y.human_summary_tr
                    self._last_yellow_raw = raw_preview

                if self.enroll_active:
                    if box_texts or yellow_texts:
                        self._enroll_box_texts.extend(box_texts)
                        self._enroll_yellow_texts.extend(yellow_texts)
                        self._enroll_hists.append(roi_hist)
                        self._enroll_collected += 1

                    if self._enroll_collected >= self.enroll_frames_target:
                        self.enroll_active = False
                        parsed_final = TurkishPrescriptionParser.parse(self._enroll_yellow_texts)
                        inferred_name = self.enroll_target_name or self._infer_drug_name_from_box_tokens(self._enroll_box_texts)
                        mean_hist = np.mean(np.stack(self._enroll_hists, axis=0), axis=0) if self._enroll_hists else None
                        user_times = build_schedule_from_user_input(self.enroll_user_time_str, interval_hours=parsed_final.interval_hours)

                        med_id = self.db.enroll_or_update_medicine(
                            name=inferred_name,
                            ocr_keywords=self._enroll_box_texts,
                            yellow_label_raw=parsed_final.raw_text,
                            usage_instruction=parsed_final.human_summary_tr,
                            meal_rule=parsed_final.meal_rule,
                            interval_hours=parsed_final.interval_hours,
                            schedule_times=user_times if self.enroll_user_time_str else None,
                            color_hist=mean_hist,
                        )
                        instr_info = f" Sarı etiket talimatı: {parsed_final.human_summary_tr}." if parsed_final.human_summary_tr else ""
                        tts_msg = f"Kayıt tamamlandı: {inferred_name} veritabanına eklendi.{instr_info}"
                        self._last_status_banner = f"KAYDEDILDI: {inferred_name} | {parsed_final.human_summary_tr}"
                        self._last_spoken_med_id = med_id
                        self._pending_tts_queue.append(("ENROLLED", tts_msg))
                        print(f"✅ {tts_msg}")
                    return

                # Günlük tanıma eşleştirmesi
                matched_med, matched_score = self._match_against_vault(box_texts, roi_hist)
                self._matched_med = matched_med
                self._matched_score = matched_score

                if matched_med and matched_score >= 85:
                    self._last_unmatched_preview = ""
                    if yellow_texts and not matched_med.usage_instruction:
                        py = TurkishPrescriptionParser.parse(yellow_texts)
                        if py.human_summary_tr:
                            self.db.enroll_or_update_medicine(
                                name=matched_med.name,
                                yellow_label_raw=py.raw_text,
                                usage_instruction=py.human_summary_tr,
                                meal_rule=py.meal_rule,
                                interval_hours=py.interval_hours,
                            )
                    self._vote_window.append(matched_med.id)
                    if self._vote_window.count(matched_med.id) >= 2:
                        self._last_status_banner = f"{matched_med.name} (%{matched_score}) | {matched_med.usage_instruction}"
                        if self._last_spoken_med_id != matched_med.id:
                            self._last_spoken_med_id = matched_med.id
                            ev, tts_m = self.reminder_service.evaluate_recognized_medicine(matched_med)
                            self._pending_tts_queue.append((ev, tts_m))
                else:
                    self._vote_window.append(None)
                    if box_texts:
                        guess = self._infer_drug_name_from_box_tokens(box_texts)
                        if guess != "YENI ILAC":
                            self._last_unmatched_preview = guess
        finally:
            with self._lock:
                self._ocr_busy = False

    @staticmethod
    def _draw_top_bottom_hud(
        vis: np.ndarray,
        top_line1: str,
        top_line2: str = "",
        top_line3: str = "",
        top_color: tuple[int, int, int] = (230, 230, 230),
        bottom_hint: str = "[E]: Kaydet | [S]: Saat Kur | [U]: Talimat Yaz | [T]: Alarm Test | [L]: Liste | [Q]: Cikis",
    ):
        h, w = vis.shape[:2]
        banner_h = 94 if top_line3 else (68 if top_line2 else 40)
        cv2.rectangle(vis, (0, 0), (w, banner_h), (22, 22, 22), -1)
        cv2.putText(vis, _hud_ascii(top_line1)[:95], (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, top_color, 2, cv2.LINE_AA)
        if top_line2:
            cv2.putText(vis, _hud_ascii(top_line2)[:110], (12, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 240, 255), 1, cv2.LINE_AA)
        if top_line3:
            cv2.putText(vis, _hud_ascii(top_line3)[:115], (12, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (160, 255, 160), 1, cv2.LINE_AA)

        cv2.rectangle(vis, (0, h - 30), (w, h), (22, 22, 22), -1)
        cv2.putText(vis, _hud_ascii(bottom_hint), (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)

    def process_frame(self, frame_bgr: np.ndarray) -> dict:
        self._frame_idx += 1
        vis = frame_bgr.copy()

        if self._frame_idx % 20 == 0:
            self.reminder_service.check_clock()

        results = self.model.predict(
            vis,
            conf=0.78,
            iou=0.5,
            imgsz=640,
            device=self.device,
            verbose=False,
            agnostic_nms=True,
        )

        confirmed_event = None
        tts_message = None
        with self._lock:
            if self._pending_tts_queue:
                confirmed_event, tts_message = self._pending_tts_queue.popleft()

        boxes = [b for r in results for b in r.boxes]
        if not boxes:
            self._empty_streak += 1
            if self._empty_streak >= 12:
                with self._lock:
                    self._vote_window.clear()
                    self._matched_med = None
                    self._matched_score = 0
                    self._last_spoken_med_id = None
                    self._last_unmatched_preview = ""
                    self._last_yellow_summary = ""
                    self._last_yellow_raw = ""
                    self._last_box_polys.clear()
                    self._last_yellow_polys.clear()

            guidance = "Kutu gorunmuyor — Ilaci kameraya gosterin"
            with self._lock:
                enr = self.enroll_active
                enr_c, enr_t = self._enroll_collected, self.enroll_frames_target
                banner = self._last_status_banner

            if enr:
                self._draw_top_bottom_hud(vis, f"KAYIT MODU AKTIF ({enr_c}/{enr_t}) — Kutuyu kadraja tutun", banner, top_color=(0, 220, 255))
            else:
                self._draw_top_bottom_hud(vis, guidance, banner)

            return {
                "medicine_name": None,
                "confidence": 0,
                "confirmed_event": confirmed_event,
                "tts_message": tts_message,
                "guidance": guidance,
                "yellow_label_text": "",
                "frame": vis,
            }

        self._empty_streak = 0
        primary_box = max(boxes, key=lambda b: float((b.xyxy[0][2] - b.xyxy[0][0]) * (b.xyxy[0][3] - b.xyxy[0][1])))
        x1, y1, x2, y2 = map(int, primary_box.xyxy[0])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(vis.shape[1], x2), min(vis.shape[0], y2)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)

        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return {
                "medicine_name": None, "confidence": 0, "confirmed_event": confirmed_event,
                "tts_message": tts_message, "guidance": "Kadraj disi", "yellow_label_text": "", "frame": vis,
            }

        sharpness = self.compute_sharpness(roi)
        guidance = self.evaluate_framing_guidance((x1, y1, x2, y2), vis.shape, sharpness, self.blur_threshold)

        yellow_roi, y_rect = self.yellow_detector.detect_yellow_roi(roi)
        if y_rect is not None:
            yx1, yy1, yx2, yy2 = y_rect
            cv2.rectangle(vis, (x1 + yx1, y1 + yy1), (x1 + yx2, y1 + yy2), (0, 230, 255), 2)
            cv2.putText(
                vis, "Sari Eczane Etiketi",
                (x1 + yx1, max(100, y1 + yy1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 255), 2, cv2.LINE_AA,
            )

        # Arka plan OCR worker boşsa ve görüntü netse yeni OCR görevini arka planda başlat (Ana thread HİÇ beklemez!)
        with self._lock:
            can_launch_ocr = (not self._ocr_busy) and (sharpness >= self.blur_threshold)
            if can_launch_ocr:
                self._ocr_busy = True

        if can_launch_ocr:
            threading.Thread(
                target=self._run_ocr_background_job,
                args=(roi.copy(), yellow_roi.copy() if yellow_roi is not None else None, y_rect),
                daemon=True,
            ).start()

        # Mevcut en güncel arka plan OCR sonuçlarını akıcı şekilde ekrana çiz
        with self._lock:
            matched_med = self._matched_med
            matched_score = self._matched_score
            unmatched_prev = self._last_unmatched_preview
            y_sum = self._last_yellow_summary
            y_raw = self._last_yellow_raw
            status_b = self._last_status_banner
            enr = self.enroll_active
            enr_c, enr_t = self._enroll_collected, self.enroll_frames_target
            box_polys = list(self._last_box_polys)
            yellow_polys = list(self._last_yellow_polys)

        for bp in box_polys:
            pts_d = bp.copy()
            pts_d[:, 0] += x1
            pts_d[:, 1] += y1
            cv2.polylines(vis, [pts_d.reshape((-1, 1, 2))], isClosed=True, color=(255, 200, 0), thickness=1)

        for yp in yellow_polys:
            pts_y = yp.copy()
            pts_y[:, 0] += x1
            pts_y[:, 1] += y1
            cv2.polylines(vis, [pts_y.reshape((-1, 1, 2))], isClosed=True, color=(50, 255, 80), thickness=1)

        sticker_w = (y_rect[2] - y_rect[0]) if y_rect is not None else 0
        live_y_line2 = (
            f"Sari Etiket Cozumu: {y_sum}"
            if y_sum
            else (
                f"Sari etiket algilandi ({sticker_w}px) — kucuk yazi icin yaklastirin veya [N] ile kaydedin"
                if y_rect is not None else ""
            )
        )
        live_y_line3 = f"Etiket Ham OCR: {y_raw}" if y_raw else ""

        if enr:
            self._draw_top_bottom_hud(
                vis,
                f"KAYIT MODU ({enr_c}/{enr_t}) — {guidance}",
                live_y_line2 or "Sari etiket okunuyor...",
                live_y_line3,
                top_color=(0, 230, 255),
            )
        elif matched_med and matched_score >= 85:
            cv2.putText(
                vis, _hud_ascii(f"{matched_med.name} (%{matched_score})"),
                (x1, max(105, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 255, 80), 2, cv2.LINE_AA,
            )
            self._draw_top_bottom_hud(
                vis,
                f"KAYITLI ILAC: {matched_med.name} (%{matched_score})",
                f"Kayitli Talimat: {matched_med.usage_instruction or y_sum or 'Belirtilmedi'}",
                live_y_line3,
                top_color=(80, 255, 100),
            )
        elif unmatched_prev:
            self._draw_top_bottom_hud(
                vis,
                f"KAYITSIZ ILAC: '{unmatched_prev}'  -->  Kaydetmek icin [E] tusuna basin!",
                live_y_line2 or "Sari etiket gorunmuyor veya cok kucuk",
                live_y_line3,
                top_color=(0, 200, 255),
            )
        else:
            self._draw_top_bottom_hud(vis, f"Durum: {guidance}", live_y_line2 or status_b, live_y_line3)

        return {
            "medicine_name": matched_med.name if (matched_med and matched_score >= 85) else None,
            "confidence": matched_score,
            "confirmed_event": confirmed_event,
            "tts_message": tts_message,
            "guidance": guidance,
            "yellow_label_text": y_sum,
            "frame": vis,
        }
