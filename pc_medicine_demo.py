"""
ROBODOST Akıllı İlaç Tanıma, Sarı Eczane Etiketi Kayıt ve Kullanıcı Saatli Sesli Uyarı - PC Demo Uygulaması.
%100 Pencere İçi Canlı Arayüz (Terminal input() bekleyip pencereyi ASLA dondurmaz!).

Klavye Kısayolları (Kamera penceresi açıkken doğrudan basın):
    [E] : Tek Tuşla Otomatik İlaç + Sarı Etiket Kaydet
    [S] : Pencere İçinden Canlı Saat Kur / Değiştir / Kapat (Kamera donmadan doğrudan ekrana yazın!)
    [U] : Pencere İçinden İlaç Kullanım Talimatı Ekle / Güncelle (Örn: 'Gunde 1 kez ac karnina')
    [T] : Sistem Saati İlaç Hatırlatmasını Canlı Simüle Et (Doğru/Yanlış kutu uyarısı testi!)
    [L] : Kayıtlı İlaçları Ekranda Göster / Gizle
    [Q] : Çıkış
"""
import os
import subprocess
import sys
import threading
import time

os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import cv2
import numpy as np
from robodost_medicine.pipeline import AccessibleMedicinePipeline, _hud_ascii


def speak_async_pc(text_tr: str):
    """'/robodost/tts_speak' kanalına gönderilecek Türkçe seslendirme metnini konsola yazdırır."""
    print(f"\n🔊 [TTS ÇIKTISI -> Piper TTS]: {text_tr}\n")


def open_camera_best_quality():
    backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for idx in (0, 1):
        for backend in backends:
            for req_res in ((1280, 720), None):
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                if req_res is not None:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_res[0])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_res[1])
                time.sleep(0.35)
                for _ in range(8):
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        print(f"✅ Kamera #{idx} açıldı ({frame.shape[1]}x{frame.shape[0]}).")
                        return cap, frame.shape[1], frame.shape[0]
                    time.sleep(0.08)
                cap.release()
    return None, 0, 0


def draw_modal_box(frame: np.ndarray, title: str, subtitle: str, typed_text: str, footer: str) -> np.ndarray:
    """Kamera akışı kesilmeden ekranın ortasında şık bir canlı yazı kutusu çizer."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    bx1, by1 = max(20, w // 2 - 420), max(95, h // 2 - 115)
    bx2, by2 = min(w - 20, w // 2 + 420), min(h - 40, h // 2 + 115)

    # Yarı saydam koyu arka plan
    overlay = vis.copy()
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (18, 22, 30), -1)
    vis = cv2.addWeighted(overlay, 0.88, vis, 0.12, 0)
    cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 220, 255), 2)

    cv2.putText(vis, _hud_ascii(title), (bx1 + 20, by1 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 230, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, _hud_ascii(subtitle), (bx1 + 20, by1 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 210, 210), 1, cv2.LINE_AA)

    # Yazı giriş kutusu
    cv2.rectangle(vis, (bx1 + 20, by1 + 95), (bx2 - 20, by1 + 150), (40, 48, 60), -1)
    cv2.rectangle(vis, (bx1 + 20, by1 + 95), (bx2 - 20, by1 + 150), (100, 255, 130), 2)
    cursor = "_" if int(time.time() * 2) % 2 == 0 else " "
    cv2.putText(
        vis,
        _hud_ascii(typed_text) + cursor,
        (bx1 + 32, by1 + 132),
        cv2.FONT_HERSHEY_SIMPLEX, 0.78, (120, 255, 140), 2, cv2.LINE_AA,
    )

    cv2.putText(vis, _hud_ascii(footer), (bx1 + 20, by1 + 190), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 200, 255), 1, cv2.LINE_AA)
    return vis


def draw_vault_list_overlay(frame: np.ndarray, meds) -> np.ndarray:
    """[L] tuşuna basıldığında kayıtlı ilaçları doğrudan kamera ekranında gösterir."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    rows_h = min(h - 140, 65 + 34 * len(meds))
    bx1, by1 = 30, 100
    bx2, by2 = w - 30, 100 + rows_h

    overlay = vis.copy()
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (18, 22, 28), -1)
    vis = cv2.addWeighted(overlay, 0.86, vis, 0.14, 0)
    cv2.rectangle(vis, (bx1, by1), (bx2, by2), (80, 220, 120), 2)

    cv2.putText(
        vis, "MEDVAULT KAYITLI ILACLAR ([L] ile gizle):",
        (bx1 + 16, by1 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 255, 120), 2, cv2.LINE_AA,
    )
    for i, m in enumerate(meds):
        y_pos = by1 + 64 + i * 32
        if y_pos > by2 - 12:
            break
        saat = ", ".join(m.schedule_times) if m.schedule_times else "Alarmsiz"
        line = f"#{m.id} {m.name} | Saat: [{saat}] | Talimat: {m.usage_instruction or '-'}"
        cv2.putText(vis, _hud_ascii(line)[:110], (bx1 + 18, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    return vis


def main():
    print("📷 Kamera en yüksek netlikte hazırlanıyor...")
    cap, cam_w, cam_h = open_camera_best_quality()
    if cap is None:
        print("❌ HATA: USB Kamera açılamadı!")
        return

    pipeline = AccessibleMedicinePipeline(
        model_path="models/best.pt",
        db_path="medvault.db",
        ocr_every_n_frames=2,
        on_voice_alert=lambda speech, _payload: speak_async_pc(speech),
    )

    win_name = "ROBODOST - Akilli Ilac & Sari Etiket Sistemi"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    disp_w = 960 if cam_w <= 640 else cam_w
    disp_h = int(round(disp_w * (cam_h / float(max(1, cam_w)))))
    cv2.resizeWindow(win_name, disp_w, disp_h)

    print("=" * 80)
    print("💊 ROBODOST Kişisel İlaç Dolabı Hazır! (TÜM İŞLEMLER KAMERA PENCERESİNDEN YAPILIR)")
    print("   [E]: Otomatik Kaydet | [S]: Saat Kur/Kapat | [U]: Talimat Yaz | [T]: Alarm Test | [L]: Liste | [Q]: Çıkış")
    print("=" * 80)

    ui_mode = "NORMAL"   # "NORMAL", "SET_TIME", "SET_INSTR"
    show_list = False
    selected_med_idx = 0
    typed_buf = ""
    demo_idx = 0
    missed_frames = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                missed_frames += 1
                if missed_frames > 15:
                    break
                time.sleep(0.02)
                continue
            missed_frames = 0

            # Kamera ve model arka planda kesintisiz çalışmaya devam eder (ASLA donmaz!)
            out = pipeline.process_frame(frame)
            if out["tts_message"]:
                speak_async_pc(out["tts_message"])

            vis = out["frame"]
            meds = pipeline.db.list_medicines()

            if show_list and ui_mode == "NORMAL":
                vis = draw_vault_list_overlay(vis, meds)

            elif ui_mode == "SET_TIME" and meds:
                cur_m = meds[selected_med_idx % len(meds)]
                iv_hint = f" ({cur_m.interval_hours} sa. aralikli -> tek saat yazabilirsiniz)" if cur_m.interval_hours else ""
                vis = draw_modal_box(
                    vis,
                    title=f"SAAT AYARLA -> Secili Ilac: #{cur_m.id} {cur_m.name}",
                    subtitle=f"Ornek: 09:30 veya 08:00,20:00 yazin (Alarm kapatmak icin bos birakip Enter){iv_hint}",
                    typed_text=typed_buf,
                    footer="[TAB]: Baska Ilac Sec  |  [ENTER]: Kaydet  |  [ESC]: Iptal",
                )

            elif ui_mode == "SET_INSTR" and meds:
                cur_m = meds[selected_med_idx % len(meds)]
                vis = draw_modal_box(
                    vis,
                    title=f"KULLANIM TALIMATI YAZ -> #{cur_m.id} {cur_m.name}",
                    subtitle="Ornek: Gunde 1 kez kahvaltidan yarim saat once ac karnina",
                    typed_text=typed_buf,
                    footer="[TAB]: Baska Ilac Sec  |  [ENTER]: Kaydet  |  [ESC]: Iptal",
                )

            cv2.imshow(win_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue

            # --- PENCERE İÇİ YAZI MODU (SET_TIME / SET_INSTR) ---
            if ui_mode in ("SET_TIME", "SET_INSTR"):
                if key == 27:  # ESC -> İptal
                    ui_mode = "NORMAL"
                    typed_buf = ""
                elif key == 9:  # TAB -> Sonraki ilacı seç
                    selected_med_idx = (selected_med_idx + 1) % max(1, len(meds))
                elif key in (8, 127):  # Backspace
                    typed_buf = typed_buf[:-1]
                elif key in (13, 10):  # ENTER -> Kaydet!
                    if meds:
                        cur_m = meds[selected_med_idx % len(meds)]
                        if ui_mode == "SET_TIME":
                            val_in = typed_buf.strip() or "iptal"
                            updated, times = pipeline.db.set_user_schedule(cur_m.id, val_in)
                            if updated and times:
                                speak_async_pc(f"{updated.name} için hatırlatma saatleriniz {', '.join(times)} olarak kaydedildi.")
                            elif updated:
                                speak_async_pc(f"{updated.name} için saatli hatırlatma kapatıldı.")
                        elif ui_mode == "SET_INSTR":
                            if typed_buf.strip():
                                pipeline.db.enroll_or_update_medicine(name=cur_m.name, usage_instruction=typed_buf.strip())
                                speak_async_pc(f"{cur_m.name} kullanım talimatı güncellendi: {typed_buf.strip()}")
                    ui_mode = "NORMAL"
                    typed_buf = ""
                elif 32 <= key <= 126:
                    # Noktalı saat yazımı kolaylığı: '.' veya ';' basılırsa ':' olarak da kabul edilir
                    ch = chr(key)
                    if ui_mode == "SET_TIME" and ch == ".":
                        ch = ":"
                    typed_buf += ch
                continue

            # --- NORMAL MOD KISAYOLLARI ---
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("e"), ord("E")):
                pipeline.start_enrollment(target_samples=4)
                speak_async_pc("Kayıt modu başladı. Kutuyu sabit tutun.")
            elif key in (ord("s"), ord("S")):
                if meds:
                    # Varsayılan olarak en son eklenen ilacı (listenin sonuncusunu!) otomatik seç!
                    selected_med_idx = len(meds) - 1
                    typed_buf = ""
                    ui_mode = "SET_TIME"
            elif key in (ord("u"), ord("U")):
                if meds:
                    selected_med_idx = len(meds) - 1
                    typed_buf = ""
                    ui_mode = "SET_INSTR"
            elif key in (ord("t"), ord("T")):
                if meds:
                    scheduled_indices = [i for i, m in enumerate(meds) if m.schedule_times]
                    chosen = scheduled_indices[demo_idx % len(scheduled_indices)] if scheduled_indices else (len(meds) - 1)
                    pipeline.reminder_service.trigger_demo_reminder(chosen)
                    demo_idx += 1
            elif key in (ord("l"), ord("L")):
                show_list = not show_list
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
