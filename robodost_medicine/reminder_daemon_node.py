#!/usr/bin/env python3
"""
ROBODOST Idle (Boşta Bekleme) Modu Saatli İlaç Hatırlatma ROS2 Servisi.
- Kamera, OpenCV, YOLO veya PyTorch YÜKLEMEZ (~0% CPU, ~15 MB RAM).
- Robot idle (bekleme) durumundayken 7/24 arka planda çalışır; ilaç saati geldiğinde:
  1) '/robodost/tts_speak' (std_msgs/String) üzerinden TTS düğümüne (örn. Piper) sesli uyarı metnini gönderir,
  2) '/robodost/medication_reminder' (std_msgs/String JSON) üzerinden 'wake_camera: true' sinyali yayınlar
     (böylece ana kontrolcü yalnızca doğrulama gerektiğinde kamerayı uyandırabilir!),
  3) '/robodost/medicine_command' üzerinden 'SET_TIME:ILAC|SAAT' ve 'DEMO_REMINDER' komutlarını kamera kapalıyken de işler!
"""
import json
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from .database import MedVaultDB
from .reminder_service import MedicationReminderService


class IdleReminderDaemonNode(Node):
    def __init__(self):
        super().__init__("reminder_daemon")

        self.declare_parameter("db_path", "medvault.db")
        self.declare_parameter("check_interval_sec", 5.0)
        self.declare_parameter("tts_topic", "/robodost/tts_speak")
        self.declare_parameter("reminder_topic", "/robodost/medication_reminder")
        self.declare_parameter("command_topic", "/robodost/medicine_command")

        db_path = self.get_parameter("db_path").get_parameter_value().string_value
        interval = self.get_parameter("check_interval_sec").get_parameter_value().double_value
        tts_topic = self.get_parameter("tts_topic").get_parameter_value().string_value
        rem_topic = self.get_parameter("reminder_topic").get_parameter_value().string_value
        cmd_topic = self.get_parameter("command_topic").get_parameter_value().string_value

        self.tts_pub = self.create_publisher(String, tts_topic, 10)
        self.rem_pub = self.create_publisher(String, rem_topic, 10)

        self.db = MedVaultDB(db_path=db_path, seed_defaults=True)
        self.service = MedicationReminderService(self.db, on_voice_alert=self._on_alarm)

        self.create_subscription(String, cmd_topic, self._on_command, 10)
        self.timer = self.create_timer(max(1.0, interval), self._tick)

        self.get_logger().info(
            f"⏰ ROBODOST Idle İlaç Alarm Servisi aktif (Kamera/GPU kapalı, DB: {self.db.db_path})"
        )

    def _publish_tts(self, text_tr: str):
        m = String()
        m.data = text_tr
        self.tts_pub.publish(m)
        self.get_logger().info(f"🔔 [TTS ÇIKTISI]: {text_tr}")

    def _on_alarm(self, speech_tr: str, payload: dict):
        payload_out = dict(payload)
        payload_out["wake_camera_for_verification"] = True
        self._publish_tts(speech_tr)

        rm = String()
        rm.data = json.dumps(payload_out, ensure_ascii=False)
        self.rem_pub.publish(rm)

    def _tick(self):
        self.service.check_clock()

    def _on_command(self, msg: String):
        cmd = msg.data.strip()
        up = cmd.upper()
        if up.startswith("SET_TIME:"):
            body = cmd.split(":", 1)[1].strip()
            if "|" in body:
                med_q, t_str = [p.strip() for p in body.split("|", 1)]
                updated, times = self.db.set_user_schedule(med_q, t_str)
                if updated is None:
                    self._publish_tts(f"{med_q} isimli ilaç veritabanında bulunamadı.")
                elif times:
                    self._publish_tts(f"{updated.name} için hatırlatma saatleriniz {', '.join(times)} olarak kaydedildi.")
                else:
                    self._publish_tts(f"{updated.name} için saatli hatırlatma kapatıldı.")
        elif up.startswith("DEMO_REMINDER"):
            q = cmd.split(":", 1)[1].strip() if ":" in cmd else ""
            idx = 0
            if q:
                meds = self.db.list_medicines()
                found = self.db.find_medicine(q)
                if found:
                    idx = next((i for i, m in enumerate(meds) if m.id == found.id), 0)
            self.service.trigger_demo_reminder(idx)


def main(args=None):
    rclpy.init(args=args)
    node = IdleReminderDaemonNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("🛑 Idle ilaç alarm servisi kapatıldı.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
