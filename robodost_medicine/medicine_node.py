#!/usr/bin/env python3
import json
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

try:
    from robodost_msgs.msg import VisionUpdate
    _HAS_ROBODOST_MSGS = True
except ImportError:
    _HAS_ROBODOST_MSGS = False

from .pipeline import AccessibleMedicinePipeline


class MedicineNode(Node):
    """
    ROBODOST Akıllı İlaç Kayıt, Sarı Eczane Etiketi Okuma ve Saatli Sesli Uyarı ROS2 Düğümü.

    Harici TTS (Piper), STT (Whisper) ve LLM Modülleri İçin Entegrasyon Kanalları:
      • Yayınlanan '/robodost/tts_speak' (std_msgs/String):
          Doğrudan Piper TTS motoruna verilecek doğal Türkçe sesli uyarı/onay cümlesi!
      • Yayınlanan '/robodost/medication_reminder' (std_msgs/String - JSON):
          Sistem saatine göre vakti gelen ilaçların yapılandırılmış JSON detayı.
      • Dinlenen '/robodost/medicine_command' (std_msgs/String):
          - "ENROLL" veya "ENROLL:AUGMENTIN 1000 MG|09:30" -> Kayıt modunu (opsiyonel kullanıcı saatiyle) başlatır.
          - "SET_TIME:AUGMENTIN|09:30" veya "SET_TIME:AUGMENTIN|10:00,22:00" -> İlacın içme saatini ayarlar (12/8 saat aralığı varsa ilk saatten diğerlerini otomatik türetir!).
          - "SET_TIME:PAROL|iptal" -> İlacın saatli alarmını kapatır.
          - "DEMO_REMINDER" -> Test/demo amacıyla anlık sistem saati hatırlatması tetikler.
    """

    def __init__(self):
        super().__init__("medicine_node")

        self.declare_parameter("model_path", "")
        self.declare_parameter("db_path", "medvault.db")
        self.declare_parameter("camera_topic", "/camera/image_raw")
        self.declare_parameter("tts_topic", "/robodost/tts_speak")
        self.declare_parameter("reminder_topic", "/robodost/medication_reminder")
        self.declare_parameter("command_topic", "/robodost/medicine_command")
        self.declare_parameter("vision_topic", "/robodost/vision_update")
        self.declare_parameter("show_debug_window", False)

        model_path = self.get_parameter("model_path").get_parameter_value().string_value
        db_path = self.get_parameter("db_path").get_parameter_value().string_value
        camera_topic = self.get_parameter("camera_topic").get_parameter_value().string_value
        tts_topic = self.get_parameter("tts_topic").get_parameter_value().string_value
        reminder_topic = self.get_parameter("reminder_topic").get_parameter_value().string_value
        command_topic = self.get_parameter("command_topic").get_parameter_value().string_value
        vision_topic = self.get_parameter("vision_topic").get_parameter_value().string_value
        self.show_debug_window = self.get_parameter("show_debug_window").get_parameter_value().bool_value

        self.tts_pub = self.create_publisher(String, tts_topic, 10)
        self.reminder_pub = self.create_publisher(String, reminder_topic, 10)
        self.debug_img_pub = self.create_publisher(Image, "/robodost/medicine_debug_image", 5)

        if _HAS_ROBODOST_MSGS:
            self.vision_pub = self.create_publisher(VisionUpdate, vision_topic, 10)
        else:
            self.vision_pub = self.create_publisher(String, vision_topic, 10)
            self.get_logger().warn("ℹ️ robodost_msgs bulunamadı; vision_update std_msgs/String JSON olarak yayınlanacak.")

        self.bridge = CvBridge()
        self.pipeline = AccessibleMedicinePipeline(
            model_path=model_path,
            db_path=db_path,
            on_voice_alert=self._on_scheduled_reminder,
        )

        self.create_subscription(Image, camera_topic, self.image_callback, qos_profile_sensor_data)
        self.create_subscription(String, command_topic, self.command_callback, 10)

        # Robot sistem saatini her 5 saniyede bir kontrol eden bağımsız zamanlayıcı (kamera kapalıyken bile çalışır!)
        self.clock_timer = self.create_timer(5.0, self._check_system_clock)
        self.get_logger().info("💊 ROBODOST Akıllı İlaç & Saatli Hatırlatma Düğümü aktif!")

    def _publish_tts(self, text_tr: str):
        msg = String()
        msg.data = text_tr
        self.tts_pub.publish(msg)
        self.get_logger().info(f"🔊 [TTS]: {text_tr}")

    def _on_scheduled_reminder(self, speech_tr: str, payload: dict):
        self._publish_tts(speech_tr)
        rem_msg = String()
        rem_msg.data = json.dumps(payload, ensure_ascii=False)
        self.reminder_pub.publish(rem_msg)

    def _check_system_clock(self):
        self.pipeline.reminder_service.check_clock()

    def command_callback(self, msg: String):
        cmd = msg.data.strip()
        upper_cmd = cmd.upper()

        if upper_cmd.startswith("ENROLL"):
            # Format: "ENROLL", "ENROLL:AUGMENTIN 1000 MG" veya "ENROLL:AUGMENTIN 1000 MG|09:30"
            payload = cmd.split(":", 1)[1].strip() if ":" in cmd else ""
            if "|" in payload:
                target_name, time_str = [p.strip() for p in payload.split("|", 1)]
            else:
                target_name, time_str = payload, ""
            self.pipeline.start_enrollment(medicine_name=target_name, user_schedule_input=time_str)
            self._publish_tts("İlaç kayıt modu başlatıldı. Lütfen ilaç kutusunu ve sarı eczane etiketini kameraya gösterin.")

        elif upper_cmd.startswith("SET_TIME:"):
            # Format: "SET_TIME:AUGMENTIN|09:30" veya "SET_TIME:AUGMENTIN|sabah 10 buçuk" veya "SET_TIME:PAROL|iptal"
            body = cmd.split(":", 1)[1].strip()
            if "|" not in body:
                self._publish_tts("Saat ayarlamak için ilaç adı ve saat bilgisini birlikte belirtin.")
                return
            med_query, user_time = [p.strip() for p in body.split("|", 1)]
            updated_med, new_times = self.pipeline.db.set_user_schedule(med_query, user_time)
            if updated_med is None:
                self._publish_tts(f"{med_query} isimli ilaç veritabanında bulunamadı.")
            elif new_times:
                self._publish_tts(f"{updated_med.name} için hatırlatma saatleriniz {', '.join(new_times)} olarak kaydedildi.")
            else:
                self._publish_tts(f"{updated_med.name} için saatli hatırlatma kapatıldı.")

        elif upper_cmd.startswith("DEMO_REMINDER"):
            query = cmd.split(":", 1)[1].strip() if ":" in cmd else ""
            idx = 0
            if query:
                meds = self.pipeline.db.list_medicines()
                found = self.pipeline.db.find_medicine(query)
                if found:
                    idx = next((i for i, m in enumerate(meds) if m.id == found.id), 0)
            self.pipeline.reminder_service.trigger_demo_reminder(idx)

    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().error(f"Görüntü dönüşüm hatası: {e}")
            return

        out = self.pipeline.process_frame(frame)

        if out["tts_message"]:
            self._publish_tts(out["tts_message"])

        if _HAS_ROBODOST_MSGS:
            v_msg = VisionUpdate()
            if out["medicine_name"]:
                v_msg.id_adi = out["medicine_name"]
                v_msg.guven_skoru = int(out["confidence"])
                v_msg.nesne_bulundu = True
            else:
                v_msg.id_adi = "Bilinmiyor"
                v_msg.guven_skoru = 0
                v_msg.nesne_bulundu = False
            self.vision_pub.publish(v_msg)
        elif out["medicine_name"]:
            s_msg = String()
            s_msg.data = json.dumps({"id_adi": out["medicine_name"], "guven_skoru": out["confidence"], "nesne_bulundu": True}, ensure_ascii=False)
            self.vision_pub.publish(s_msg)

        if self.debug_img_pub.get_subscription_count() > 0:
            self.debug_img_pub.publish(self.bridge.cv2_to_imgmsg(out["frame"], encoding="bgr8"))

        if self.show_debug_window:
            cv2.imshow("ROBODOST - Smart Medicine & Yellow Label", out["frame"])
            cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = MedicineNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("🛑 İlaç düğümü kapatıldı.")
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
