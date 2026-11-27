import os
from ultralytics import YOLO


def export_yolo_tensorrt(pt_path: str = "best.pt"):
    """NVIDIA Jetson Orin Nano üzerinde maksimum FPS için YOLOv11 ağırlıklarını FP16 TensorRT motoruna çevirir."""
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"{pt_path} bulunamadı!")
    model = YOLO(pt_path)
    return model.export(format="engine", imgsz=640, half=True, device=0)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    export_yolo_tensorrt(os.path.join(here, "best.pt"))
