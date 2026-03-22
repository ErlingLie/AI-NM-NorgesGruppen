from pathlib import Path
from ultralytics import YOLO

best_pt = Path.home() / "project" / "work" / "runs" / "yolov8m_960_competitive" / "weights" / "best.pt"
model = YOLO(str(best_pt))
model.export(format="onnx", imgsz=960, opset=17, dynamic=False)
