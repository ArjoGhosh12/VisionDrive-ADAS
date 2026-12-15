
from ultralytics import YOLO

MODEL_PATH = (
    "runs/detect/experiments/"
    "kitti_yolo11n/weights/best.pt"
)

model = YOLO(MODEL_PATH)

metrics = model.val(
    data="kitti.yaml",
    split="val",
    imgsz=640,
    batch=4,
    device="cpu",
    plots=True,
    project="experiments",
    name="kitti_evaluation"
)

print("\n========== KITTI EVALUATION ==========")

print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)

print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)

print("======================================")
