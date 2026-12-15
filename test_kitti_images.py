
from ultralytics import YOLO

MODEL_PATH = (
    "runs/detect/experiments/"
    "kitti_yolo11n/weights/best.pt"
)
IMAGE_PATH = "datasets/kitti/images/val"

model = YOLO(MODEL_PATH)

results = model.predict(
    source=IMAGE_PATH,
    conf=0.35,
    imgsz=640,
    device="cpu",
    save=True,
    project="outputs",
    name="kitti_predictions"
)

print("KITTI image inference completed!")
print("Images processed:", len(results))
print("Check outputs/kitti_predictions/")
