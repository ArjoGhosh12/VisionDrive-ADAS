from ultralytics import YOLO

# This downloads the Ultralytics KITTI dataset
# automatically if it is not already present.

model = YOLO("models/yolo11n.pt")

model.train(
    data="kitti.yaml",
    epochs=1,
    imgsz=640,
    batch=4,
    device="cpu",
    project="experiments",
    name="kitti_download_test",
    exist_ok=True
)
