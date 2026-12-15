
from ultralytics import YOLO


model = YOLO("models/yolo11n.pt")

# Train on KITTI
results = model.train(
    data="kitti.yaml",
    epochs=50,              
    imgsz=640,
    batch=4,
    device="cpu",
    workers=2,
    project="experiments",
    name="kitti_yolo11n",
    exist_ok=True,
    plots=True
)
#Ran for 50 epochs in google collab and got mAP50 of 0.85 and mAP50-95 of 0.55
print("\nKITTI training test completed!")
print("Best model: experiments/kitti_yolo11n/weights/best.pt")
