
import cv2
import time
from ultralytics import YOLO


class VehicleTracker:

    def __init__(self, model_path="models/yolo11n.pt"):

        self.model = YOLO(model_path)

        self.tracker_config = "bytetrack.yaml"

    def process_frame(self, frame):

        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            conf=0.35,
            iou=0.5,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        return results[0]


if __name__ == "__main__":

    tracker = VehicleTracker()

    print("YOLO + ByteTrack initialized!")
