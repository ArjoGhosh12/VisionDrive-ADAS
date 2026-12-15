
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_path="models/yolo11n.pt"):

        self.model = YOLO(model_path)

    def detect(self, frame):

        results = self.model.predict(
            source=frame,
            conf=0.35,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        return results[0]


if __name__ == "__main__":

    detector = ObjectDetector()

    print("YOLO model loaded successfully!")
