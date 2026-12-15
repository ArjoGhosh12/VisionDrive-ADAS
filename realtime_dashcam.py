
import cv2
import time
from pathlib import Path
from ultralytics import YOLO


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "experiments"
    / "kitti_yolo11n"
    / "weights"
    / "best.pt"
)

# Live camera:
# VIDEO_SOURCE = 0

# For a recorded dashcam video, replace the above with:
VIDEO_SOURCE = str(BASE_DIR / "datasets" / "dashcam_video.mp4")

IMAGE_SIZE = 416
CONFIDENCE = 0.25


# --------------------------------------------------
# 2. LOAD MODEL
# --------------------------------------------------

print("Loading KITTI-trained YOLO model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully!")
print("Recognized classes:", model.names)


# --------------------------------------------------
# 3. OPEN CAMERA / VIDEO
# --------------------------------------------------

cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    raise RuntimeError(
        "Cannot open video source. Check your camera or video path."
    )

# Request a reasonable capture resolution.
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Dashcam feed started.")
print("Press Q to stop.")


# --------------------------------------------------
# 4. REAL-TIME DETECTION + TRACKING
# --------------------------------------------------

previous_time = time.time()
fps_display = 0.0

try:
    while True:

        success, frame = cap.read()

        if not success:
            print("Video ended or camera frame unavailable.")
            break

        # Run YOLO + ByteTrack on the current frame.
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False
        )

        result = results[0]

        # Draw bounding boxes, labels and tracking IDs.
        annotated_frame = result.plot()

        # Calculate FPS.
        current_time = time.time()
        elapsed = current_time - previous_time

        if elapsed > 0:
            current_fps = 1.0 / elapsed
            fps_display = (
                0.9 * fps_display + 0.1 * current_fps
                if fps_display > 0
                else current_fps
            )

        previous_time = current_time

        # Count detected objects.
        object_count = len(result.boxes)

        # Display information.
        cv2.putText(
            annotated_frame,
            f"FPS: {fps_display:.1f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Objects: {object_count}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            "VISIONDRIVE | REAL-TIME DETECTION",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # Display the processed frame.
        cv2.imshow(
            "VisionDrive - Dashcam Detection",
            annotated_frame
        )

        # Press Q to exit.
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("VisionDrive stopped.")
