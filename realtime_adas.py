import cv2
import csv
import time
from pathlib import Path

from ultralytics import YOLO

from src.motion_estimation import ObjectMotionEstimator
from src.depth_estimation import DepthEstimator
from src.collision_warning import CollisionRiskEstimator


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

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

# Use 0 for webcam, or provide a video file path.
# Current configuration uses the recorded dashcam video.
VIDEO_SOURCE = str(BASE_DIR / "datasets" / "dashcam_video.mp4")

IMAGE_SIZE = 416
CONFIDENCE = 0.25

# Run depth estimation every 5 frames to reduce CPU load.
DEPTH_EVERY_N_FRAMES = 5

# Display-only size limit. The saved output keeps the original resolution.
DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 720

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "visiondrive_realtime_adas.mp4"
RISK_LOG = OUTPUT_DIR / "realtime_risk_log.csv"

# Road-user class names for collision-risk analysis.
RISK_CLASSES = {
    "car",
    "van",
    "truck",
    "tram",
    "cyclist",
    "pedestrian",
    "person",
    "person_sitting",
    "motorcycle",
    "bus",
}

RISK_COLORS = {
    "WAITING FOR DEPTH": (255, 255, 255),
    "COLLECTING DATA": (255, 200, 0),
    "OUTSIDE CORRIDOR": (180, 180, 180),
    "SAFE": (0, 255, 0),
    "CAUTION": (0, 165, 255),
    "DANGER": (0, 0, 255),
}


# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================

def draw_text(
    frame,
    text,
    x,
    y,
    color=(255, 255, 255),
    scale=0.6,
    thickness=2,
):
    cv2.putText(
        frame,
        str(text),
        (int(x), int(y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def get_class_name(model, class_id):
    names = model.names

    if isinstance(names, dict):
        name = names.get(int(class_id), str(class_id))
    else:
        name = names[int(class_id)]

    return str(name).strip().lower()


def draw_object_information(
    frame,
    box,
    track_id,
    class_name,
    motion,
    status,
):
    x1, y1, x2, y2 = map(int, box)

    if status is None:
        risk = "WAITING FOR DEPTH"
        distance = None
        ttc = None
    else:
        risk = status.get("risk", "WAITING FOR DEPTH")
        distance = status.get("distance")
        ttc = status.get("ttc")

    color = RISK_COLORS.get(risk, (255, 255, 255))

    # Draw bounding box.
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2,
    )

    # Object class and tracking ID.
    draw_text(
        frame,
        f"{class_name} | ID {track_id}",
        x1,
        max(20, y1 - 55),
        (255, 255, 0),
        0.5,
    )

    # Image-plane motion direction.
    draw_text(
        frame,
        f"Motion: {motion['direction']}",
        x1,
        max(40, y1 - 35),
        (255, 255, 255),
        0.5,
    )

    # Risk, estimated distance, TTC, and data-collection progress.
    if distance is not None:
        risk_text = f"{risk} | {distance:.2f} m"

        if ttc is not None:
            risk_text += f" | TTC: {ttc:.2f}s"

        if risk == "COLLECTING DATA":
            measurements = status.get("measurements", 0)
            required = status.get("required_measurements", 3)
            risk_text += f" | DATA: {measurements}/{required}"
    else:
        risk_text = risk

    draw_text(
        frame,
        risk_text,
        x1,
        max(60, y1 - 15),
        color,
        0.5,
    )


# ==========================================================
# 3. INITIALIZE MODELS
# ==========================================================

print("\nInitializing VisionDrive ADAS...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"YOLO model not found: {MODEL_PATH}"
    )

model = YOLO(str(MODEL_PATH))

print("YOLO model loaded:", MODEL_PATH)
print("Model classes:", model.names)

motion_estimator = ObjectMotionEstimator()
depth_estimator = DepthEstimator()

collision_estimator = CollisionRiskEstimator(
    caution_ttc=4.0,
    danger_ttc=2.0,
    min_closing_speed=0.5,
    history_size=5,
    corridor_half_width=0.18,
)


# ==========================================================
# 4. OPEN CAMERA OR DASHCAM VIDEO
# ==========================================================

cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    raise RuntimeError(
        f"Could not open the camera or video source: {VIDEO_SOURCE}"
    )

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

source_fps = cap.get(cv2.CAP_PROP_FPS)

if source_fps <= 0:
    source_fps = 30.0

writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    cv2.VideoWriter_fourcc(*"mp4v"),
    source_fps,
    (width, height),
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError(
        "Could not initialize output video writer."
    )


# ==========================================================
# 5. INITIALIZE DASHBOARD AND LOGGING
# ==========================================================

log_file = open(
    RISK_LOG,
    "w",
    newline="",
    encoding="utf-8",
)

csv_writer = csv.writer(log_file)

csv_writer.writerow(
    [
        "timestamp",
        "track_id",
        "class_name",
        "risk",
        "distance_m",
        "closing_speed_mps",
        "ttc_seconds",
    ]
)

depth_map = None

frame_count = 0
start_time = time.perf_counter()
previous_frame_time = start_time

fps_display = 0.0

# VIDEO_SOURCE == 0 means webcam/live camera.
is_live_source = VIDEO_SOURCE == 0

# Create a resizable display window.
WINDOW_NAME = "VisionDrive - Real-Time ADAS Dashboard"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

display_scale = min(
    DISPLAY_MAX_WIDTH / width,
    DISPLAY_MAX_HEIGHT / height,
    1.0,
)

display_width = max(1, int(width * display_scale))
display_height = max(1, int(height * display_scale))
cv2.resizeWindow(WINDOW_NAME, display_width, display_height)

frame_interval = 1.0 / source_fps

print("\\nVisionDrive Real-Time ADAS started.")
print("Video source:", VIDEO_SOURCE)
print("Source resolution:", f"{width}x{height}")
print("Source FPS:", round(source_fps, 2))
print("Press Q to quit.")


# ==========================================================
# 6. REAL-TIME PROCESSING LOOP
# ==========================================================

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Camera feed or video ended.")
            break

        frame_count += 1
        current_time = time.perf_counter()

        # Use wall-clock timing for a live camera.
        # Use source-video timing for a prerecorded dashcam video.
        if is_live_source:
            timestamp = current_time - start_time
            dt = max(current_time - previous_frame_time, 0.001)
        else:
            timestamp = (frame_count - 1) / source_fps
            dt = 1.0 / source_fps

        previous_frame_time = current_time

        # --------------------------------------------------
        # A. YOLO DETECTION + BYTETRACK
        # --------------------------------------------------

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False,
        )

        result = results[0]
        annotated = frame.copy()

        # --------------------------------------------------
        # B. MONOCULAR DEPTH ESTIMATION
        # --------------------------------------------------

        new_depth_available = (
            (frame_count - 1) % DEPTH_EVERY_N_FRAMES == 0
        )

        if new_depth_available:
            depth_map = depth_estimator.estimate(frame)


        # --------------------------------------------------
        # C. TRACKING + MOTION + COLLISION-RISK ESTIMATION
        # --------------------------------------------------

        active_ids = []

        danger_count = 0
        caution_count = 0
        safe_count = 0
        collecting_count = 0
        waiting_count = 0
        outside_corridor_count = 0

        if (
            result.boxes is not None
            and result.boxes.id is not None
        ):
            boxes = result.boxes.xyxy.cpu().numpy()

            track_ids = (
                result.boxes.id.cpu().numpy().astype(int)
            )

            class_ids = (
                result.boxes.cls.cpu().numpy().astype(int)
            )

            for box, track_id, class_id in zip(
                boxes,
                track_ids,
                class_ids,
            ):
                x1, y1, x2, y2 = map(float, box)

                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                active_ids.append(track_id)

                class_name = get_class_name(
                    model,
                    class_id,
                )

                # Motion is estimated in image coordinates.
                motion = motion_estimator.update(
                    track_id,
                    (center_x, center_y),
                    dt,
                )

                # Only selected road-user classes are analysed
                # by the collision-risk estimator.
                if class_name not in RISK_CLASSES:
                    continue

                # Update collision risk only when a fresh depth
                # map has been calculated.
                if new_depth_available and depth_map is not None:
                    distance = depth_estimator.get_object_depth(
                        depth_map,
                        box,
                    )

                    if distance is not None:
                        risk_result = collision_estimator.update(
                            track_id=track_id,
                            distance=distance,
                            timestamp=timestamp,
                            center_x=center_x,
                            frame_width=width,
                        )

                        if risk_result is not None:
                            csv_writer.writerow(
                                [
                                    round(timestamp, 3),
                                    track_id,
                                    class_name,
                                    risk_result["risk"],
                                    round(risk_result["distance"], 3),
                                    (
                                        ""
                                        if risk_result["closing_speed"] is None
                                        else round(
                                            risk_result["closing_speed"],
                                            3,
                                        )
                                    ),
                                    (
                                        ""
                                        if risk_result["ttc"] is None
                                        else round(
                                            risk_result["ttc"],
                                            3,
                                        )
                                    ),
                                ]
                            )

                status = collision_estimator.get_status(track_id)

                draw_object_information(
                    annotated,
                    box,
                    track_id,
                    class_name,
                    motion,
                    status,
                )

                if status is None:
                    waiting_count += 1
                else:
                    risk = status.get("risk")

                    if risk == "DANGER":
                        danger_count += 1
                    elif risk == "CAUTION":
                        caution_count += 1
                    elif risk == "SAFE":
                        safe_count += 1
                    elif risk == "COLLECTING DATA":
                        collecting_count += 1
                    elif risk == "OUTSIDE CORRIDOR":
                        outside_corridor_count += 1
                    else:
                        waiting_count += 1

        # --------------------------------------------------
        # D. CLEAN UP LOST TRACKS
        # --------------------------------------------------

        motion_estimator.cleanup(active_ids)
        collision_estimator.cleanup(active_ids)

        # --------------------------------------------------
        # E. ADAS DASHBOARD
        # --------------------------------------------------

        if danger_count > 0:
            overall_status = "FORWARD COLLISION WARNING!"
            overall_color = (0, 0, 255)

        elif caution_count > 0:
            overall_status = "COLLISION RISK - CAUTION"
            overall_color = (0, 165, 255)

        else:
            overall_status = "ROAD STATUS: MONITORING"
            overall_color = (0, 255, 0)

        # Dashboard background.
        cv2.rectangle(
            annotated,
            (10, 10),
            (width - 10, 180),
            (25, 25, 25),
            -1,
        )

        draw_text(
            annotated,
            "VISIONDRIVE | INTELLIGENT ADAS",
            25,
            38,
            (255, 255, 255),
            0.7,
        )

        draw_text(
            annotated,
            overall_status,
            25,
            72,
            overall_color,
            0.75,
        )

        draw_text(
            annotated,
            f"DANGER: {danger_count}",
            25,
            105,
            (0, 0, 255),
            0.55,
        )

        draw_text(
            annotated,
            f"CAUTION: {caution_count}",
            190,
            105,
            (0, 165, 255),
            0.55,
        )

        draw_text(
            annotated,
            f"SAFE: {safe_count}",
            370,
            105,
            (0, 255, 0),
            0.55,
        )

        draw_text(
            annotated,
            f"COLLECTING: {collecting_count}",
            25,
            135,
            (255, 200, 0),
            0.5,
        )

        draw_text(
            annotated,
            f"OUTSIDE CORRIDOR: {outside_corridor_count}",
            230,
            135,
            (180, 180, 180),
            0.5,
        )

        draw_text(
            annotated,
            f"WAITING: {waiting_count}",
            25,
            163,
            (255, 255, 255),
            0.45,
        )

        # Processing FPS (not the source video's playback FPS).
        current_fps = 1.0 / max(
            time.perf_counter() - current_time,
            0.001,
        )

        fps_display = (
            current_fps
            if fps_display == 0
            else 0.9 * fps_display + 0.1 * current_fps
        )

        draw_text(
            annotated,
            f"PROCESSING FPS: {fps_display:.1f}",
            230,
            163,
            (255, 255, 255),
            0.45,
        )

        draw_text(
            annotated,
            f"VIDEO TIME: {timestamp:.1f}s",
            450,
            163,
            (255, 255, 255),
            0.45,
        )

        # --------------------------------------------------
        # F. DISPLAY AND SAVE OUTPUT
        # --------------------------------------------------

        # Save at the original source resolution and source FPS.
        writer.write(annotated)

        # Resize only the on-screen preview; keep the saved video unchanged.
        if display_scale < 1.0:
            display_frame = cv2.resize(
                annotated,
                (display_width, display_height),
                interpolation=cv2.INTER_AREA,
            )
        else:
            display_frame = annotated

        cv2.imshow(WINDOW_NAME, display_frame)

        # Pace prerecorded-video playback toward its original FPS.
        # If inference takes longer than one frame interval, processing
        # speed becomes the limiting factor and playback will be slower.
        if is_live_source:
            wait_ms = 1
        else:
            processing_time = time.perf_counter() - current_time
            remaining_time = max(
                0.0,
                frame_interval - processing_time,
            )
            wait_ms = max(1, int(remaining_time * 1000))

        if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    writer.release()
    log_file.close()

    cv2.destroyAllWindows()

    total_time = time.perf_counter() - start_time

    print("\nVISIONDRIVE ADAS STOPPED")
    print("Total frames:", frame_count)
    print("Processing time:", round(total_time, 2), "seconds")
    print(
        "Average processing FPS:",
        round(frame_count / max(total_time, 0.001), 2),
    )
    print("Output video:", OUTPUT_VIDEO)
    print("Collision log:", RISK_LOG)
