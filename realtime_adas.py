
import cv2
import csv
import time
from pathlib import Path

from ultralytics import YOLO

from src.motion_estimation import ObjectMotionEstimator
from src.depth_estimation import DepthEstimator
from src.collision_warning import CollisionRiskEstimator
from src.lane_detection import LaneDetector
from src.lane_departure import LaneDepartureWarning


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "runs" / "detect" / "experiments"
    / "kitti_yolo11n" / "weights" / "best.pt"
)

# Use integer 0 for webcam, or a video file path.
VIDEO_SOURCE = str(BASE_DIR / "datasets" / "dashcam_video.mp4")

IMAGE_SIZE = 416
CONFIDENCE = 0.25
DEPTH_EVERY_N_FRAMES = 5

# Maximum preview dimensions. The actual video aspect ratio
# will determine the final display dimensions.
DISPLAY_MAX_WIDTH = 1100
DISPLAY_MAX_HEIGHT = 650

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "visiondrive_realtime_adas.mp4"
RISK_LOG = OUTPUT_DIR / "realtime_risk_log.csv"

RISK_CLASSES = {
    "car", "van", "truck", "tram", "cyclist",
    "pedestrian", "person", "person_sitting",
    "motorcycle", "bus",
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
    frame, text, x, y,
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
    frame, box, track_id, class_name, motion, status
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

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    draw_text(
        frame, f"{class_name} | ID {track_id}",
        x1, max(20, y1 - 55), (255, 255, 0), 0.5
    )

    draw_text(
        frame, f"Motion: {motion['direction']}",
        x1, max(40, y1 - 35), (255, 255, 255), 0.5
    )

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
        frame, risk_text,
        x1, max(60, y1 - 15), color, 0.5
    )


def get_lane_warning_color(status):
    if "DEPARTURE" in status:
        return (0, 0, 255)

    if status.startswith("DRIFTING") or status.startswith("NEAR"):
        return (0, 165, 255)

    if status == "CENTRED":
        return (0, 255, 0)

    return (255, 255, 255)


def resize_for_display(frame, max_width, max_height):
    """
    Fit the complete frame inside the display area.
    Never crop or stretch the original frame.
    """

    height, width = frame.shape[:2]

    scale = min(
        max_width / width,
        max_height / height,
        1.0,
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    if new_width == width and new_height == height:
        return frame

    return cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


# ==========================================================
# 3. INITIALIZE MODELS
# ==========================================================

print("\nInitializing VisionDrive ADAS...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")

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

lane_detector = LaneDetector()
lane_warning = LaneDepartureWarning()


# ==========================================================
# 4. OPEN VIDEO SOURCE
# ==========================================================

cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

source_fps = cap.get(cv2.CAP_PROP_FPS)

if source_fps <= 0:
    source_fps = 30.0

if width <= 0 or height <= 0:
    cap.release()
    raise RuntimeError("Invalid video dimensions.")

writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    cv2.VideoWriter_fourcc(*"mp4v"),
    source_fps,
    (width, height),
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not initialize output video writer.")


# ==========================================================
# 5. INITIALIZE LOGGING AND DISPLAY
# ==========================================================

log_file = open(RISK_LOG, "w", newline="", encoding="utf-8")
csv_writer = csv.writer(log_file)

csv_writer.writerow([
    "timestamp",
    "track_id",
    "class_name",
    "risk",
    "distance_m",
    "closing_speed_mps",
    "ttc_seconds",
])

depth_map = None
frame_count = 0

start_time = time.perf_counter()
previous_frame_time = start_time

fps_display = 0.0

is_live_source = isinstance(VIDEO_SOURCE, int)
frame_interval = 1.0 / source_fps

WINDOW_NAME = "VisionDrive - Real-Time ADAS Dashboard"

# WINDOW_KEEPRATIO prevents OpenCV from forcing a different
# aspect ratio when the window is resized.
cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO,
)

# Calculate the preview size using the original video dimensions.
initial_scale = min(
    DISPLAY_MAX_WIDTH / width,
    DISPLAY_MAX_HEIGHT / height,
    1.0,
)

preview_width = max(1, int(width * initial_scale))
preview_height = max(1, int(height * initial_scale))

cv2.resizeWindow(
    WINDOW_NAME,
    preview_width,
    preview_height,
)

print("\nVisionDrive Real-Time ADAS started.")
print("Video source:", VIDEO_SOURCE)
print("Original resolution:", f"{width}x{height}")
print("Source FPS:", round(source_fps, 2))
print("Lane detection: ENABLED")
print("Lane departure warning: ENABLED")
print("Press Q to quit.")


# ==========================================================
# 6. REAL-TIME PROCESSING LOOP
# ==========================================================

try:

    while True:

        success, frame = cap.read()

        if not success:
            print("Video ended.")
            break

        # Ensure all processing starts with the original frame.
        original_frame = frame.copy()

        frame_count += 1
        current_time = time.perf_counter()

        # --------------------------------------------------
        # A. VIDEO TIMING
        # --------------------------------------------------

        if is_live_source:
            timestamp = current_time - start_time

            dt = max(
                current_time - previous_frame_time,
                0.001,
            )
        else:
            timestamp = (frame_count - 1) / source_fps
            dt = 1.0 / source_fps

        previous_frame_time = current_time

        # --------------------------------------------------
        # B. LANE DETECTION
        # --------------------------------------------------

        lane_frame, lane_info = lane_detector.detect(
            original_frame.copy()
        )

        # Keep output frame dimensions consistent with the source.
        if lane_frame.shape[:2] != original_frame.shape[:2]:
            lane_frame = cv2.resize(
                lane_frame,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )

        normalized_offset = lane_info.get("normalized_offset")

        # --------------------------------------------------
        # C. LANE DEPARTURE WARNING
        # --------------------------------------------------

        ldw_info = lane_warning.update(
            normalized_offset,
            timestamp,
        )

        lane_status = ldw_info["status"]

        annotated = lane_frame.copy()

        # --------------------------------------------------
        # D. YOLO DETECTION + BYTETRACK
        # --------------------------------------------------

        results = model.track(
            original_frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False,
        )

        result = results[0]

        # --------------------------------------------------
        # E. MONOCULAR DEPTH ESTIMATION
        # --------------------------------------------------

        new_depth_available = (
            (frame_count - 1) % DEPTH_EVERY_N_FRAMES == 0
        )

        if new_depth_available:
            depth_map = depth_estimator.estimate(original_frame)

        # --------------------------------------------------
        # F. TRACKING + MOTION + COLLISION RISK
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
                boxes, track_ids, class_ids
            ):

                x1, y1, x2, y2 = map(float, box)

                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                active_ids.append(track_id)

                class_name = get_class_name(model, class_id)

                motion = motion_estimator.update(
                    track_id,
                    (center_x, center_y),
                    dt,
                )

                if class_name not in RISK_CLASSES:
                    continue

                # Update risk only when a fresh depth map exists.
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

                            csv_writer.writerow([
                                round(timestamp, 3),
                                track_id,
                                class_name,
                                risk_result["risk"],
                                round(risk_result["distance"], 3),
                                (
                                    ""
                                    if risk_result["closing_speed"] is None
                                    else round(
                                        risk_result["closing_speed"], 3
                                    )
                                ),
                                (
                                    ""
                                    if risk_result["ttc"] is None
                                    else round(risk_result["ttc"], 3)
                                ),
                            ])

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
        # G. CLEAN UP LOST TRACKS
        # --------------------------------------------------

        motion_estimator.cleanup(active_ids)
        collision_estimator.cleanup(active_ids)

        # --------------------------------------------------
        # H. UNIFIED ADAS DASHBOARD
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

        cv2.rectangle(
            annotated,
            (10, 10),
            (width - 10, 255),
            (25, 25, 25),
            -1,
        )

        draw_text(
            annotated,
            "VISIONDRIVE | INTELLIGENT ADAS",
            25, 38, (255, 255, 255), 0.7
        )

        draw_text(
            annotated,
            overall_status,
            25, 72, overall_color, 0.75
        )

        draw_text(
            annotated,
            f"DANGER: {danger_count}",
            25, 105, (0, 0, 255), 0.55
        )

        draw_text(
            annotated,
            f"CAUTION: {caution_count}",
            190, 105, (0, 165, 255), 0.55
        )

        draw_text(
            annotated,
            f"SAFE: {safe_count}",
            370, 105, (0, 255, 0), 0.55
        )

        draw_text(
            annotated,
            f"COLLECTING: {collecting_count}",
            25, 135, (255, 200, 0), 0.5
        )

        draw_text(
            annotated,
            f"OUTSIDE CORRIDOR: {outside_corridor_count}",
            230, 135, (180, 180, 180), 0.5
        )

        draw_text(
            annotated,
            f"WAITING: {waiting_count}",
            25, 163, (255, 255, 255), 0.45
        )

        lane_color = get_lane_warning_color(lane_status)

        draw_text(
            annotated,
            f"LANE STATUS: {lane_status}",
            25, 195, lane_color, 0.65
        )

        offset_text = (
            f"{normalized_offset:.3f}"
            if normalized_offset is not None
            else "Unavailable"
        )

        draw_text(
            annotated,
            f"LANE OFFSET: {offset_text}",
            25, 225, (255, 255, 255), 0.55
        )

        curvature = lane_info.get("average_curvature_px")

        curvature_text = (
            f"{curvature:.1f} px"
            if curvature is not None
            else "Unavailable"
        )

        draw_text(
            annotated,
            f"CURVATURE: {curvature_text}",
            350, 225, (255, 255, 0), 0.5
        )

        # --------------------------------------------------
        # I. FPS
        # --------------------------------------------------

        processing_time = time.perf_counter() - current_time

        current_fps = 1.0 / max(processing_time, 0.001)

        fps_display = (
            current_fps
            if fps_display == 0
            else 0.9 * fps_display + 0.1 * current_fps
        )

        draw_text(
            annotated,
            f"PROCESSING FPS: {fps_display:.1f}",
            450, 163, (255, 255, 255), 0.45
        )

        draw_text(
            annotated,
            f"VIDEO TIME: {timestamp:.1f}s",
            650, 163, (255, 255, 255), 0.45
        )

        # --------------------------------------------------
        # J. SAVE FULL-RESOLUTION OUTPUT
        # --------------------------------------------------

        # The output video always uses original dimensions.
        writer.write(annotated)

        # --------------------------------------------------
        # K. DISPLAY FULL FRAME WITHOUT ZOOM OR CROPPING
        # --------------------------------------------------

        display_frame = resize_for_display(
            annotated,
            DISPLAY_MAX_WIDTH,
            DISPLAY_MAX_HEIGHT,
        )

        cv2.imshow(WINDOW_NAME, display_frame)

        # --------------------------------------------------
        # L. PLAYBACK CONTROL
        # --------------------------------------------------

        if is_live_source:
            wait_ms = 1
        else:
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

    print(
        "Processing time:",
        round(total_time, 2),
        "seconds",
    )

    print(
        "Average processing FPS:",
        round(frame_count / max(total_time, 0.001), 2),
    )

    print("Output video:", OUTPUT_VIDEO)
    print("Collision log:", RISK_LOG)
