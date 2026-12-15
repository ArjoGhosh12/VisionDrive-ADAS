import os
import time

import cv2
import numpy as np

from src.tracking import VehicleTracker
from src.motion_estimation import ObjectMotionEstimator
from src.depth_estimation import DepthEstimator
from src.collision_warning import CollisionRiskEstimator


# ==================================================
# CONFIGURATION
# ==================================================

VIDEO_SOURCE = "datasets/road_video.mp4"
MODEL_PATH = "models/yolo11n.pt"
OUTPUT_PATH = "outputs/visiondrive_phase4.mp4"
LOG_PATH = "outputs/risk_log.csv"

DEPTH_EVERY_N_FRAMES = 5

# BGR colours
RISK_COLORS = {
    "INITIALIZING": (255, 255, 255),
    "SAFE": (0, 255, 0),
    "CAUTION": (0, 165, 255),
    "DANGER": (0, 0, 255)
}


def put_text(image, text, x, y, color, scale=0.5):
    cv2.putText(
        image, text, (int(x), int(y)),
        cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2
    )


def draw_label(image, lines, x, box_top):
    """Draw stacked (text, colour) lines on a dark panel above a box."""
    font, scale, line_h = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 24

    panel_w = max(
        cv2.getTextSize(text, font, scale, 2)[0][0]
        for text, _ in lines
    ) + 10
    panel_h = line_h * len(lines) + 6

    # Keep the panel inside the frame
    x = max(0, min(int(x), image.shape[1] - panel_w))
    top = max(0, int(box_top) - panel_h - 4)

    cv2.rectangle(
        image, (x, top), (x + panel_w, top + panel_h),
        (30, 30, 30), -1
    )

    for i, (text, color) in enumerate(lines):
        put_text(
            image, text, x + 5, top + line_h * (i + 1) - 4,
            color, scale
        )


# ==================================================
# INITIALIZATION
# ==================================================

print("Initializing VisionDrive Phase 4...")

tracker = VehicleTracker(MODEL_PATH)
motion_estimator = ObjectMotionEstimator()
depth_estimator = DepthEstimator()

collision_estimator = CollisionRiskEstimator(
    caution_ttc=4.0,
    danger_ttc=2.0,
    min_closing_speed=0.5,
    history_size=5
)

cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_SOURCE}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
video_fps = cap.get(cv2.CAP_PROP_FPS)

if not video_fps or video_fps <= 0:
    video_fps = 30.0

dt = 1.0 / video_fps

os.makedirs("outputs", exist_ok=True)

writer = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*"mp4v"),
    video_fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output video")

log = open(LOG_PATH, "w")
log.write("time_s,track_id,risk,distance_m,closing_speed_mps,ttc_s\n")


# ==================================================
# VIDEO PROCESSING
# ==================================================

depth_map = None
depth_visual = None
frame_count = 0
start_time = time.time()

print("\nVisionDrive Phase 4 Started!")
print("Press Q to stop processing.\n")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1
    timestamp = (frame_count - 1) / video_fps

    # STEP 1: YOLO + BYTETRACK
    results = tracker.process_frame(frame)

    # Boxes only: hide YOLO's class name and confidence text
    annotated_frame = results.plot(labels=False, conf=False)

    # STEP 2: DEPTH (every N frames)
    new_depth_available = (
        (frame_count - 1) % DEPTH_EVERY_N_FRAMES == 0
    )

    if new_depth_available:
        depth_map = depth_estimator.estimate(frame)
        depth_visual = depth_estimator.normalize_depth(depth_map)

    # STEP 3: TRACKING + MOTION + DEPTH + RISK
    active_ids = []
    danger_count = 0
    caution_count = 0

    if results.boxes is not None and results.boxes.id is not None:

        boxes = results.boxes.xyxy.cpu().numpy()
        ids = results.boxes.id.cpu().numpy().astype(int)
        classes = results.boxes.cls.cpu().numpy().astype(int)

        for box, track_id, class_id in zip(boxes, ids, classes):

            x1, y1, x2, y2 = map(float, box)
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            active_ids.append(track_id)

            motion = motion_estimator.update(
                track_id, (center_x, center_y), dt
            )

            # Only use depth on the frame it was computed for
            object_distance = None

            if new_depth_available:
                object_distance = depth_estimator.get_object_depth(
                    depth_map, box
                )

            id_line = (
                f"ID {track_id} | {motion['direction']}",
                (0, 255, 255)
            )

            if class_id not in collision_estimator.VEHICLE_CLASSES:
                draw_label(annotated_frame, [id_line], x1, y1)
                continue

            if object_distance is not None:
                result = collision_estimator.update(
                    track_id=track_id,
                    distance=object_distance,
                    timestamp=timestamp,
                    center_x=center_x,
                    frame_width=width
                )

                if result:
                    speed = result["closing_speed"]
                    ttc = result["ttc"]
                    log.write(
                        f"{timestamp:.2f},{track_id},{result['risk']},"
                        f"{result['distance']:.2f},"
                        f"{'' if speed is None else round(speed, 2)},"
                        f"{'' if ttc is None else round(ttc, 2)}\n"
                    )

            status = collision_estimator.get_status(track_id)

            if status is None:
                draw_label(annotated_frame, [id_line], x1, y1)
                continue

            risk = status["risk"]

            if risk == "DANGER":
                danger_count += 1
            elif risk == "CAUTION":
                caution_count += 1

            label = f"{risk} | {status['distance']:.1f} m"

            if status["ttc"] is not None:
                label += f" | TTC {status['ttc']:.2f}s"

            draw_label(
                annotated_frame,
                [id_line, (label, RISK_COLORS[risk])],
                x1, y1
            )

    # STEP 4: CLEANUP INACTIVE TRACKS
    motion_estimator.cleanup(active_ids)
    collision_estimator.cleanup(active_ids)

    # STEP 5: GLOBAL WARNING
    if danger_count > 0:
        warning_text = "FORWARD COLLISION WARNING!"
        warning_color = RISK_COLORS["DANGER"]
    elif caution_count > 0:
        warning_text = "COLLISION RISK - CAUTION"
        warning_color = RISK_COLORS["CAUTION"]
    else:
        warning_text = "COLLISION STATUS: MONITORING"
        warning_color = RISK_COLORS["SAFE"]

    cv2.rectangle(
        annotated_frame, (10, 55), (width - 10, 100),
        (30, 30, 30), -1
    )
    put_text(
        annotated_frame, warning_text, 20, 85, warning_color, 0.75
    )

    # STEP 6: FPS
    processing_fps = frame_count / max(time.time() - start_time, 1e-6)
    put_text(
        annotated_frame, f"FPS: {processing_fps:.2f}",
        20, 130, (255, 255, 255), 0.65
    )

    # STEP 7: SAVE AND DISPLAY
    writer.write(annotated_frame)

    cv2.imshow("VisionDrive - ADAS Phase 4", annotated_frame)

    if depth_visual is not None:
        cv2.imshow(
            "VisionDrive - Depth Map",
            cv2.applyColorMap(depth_visual, cv2.COLORMAP_INFERNO)
        )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==================================================
# CLEANUP AND REPORT
# ==================================================

cap.release()
writer.release()
log.close()
cv2.destroyAllWindows()

total_time = time.time() - start_time

print("\nVISIONDRIVE PHASE 4 COMPLETED")
print("Processed frames:", frame_count)
print("Processing time:", round(total_time, 2), "seconds")
print("Average FPS:", round(frame_count / max(total_time, 1e-6), 2))
print("Output saved:", OUTPUT_PATH)
print("Risk log:", LOG_PATH)