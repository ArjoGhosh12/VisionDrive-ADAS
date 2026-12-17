
import cv2
from pathlib import Path
from src.lane_departure import LaneDepartureWarning
import time
from src.lane_detection import LaneDetector


BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "datasets" / "dashcam_video.mp4"

if not VIDEO_PATH.exists():
    raise FileNotFoundError(
        f"Video not found: {VIDEO_PATH}"
    )

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not open dashcam video.")

detector = LaneDetector()
lane_warning = LaneDepartureWarning()

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

delay = max(1, int(1000 / fps))

print("VisionDrive Phase 2: Lane Curvature Estimation")
print("Press Q to exit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    output, lane_info = detector.detect(frame)
    timestamp = (cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0

    ldw_info = lane_warning.update(
        lane_info["normalized_offset"],
        timestamp
    )

    warning_status = ldw_info["status"]

    if warning_status == "RIGHT LANE DEPARTURE":
        warning_color = (0, 0, 255)

    elif warning_status == "LEFT LANE DEPARTURE":
        warning_color = (0, 0, 255)

    elif warning_status.startswith("DRIFTING"):
        warning_color = (0, 165, 255)

    elif warning_status.startswith("NEAR"):
        warning_color = (0, 165, 255)

    else:
        warning_color = (0, 255, 0)

    cv2.putText(
        output,
        f"LANE WARNING: {warning_status}",
        (30, 295),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        warning_color,
        2
    )

    # Vehicle position information
    position = lane_info["position_status"]

    offset = lane_info["lateral_offset_px"]
    normalized = lane_info["normalized_offset"]

    offset_text = (
        f"{offset:.1f} px"
        if offset is not None
        else "Unavailable"
    )

    normalized_text = (
        f"{normalized:.3f}"
        if normalized is not None
        else "Unavailable"
    )

    cv2.putText(
        output,
        f"Position: {position}",
        (30, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Lateral offset: {offset_text}",
        (30, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Normalized offset: {normalized_text}",
        (30, 255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    left_radius = lane_info["left_curvature_px"]
    right_radius = lane_info["right_curvature_px"]
    average_radius = lane_info["average_curvature_px"]

    left_text = (
        f"{left_radius:.1f} px"
        if left_radius is not None
        else "Unavailable"
    )

    right_text = (
        f"{right_radius:.1f} px"
        if right_radius is not None
        else "Unavailable"
    )

    average_text = (
        f"{average_radius:.1f} px"
        if average_radius is not None
        else "Unavailable"
    )

    cv2.putText(
        output,
        f"Left curvature: {left_text}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Right curvature: {right_text}",
        (30, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Average: {average_text}",
        (30, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 0),
        2
    )

    cv2.putText(
        output,
        f"Road: {lane_info['road_type']}",
        (30, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "VisionDrive - Phase 2 Lane Curvature",
        output
    )

    if cv2.waitKey(delay) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Phase 2 completed.")


import cv2
from pathlib import Path
from src.lane_departure import LaneDepartureWarning
import time
from src.lane_detection import LaneDetector


BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "datasets" / "dashcam_video.mp4"

if not VIDEO_PATH.exists():
    raise FileNotFoundError(
        f"Video not found: {VIDEO_PATH}"
    )

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not open dashcam video.")

detector = LaneDetector()
lane_warning = LaneDepartureWarning()

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

delay = max(1, int(1000 / fps))

print("VisionDrive Phase 2: Lane Curvature Estimation")
print("Press Q to exit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    output, lane_info = detector.detect(frame)
    timestamp = (cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0

    ldw_info = lane_warning.update(
        lane_info["normalized_offset"],
        timestamp
    )

    warning_status = ldw_info["status"]

    if warning_status == "RIGHT LANE DEPARTURE":
        warning_color = (0, 0, 255)

    elif warning_status == "LEFT LANE DEPARTURE":
        warning_color = (0, 0, 255)

    elif warning_status.startswith("DRIFTING"):
        warning_color = (0, 165, 255)

    elif warning_status.startswith("NEAR"):
        warning_color = (0, 165, 255)

    else:
        warning_color = (0, 255, 0)

    cv2.putText(
        output,
        f"LANE WARNING: {warning_status}",
        (30, 295),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        warning_color,
        2
    )

    # Vehicle position information
    position = lane_info["position_status"]

    offset = lane_info["lateral_offset_px"]
    normalized = lane_info["normalized_offset"]

    offset_text = (
        f"{offset:.1f} px"
        if offset is not None
        else "Unavailable"
    )

    normalized_text = (
        f"{normalized:.3f}"
        if normalized is not None
        else "Unavailable"
    )

    cv2.putText(
        output,
        f"Position: {position}",
        (30, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Lateral offset: {offset_text}",
        (30, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Normalized offset: {normalized_text}",
        (30, 255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    left_radius = lane_info["left_curvature_px"]
    right_radius = lane_info["right_curvature_px"]
    average_radius = lane_info["average_curvature_px"]

    left_text = (
        f"{left_radius:.1f} px"
        if left_radius is not None
        else "Unavailable"
    )

    right_text = (
        f"{right_radius:.1f} px"
        if right_radius is not None
        else "Unavailable"
    )

    average_text = (
        f"{average_radius:.1f} px"
        if average_radius is not None
        else "Unavailable"
    )

    cv2.putText(
        output,
        f"Left curvature: {left_text}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Right curvature: {right_text}",
        (30, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Average: {average_text}",
        (30, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 0),
        2
    )

    cv2.putText(
        output,
        f"Road: {lane_info['road_type']}",
        (30, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "VisionDrive - Phase 2 Lane Curvature",
        output
    )

    if cv2.waitKey(delay) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Phase 2 completed.")
