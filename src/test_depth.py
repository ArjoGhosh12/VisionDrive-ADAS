
import cv2
import matplotlib.pyplot as plt

from src.depth_estimation import DepthEstimator


VIDEO_PATH = "datasets/road_video.mp4"

# Initialize model
depth_estimator = DepthEstimator()

# Read one frame
cap = cv2.VideoCapture(VIDEO_PATH)

ret, frame = cap.read()

cap.release()

if not ret:
    raise RuntimeError("Could not read video frame")

# Predict depth
depth_map = depth_estimator.estimate(frame)

# Normalize for visualization
depth_visual = depth_estimator.normalize_depth(
    depth_map
)

# Display original image and depth map
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
plt.title("Original Road Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(depth_visual, cmap="inferno")
plt.title("Depth Anything V2 Prediction")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Original image shape:", frame.shape)
print("Depth map shape:", depth_map.shape)

print(
    "Depth range:",
    float(depth_map.min()),
    "to",
    float(depth_map.max())
)
