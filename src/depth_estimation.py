
import torch
import numpy as np

from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation
)


class DepthEstimator:

    def __init__(self):

        self.model_name = (
        "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
         )

        # We initially use CPU for your laptop
        self.device = torch.device("cpu")

        print("Loading Depth Anything V2 Small...")

        self.processor = AutoImageProcessor.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForDepthEstimation.from_pretrained(
            self.model_name
        )

        self.model.to(self.device)
        self.model.eval()

        print("Depth model loaded successfully!")

    
    def get_object_depth(self, depth_map, box):

        height, width = depth_map.shape

        x1, y1, x2, y2 = map(int, box)

        # Clip coordinates to image boundaries
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))

        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            return None

        # Use central region to reduce background contamination
        box_width = x2 - x1
        box_height = y2 - y1

        cx1 = x1 + int(box_width * 0.25)
        cx2 = x2 - int(box_width * 0.25)

        cy1 = y1 + int(box_height * 0.25)
        cy2 = y2 - int(box_height * 0.25)

        roi = depth_map[cy1:cy2, cx1:cx2]

        # Remove invalid values
        valid_values = roi[np.isfinite(roi)]

        if valid_values.size == 0:
            return None

        # Robust object-level depth statistic
        return float(np.median(valid_values))

    @staticmethod
    def relative_depth_score(depth_map, object_depth):

        # Compare object depth with the whole frame
        low = np.percentile(depth_map, 5)
        high = np.percentile(depth_map, 95)

        if high <= low:
            return 0.5

        score = (
            (object_depth - low) / (high - low)
        )

        return float(np.clip(score, 0, 1))


    def estimate(self, frame):

        height, width = frame.shape[:2]

        # OpenCV BGR -> RGB
        rgb_frame = frame[:, :, ::-1].copy()

        image = Image.fromarray(rgb_frame)

        # Preprocess input
        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

                # Model inference
        with torch.inference_mode():
            outputs = self.model(**inputs)

        # Metric depth prediction
        predicted_depth = outputs.predicted_depth

        # Resize to original frame dimensions
        depth_map = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(height, width),
            mode="bicubic",
            align_corners=False
        ).squeeze()

        return depth_map.cpu().numpy().astype(np.float32)

    @staticmethod
    def normalize_depth(depth_map):

        # Percentile-based normalization for visualization
        low = np.percentile(depth_map, 2)
        high = np.percentile(depth_map, 98)

        normalized = np.clip(
            (depth_map - low) / (high - low + 1e-8),
            0,
            1
        )

        return (normalized * 255).astype(np.uint8)
