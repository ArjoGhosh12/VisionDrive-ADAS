
import cv2
import numpy as np


class LaneDetector:

    def __init__(self):
        self.left_fit_history = []
        self.right_fit_history = []
        self.history_size = 5

    def region_of_interest(self, image):

        height, width = image.shape[:2]

        mask = np.zeros_like(image)

        polygon = np.array([[
            (int(width * 0.08), height),
            (int(width * 0.43), int(height * 0.58)),
            (int(width * 0.57), int(height * 0.58)),
            (int(width * 0.92), height)
        ]], dtype=np.int32)

        cv2.fillPoly(mask, polygon, 255)

        return cv2.bitwise_and(image, mask)

    def smooth_fit(self, history, new_fit):

        history.append(new_fit)

        if len(history) > self.history_size:
            history.pop(0)

        return np.mean(history, axis=0)

    def estimate_curvature(self, fit, y_eval):

        if fit is None:
            return None

        A, B, C = fit

        denominator = abs(2 * A)

        if denominator < 1e-8:
            return float("inf")

        radius = (
            (1 + (2 * A * y_eval + B) ** 2) ** 1.5
        ) / denominator

        return float(radius)

    def detect(self, frame):

        height, width = frame.shape[:2]

        # 1. Grayscale
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # 2. Gaussian blur
        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        # 3. Canny edge detection
        edges = cv2.Canny(
            blurred,
            50,
            150
        )

        # 4. Region of interest
        cropped_edges = self.region_of_interest(edges)

        # 5. Extract edge pixel coordinates
        ys, xs = np.nonzero(cropped_edges)

        left_fit = None
        right_fit = None

        # 6. Separate left and right lane pixels
        left_mask = xs < width // 2
        right_mask = xs >= width // 2

        # 7. Quadratic polynomial fitting
        if np.count_nonzero(left_mask) >= 100:

            left_fit = np.polyfit(
                ys[left_mask],
                xs[left_mask],
                2
            )

            left_fit = self.smooth_fit(
                self.left_fit_history,
                left_fit
            )

        if np.count_nonzero(right_mask) >= 100:

            right_fit = np.polyfit(
                ys[right_mask],
                xs[right_mask],
                2
            )

            right_fit = self.smooth_fit(
                self.right_fit_history,
                right_fit
            )

        output = frame.copy()

        y_values = np.linspace(
            int(height * 0.58),
            height - 1,
            50
        )

        left_points = None
        right_points = None

        # 8. Draw left polynomial curve
        if left_fit is not None:

            left_x = (
                left_fit[0] * y_values ** 2
                + left_fit[1] * y_values
                + left_fit[2]
            )

            left_points = np.column_stack(
                (left_x, y_values)
            ).astype(np.int32)

            cv2.polylines(
                output,
                [left_points],
                False,
                (0, 255, 0),
                5
            )

        # 9. Draw right polynomial curve
        if right_fit is not None:

            right_x = (
                right_fit[0] * y_values ** 2
                + right_fit[1] * y_values
                + right_fit[2]
            )

            right_points = np.column_stack(
                (right_x, y_values)
            ).astype(np.int32)

            cv2.polylines(
                output,
                [right_points],
                False,
                (0, 255, 0),
                5
            )

        # 10. Estimate curvature
        y_eval = height - 1

        left_curvature = self.estimate_curvature(
            left_fit,
            y_eval
        )

        right_curvature = self.estimate_curvature(
            right_fit,
            y_eval
        )

        valid_curvatures = [
            value for value in
            [left_curvature, right_curvature]
            if value is not None and np.isfinite(value)
        ]

        if valid_curvatures:
            average_curvature = float(
                np.mean(valid_curvatures)
            )
        else:
            average_curvature = None

        # 11. Classify approximate curvature
        if average_curvature is None:
            road_type = "NOT DETECTED"

        elif average_curvature > 3000:
            road_type = "NEARLY STRAIGHT"

        else:
            road_type = "CURVED ROAD"

        
        # 12. Vehicle position estimation

        vehicle_center = width / 2
        y_eval = height - 1

        lane_center = None
        lane_width = None
        lateral_offset = None
        normalized_offset = None

        position_status = "LANE NOT DETECTED"

        left_x_bottom = None
        right_x_bottom = None

        if left_fit is not None and right_fit is not None:

            left_x_bottom = np.polyval(
                left_fit,
                y_eval
            )

            right_x_bottom = np.polyval(
                right_fit,
                y_eval
            )

            lane_width = right_x_bottom - left_x_bottom

            # Reject implausible lane widths
            if width * 0.20 < lane_width < width * 0.85:

                lane_center = (
                    left_x_bottom + right_x_bottom
                ) / 2

                lateral_offset = (
                    vehicle_center - lane_center
                )

                normalized_offset = (
                    lateral_offset / lane_width
                )

                threshold = 0.05

                if normalized_offset > threshold:
                    position_status = "RIGHT OF CENTRE"

                elif normalized_offset < -threshold:
                    position_status = "LEFT OF CENTRE"

                else:
                    position_status = "CENTRED"

                # Draw lane centre
                cv2.circle(
                    output,
                    (int(lane_center), y_eval - 10),
                    9,
                    (255, 0, 255),
                    -1
                )

                # Draw estimated vehicle centre
                cv2.circle(
                    output,
                    (int(vehicle_center), y_eval - 10),
                    9,
                    (255, 255, 0),
                    -1
                )

                # Draw offset line
                cv2.line(
                    output,
                    (int(lane_center), y_eval - 10),
                    (int(vehicle_center), y_eval - 10),
                    (0, 0, 255),
                    3
                )

            else:
                position_status = "INVALID LANE WIDTH"

        lane_info = {
            "left_detected": left_fit is not None,
            "right_detected": right_fit is not None,

            "left_curvature_px": left_curvature,
            "right_curvature_px": right_curvature,
            "average_curvature_px": average_curvature,
            "road_type": road_type,

            "lane_center": lane_center,
            "vehicle_center": vehicle_center,
            "lane_width_px": lane_width,
            "lateral_offset_px": lateral_offset,
            "normalized_offset": normalized_offset,
            "position_status": position_status,

            "left_fit": left_fit,
            "right_fit": right_fit
        }

        return output, lane_info

