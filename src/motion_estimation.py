
import cv2
import numpy as np


class ObjectMotionEstimator:

    def __init__(self):

        # Store one Kalman filter for each tracking ID
        self.trackers = {}

        # Track how long an ID has been inactive
        self.last_seen = {}

    def create_kalman_filter(self, x, y, dt):

        kf = cv2.KalmanFilter(4, 2)

        # State transition matrix
        kf.transitionMatrix = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        # Measurement matrix
        kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)

        # Process noise
        kf.processNoiseCov = np.eye(
            4, dtype=np.float32
        ) * 0.03

        # Measurement noise
        kf.measurementNoiseCov = np.eye(
            2, dtype=np.float32
        ) * 10

        # Initial state
        kf.statePost = np.array([
            [x],
            [y],
            [0],
            [0]
        ], dtype=np.float32)

        kf.errorCovPost = np.eye(
            4, dtype=np.float32
        ) * 100

        return kf

    def update(self, track_id, center, dt):

        x, y = center

        dt = max(0.001, min(float(dt), 1.0))

        # Create a new filter for a new tracking ID
        if track_id not in self.trackers:

            self.trackers[track_id] = (
                self.create_kalman_filter(x, y, dt)
            )

            self.last_seen[track_id] = 0

            return {
                "x": x,
                "y": y,
                "vx": 0.0,
                "vy": 0.0,
                "speed": 0.0,
                "direction": "INITIALIZING"
            }

        kf = self.trackers[track_id]

        # Update transition matrix for current time interval
        kf.transitionMatrix = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        # Predict the next state
        kf.predict()

        # Actual observation from YOLO + ByteTrack
        measurement = np.array([
            [x],
            [y]
        ], dtype=np.float32)

        # Correct the prediction
        estimated = kf.correct(measurement)

        # Extract estimated position and velocity
        est_x = float(estimated[0, 0])
        est_y = float(estimated[1, 0])

        vx = float(estimated[2, 0])
        vy = float(estimated[3, 0])

        speed = float(np.sqrt(vx**2 + vy**2))

        # Determine image-plane movement direction
        threshold = 8

        horizontal = (
            "RIGHT" if vx > threshold
            else "LEFT" if vx < -threshold
            else ""
        )

        vertical = (
            "DOWN" if vy > threshold
            else "UP" if vy < -threshold
            else ""
        )

        direction = "-".join(
            part for part in [vertical, horizontal] if part
        ) or "STATIONARY"

        self.last_seen[track_id] = 0

        return {
            "x": est_x,
            "y": est_y,
            "vx": vx,
            "vy": vy,
            "speed": speed,
            "direction": direction
        }

    def cleanup(self, active_ids):

        # Remove filters for IDs that have disappeared
        for track_id in list(self.trackers.keys()):

            if track_id not in active_ids:

                self.last_seen[track_id] += 1

                if self.last_seen[track_id] > 30:

                    del self.trackers[track_id]
                    del self.last_seen[track_id]
