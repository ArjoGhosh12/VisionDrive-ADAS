from collections import defaultdict, deque

import numpy as np


class CollisionRiskEstimator:
    # COCO class IDs:
    # car = 2, motorcycle = 3, bus = 5, truck = 7
    VEHICLE_CLASSES = {2, 3, 5, 7}

    def __init__(
        self,
        caution_ttc=4.0,
        danger_ttc=2.0,
        min_closing_speed=0.5,
        history_size=5,
        corridor_half_width=0.18,
        max_missed_frames=30
    ):
        self.caution_ttc = caution_ttc
        self.danger_ttc = danger_ttc
        self.min_closing_speed = min_closing_speed

        # Fraction of frame width on EACH side of the centre
        self.corridor_half_width = corridor_half_width

        # Keep a track's history through short detection dropouts
        self.max_missed_frames = max_missed_frames

        self.history = defaultdict(
            lambda: deque(maxlen=history_size)
        )
        self.status = {}
        self.missed = {}

    def update(self, track_id, distance, timestamp, center_x, frame_width):
        """
        Update collision risk for one tracked vehicle.

        distance: estimated distance in metres
        timestamp: video timestamp in seconds
        center_x: horizontal center of bounding box
        frame_width: width of video frame
        """

        if distance is None or not np.isfinite(distance):
            return None

        if distance <= 0 or frame_width <= 0:
            return None

        # Only consider vehicles in the forward corridor
        offset = abs(center_x - frame_width / 2)

        if offset > frame_width * self.corridor_half_width:
            self.history.pop(track_id, None)
            self.status.pop(track_id, None)
            return None

        history = self.history[track_id]

        # Old readings are not comparable after a long gap
        if history and timestamp - history[-1][0] > 1.0:
            history.clear()

        history.append((float(timestamp), float(distance)))

        # Need at least 3 depth measurements
        if len(history) < 3:
            result = self._store(
                track_id,
                "COLLECTING DATA",
                distance
            )

            result["measurements"] = len(history)
            result["required_measurements"] = 3

            return result

        times = np.array([t for t, _ in history], dtype=np.float64)
        distances = np.array([d for _, d in history], dtype=np.float64)

        if times[-1] - times[0] <= 0:
            return self.status.get(track_id)

        # Negative slope means the object is approaching
        closing_speed = -float(np.polyfit(times, distances, 1)[0])

        if closing_speed <= self.min_closing_speed:
            return self._store(
                track_id, "SAFE", distance, closing_speed
            )

        ttc = float(distance) / closing_speed

        if ttc <= self.danger_ttc:
            risk = "DANGER"
        elif ttc <= self.caution_ttc:
            risk = "CAUTION"
        else:
            risk = "SAFE"

        return self._store(
            track_id, risk, distance, closing_speed, ttc
        )

    def _store(self, track_id, risk, distance,
               closing_speed=None, ttc=None):
        result = {
            "risk": risk,
            "ttc": ttc,
            "closing_speed": closing_speed,
            "distance": float(distance)
        }
        self.status[track_id] = result
        return result

    def get_status(self, track_id):
        """Get the most recently calculated risk for a track."""
        return self.status.get(track_id)

    def cleanup(self, active_ids):
        """Remove tracks missing for more than max_missed_frames."""
        active_ids = set(active_ids)

        for track_id in list(self.history.keys()):
            if track_id in active_ids:
                self.missed[track_id] = 0
                continue

            self.missed[track_id] = self.missed.get(track_id, 0) + 1

            if self.missed[track_id] > self.max_missed_frames:
                del self.history[track_id]
                self.status.pop(track_id, None)
                del self.missed[track_id]
