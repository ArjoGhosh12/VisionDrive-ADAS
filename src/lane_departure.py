<<<<<<< HEAD

from collections import deque


class LaneDepartureWarning:

    def __init__(
        self,
        warning_threshold=0.36,
        departure_threshold=0.48,
        drift_threshold=0.025,
        history_size=5
    ):
        self.warning_threshold = warning_threshold
        self.departure_threshold = departure_threshold
        self.drift_threshold = drift_threshold

        self.history = deque(maxlen=history_size)

    def update(self, normalized_offset, timestamp):

        if normalized_offset is None:
            self.history.clear()

            return {
                "status": "LANE DATA UNAVAILABLE",
                "offset": None,
                "drift_rate": None
            }

        self.history.append(
            (float(timestamp), float(normalized_offset))
        )

        drift_rate = 0.0

        if len(self.history) >= 2:

            first_time, first_offset = self.history[0]
            last_time, last_offset = self.history[-1]

            elapsed = last_time - first_time

            if elapsed > 0:
                drift_rate = (
                    last_offset - first_offset
                ) / elapsed

        status = "CENTRED"

        # Positive offset means vehicle is right
        # of the estimated lane centre.
        if normalized_offset >= self.departure_threshold:

            status = "RIGHT LANE DEPARTURE"

        elif normalized_offset <= -self.departure_threshold:

            status = "LEFT LANE DEPARTURE"

        elif normalized_offset >= self.warning_threshold:

            if drift_rate > self.drift_threshold:
                status = "DRIFTING RIGHT"
            else:
                status = "NEAR RIGHT BOUNDARY"

        elif normalized_offset <= -self.warning_threshold:

            if drift_rate < -self.drift_threshold:
                status = "DRIFTING LEFT"
            else:
                status = "NEAR LEFT BOUNDARY"

        return {
            "status": status,
            "offset": float(normalized_offset),
            "drift_rate": float(drift_rate)
        }
=======

from collections import deque


class LaneDepartureWarning:

    def __init__(
        self,
        warning_threshold=0.36,
        departure_threshold=0.48,
        drift_threshold=0.025,
        history_size=5
    ):
        self.warning_threshold = warning_threshold
        self.departure_threshold = departure_threshold
        self.drift_threshold = drift_threshold

        self.history = deque(maxlen=history_size)

    def update(self, normalized_offset, timestamp):

        if normalized_offset is None:
            self.history.clear()

            return {
                "status": "LANE DATA UNAVAILABLE",
                "offset": None,
                "drift_rate": None
            }

        self.history.append(
            (float(timestamp), float(normalized_offset))
        )

        drift_rate = 0.0

        if len(self.history) >= 2:

            first_time, first_offset = self.history[0]
            last_time, last_offset = self.history[-1]

            elapsed = last_time - first_time

            if elapsed > 0:
                drift_rate = (
                    last_offset - first_offset
                ) / elapsed

        status = "CENTRED"

        # Positive offset means vehicle is right
        # of the estimated lane centre.
        if normalized_offset >= self.departure_threshold:

            status = "RIGHT LANE DEPARTURE"

        elif normalized_offset <= -self.departure_threshold:

            status = "LEFT LANE DEPARTURE"

        elif normalized_offset >= self.warning_threshold:

            if drift_rate > self.drift_threshold:
                status = "DRIFTING RIGHT"
            else:
                status = "NEAR RIGHT BOUNDARY"

        elif normalized_offset <= -self.warning_threshold:

            if drift_rate < -self.drift_threshold:
                status = "DRIFTING LEFT"
            else:
                status = "NEAR LEFT BOUNDARY"

        return {
            "status": status,
            "offset": float(normalized_offset),
            "drift_rate": float(drift_rate)
        }
>>>>>>> b9df966 (feat: Implement lane detection and departure warning system with visualization)
