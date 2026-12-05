"""Calibrated MPC used by the standalone fixed-waypoint trial."""

from __future__ import annotations

import numpy as np

from controller.mpc_recovery import MPCRecoveryController


# Mirrored ETK 800 pulse runs on tech_ground at 20 Hz. The fitted rows predict
# lateral speed and yaw rate from lateral speed, yaw rate, previous steering, and current steering.
# Regenerate the fits with calibrate_waypoint_steering.py when the test vehicle changes.
SPEEDS = (10.2923, 15.3253, 19.8952, 23.5359, 27.1245, 29.8884)
RESPONSE = np.array([
    [[0.470610, -0.093969, -0.856124, -0.305942], [0.615619, 0.255609, -0.291131, 0.000029]],
    [[0.417617, -0.316076, -0.904563, -0.421004], [0.488201, 0.616519, -0.321726, -0.014402]],
    [[0.544673, -0.716680, -0.653727, -0.477225], [0.252630, 0.841775, -0.587813, 0.027583]],
    [[0.580842, -0.846546, -0.600612, -0.448995], [0.201712, 0.872723, -0.713009, 0.047257]],
    [[0.671632, -1.065307, -0.287387, -0.521321], [0.134743, 0.910174, -0.785712, 0.087732]],
    [[0.611500, -1.173012, -0.271310, -0.557772], [0.150692, 0.930349, -0.770829, 0.083956]],
])


class CalibratedWaypointMPC(MPCRecoveryController):
    def _prediction_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        base_a, base_b = super()._prediction_matrices()
        if self._model_speed < 10.0 or self._smooth_recovery:
            return base_a, base_b
        index = int(np.clip(np.searchsorted(SPEEDS, self._model_speed), 1, len(SPEEDS) - 1))
        lo, hi = SPEEDS[index - 1], SPEEDS[index]
        fraction = float(np.clip((self._model_speed - lo) / (hi - lo), 0.0, 1.0))
        response = RESPONSE[index - 1] + fraction * (RESPONSE[index] - RESPONSE[index - 1])

        a, b = np.zeros((6, 6)), np.zeros((6, 2))
        a[:5, :5], b[:5] = base_a, base_b
        a[2:4, 2:4], a[2:4, 5], b[2:4, 0] = response[:, :2], response[:, 2], response[:, 3]
        b[5, 0] = 1.0
        return a, b
