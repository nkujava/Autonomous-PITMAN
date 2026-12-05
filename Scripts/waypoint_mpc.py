"""Calibrated MPC used by the standalone fixed-waypoint trial."""

from __future__ import annotations

from controller.mpc_recovery import (
    ETK800_RESPONSE as RESPONSE,
    ETK800_SPEED_KNOTS as SPEEDS,
    MPCRecoveryController,
)


class CalibratedWaypointMPC(MPCRecoveryController):
    def __init__(self, config, *, lane=None, smooth_recovery=False,
                 path_tracking_max_speed=30.0) -> None:
        super().__init__(
            config, lane=lane, smooth_recovery=smooth_recovery,
            path_tracking_max_speed=path_tracking_max_speed,
            vehicle_model="etk800",
        )
