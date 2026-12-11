"""Selectable feedback controllers for the pursuer's RECOVER state."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import atan2, copysign, cos, isfinite, sin
from typing import TYPE_CHECKING, Protocol

from .control import Command, SpeedPI, clamp, wrap_angle

if TYPE_CHECKING:
    from .pit_state_machine import PitConfig, VehicleState


DEFAULT_RECOVERY_CONTROLLER = "pd"


@dataclass(frozen=True)
class RecoveryLane:
    """Straight reference in world coordinates. Width is usable by the car center."""

    x: float
    y: float
    heading: float
    half_width: float
    curvature: float = 0.0

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x, self.y, self.heading, self.half_width, self.curvature)):
            raise ValueError("Recovery lane values must be finite.")
        if self.half_width <= 0.0:
            raise ValueError("Recovery lane half_width must be positive.")

    def cross_track_error(self, x: float, y: float) -> float:
        return -(x - self.x) * sin(self.heading) + (y - self.y) * cos(self.heading)


class RecoveryController(Protocol):
    def reset(self) -> None:
        """Clear controller state on entry to RECOVER."""

    def command(
        self, pursuer: VehicleState, lead: VehicleState, *,
        road_heading: float, yaw_rate: float, lead_slow: bool,
        lane: RecoveryLane | None = None,
    ) -> Command:
        """Return the pursuer's driver inputs for this control tick."""


def heading_hold_steering(heading_error: float, yaw_rate: float, config: PitConfig) -> float:
    """Correct heading error and damp yaw (positive errors indicate a left turn)."""
    steering = config.heading_gain * heading_error + config.yaw_rate_gain * yaw_rate
    return clamp(steering, -config.max_steering, config.max_steering)


class PDRecoveryController:
    """PD heading hold with optional lane keeping (cross-track + boundary) and PI speed matching."""

    def __init__(self, config: PitConfig) -> None:
        self.config = config
        self._speed = SpeedPI(config)

    def reset(self) -> None:
        self._speed.reset()

    def command(
        self, pursuer: VehicleState, lead: VehicleState, *,
        road_heading: float, yaw_rate: float, lead_slow: bool,
        lane: RecoveryLane | None = None,
    ) -> Command:
        c = self.config
        error = wrap_angle(pursuer.heading - road_heading)
        steering = heading_hold_steering(error, yaw_rate, c)

        # Lane keeping: cross-track feedback + boundary gain boost
        if lane is not None:
            cross_track = lane.cross_track_error(pursuer.x, pursuer.y)
            # Cross-track feedback (positive cross_track = right of center -> steer left/negative)
            steering -= c.recover_cross_track_gain * cross_track
            # Boundary gain boost: increase steering toward center when near edges
            boundary_ratio = abs(cross_track) / max(lane.half_width, 0.1)
            if boundary_ratio > c.recover_boundary_threshold:
                boundary_gain = (boundary_ratio - c.recover_boundary_threshold) / (1.0 - c.recover_boundary_threshold)
                steering -= copysign(c.recover_boundary_gain * boundary_gain, cross_track)
            # Curvature feedforward if lane has curvature
            if lane.curvature != 0.0:
                steering -= atan2(c.recover_wheelbase * lane.curvature, 1.0)

        steering = clamp(steering, -c.max_steering, c.max_steering)

        if lead_slow:
            return Command(steering, 0.0, c.recover_slow_brake)
        if abs(yaw_rate) > c.recover_throttle_yaw_rate:
            return Command(steering, 0.0, c.recover_brake)
        throttle, brake = self._speed.command(pursuer.forward_speed, lead.speed)
        return Command(steering, min(throttle, c.recover_max_throttle), brake)


def _make_mpc(
    config: PitConfig, *, lane: RecoveryLane | None = None,
    recovery_max_speed: float | None = None,
    vehicle_model: str | None = None,
) -> RecoveryController:
    from .mpc_recovery import MAX_MODEL_SPEED, MPCRecoveryController

    return MPCRecoveryController(
        config, lane=lane,
        recovery_max_speed=MAX_MODEL_SPEED if recovery_max_speed is None else recovery_max_speed,
        vehicle_model=vehicle_model,
    )


def get_recovery_controller(
    name: str, *, lane: RecoveryLane | None = None,
    recovery_max_speed: float | None = None,
    vehicle_model: str | None = None,
) -> Callable[[PitConfig], RecoveryController]:
    """Resolve a trial config's recovery controller name to its constructor."""
    if not isinstance(name, str) or name not in _CONTROLLERS:
        available = ", ".join(sorted(_CONTROLLERS))
        raise ValueError(f"Unknown recovery_controller {name!r}. Available: {available}.")
    if name == "mpc" and (
        lane is not None or recovery_max_speed is not None or vehicle_model is not None
    ):
        return partial(
            _make_mpc, lane=lane, recovery_max_speed=recovery_max_speed,
            vehicle_model=vehicle_model,
        )
    return _CONTROLLERS[name]


_CONTROLLERS: dict[str, Callable[[PitConfig], RecoveryController]] = {
    DEFAULT_RECOVERY_CONTROLLER: PDRecoveryController,
    "mpc": _make_mpc,
}
