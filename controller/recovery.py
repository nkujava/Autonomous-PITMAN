"""Selectable feedback controllers for the pursuer's RECOVER state."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from .control import Command, SpeedPI, clamp, wrap_angle

if TYPE_CHECKING:
    from .pit_state_machine import PitConfig, VehicleState


DEFAULT_RECOVERY_CONTROLLER = "pd"


class RecoveryController(Protocol):
    def reset(self) -> None:
        """Clear controller state on entry to RECOVER."""

    def command(
        self, pursuer: VehicleState, lead: VehicleState, *,
        road_heading: float, yaw_rate: float, lead_slow: bool,
    ) -> Command:
        """Return the pursuer's driver inputs for this control tick."""


def heading_hold_steering(heading_error: float, yaw_rate: float, config: PitConfig) -> float:
    """Correct heading error and damp yaw (positive errors indicate a left turn)."""
    steering = config.heading_gain * heading_error + config.yaw_rate_gain * yaw_rate
    return clamp(steering, -config.max_steering, config.max_steering)


class PDRecoveryController:
    """Baseline PD heading hold with braking and PI speed matching."""

    def __init__(self, config: PitConfig) -> None:
        self.config = config
        self._speed = SpeedPI(config)

    def reset(self) -> None:
        self._speed.reset()

    def command(
        self, pursuer: VehicleState, lead: VehicleState, *,
        road_heading: float, yaw_rate: float, lead_slow: bool,
    ) -> Command:
        c = self.config
        error = wrap_angle(pursuer.heading - road_heading)
        steering = heading_hold_steering(error, yaw_rate, c)
        if lead_slow:
            return Command(steering, 0.0, c.recover_slow_brake)
        if abs(yaw_rate) > c.recover_throttle_yaw_rate:
            return Command(steering, 0.0, c.recover_brake)
        throttle, brake = self._speed.command(pursuer.forward_speed, lead.speed)
        return Command(steering, min(throttle, c.recover_max_throttle), brake)


def get_recovery_controller(name: str) -> Callable[[PitConfig], RecoveryController]:
    """Resolve a trial config's recovery controller name to its constructor."""
    if not isinstance(name, str) or name not in _CONTROLLERS:
        available = ", ".join(sorted(_CONTROLLERS))
        raise ValueError(f"Unknown recovery_controller {name!r}. Available: {available}.")
    return _CONTROLLERS[name]


_CONTROLLERS: dict[str, Callable[[PitConfig], RecoveryController]] = {
    DEFAULT_RECOVERY_CONTROLLER: PDRecoveryController,
}
