"""Driver commands and feedback utilities shared by the controllers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pit_state_machine import PitConfig


def wrap_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class Command:
    """Normalized BeamNG driver inputs for ``vehicle.control(...)``."""

    steering: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    parkingbrake: float = 0.0
    ai_chase: bool = False  # True: let BeamNG's chase AI drive instead


class SpeedPI:
    """Speed feedback shared by line-up and PD recovery."""

    def __init__(self, config: PitConfig) -> None:
        self.config = config
        self.integral = 0.0

    def reset(self) -> None:
        self.integral = 0.0

    def command(self, current: float, desired: float) -> tuple[float, float]:
        c = self.config
        error = desired - current
        self.integral = clamp(self.integral + c.speed_ki * error,
                              -c.integral_limit, c.integral_limit)
        demand = c.speed_kp * error + self.integral
        return clamp(demand, 0.0, c.max_throttle), clamp(-demand, 0.0, c.max_brake)
