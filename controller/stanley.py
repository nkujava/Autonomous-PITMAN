"""Stanley controller for LINE_UP path tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pit_state_machine import PitConfig, VehicleState


@dataclass(frozen=True)
class StanleyConfig:
    """Configuration for the Stanley controller."""
    cross_track_gain: float = 1.0    # Cross-track error gain
    wheelbase: float = 2.8           # Vehicle wheelbase (m) for feedforward
    max_steering: float = 0.5        # Maximum steering command


class StanleyController:
    """Stanley controller for line tracking with cross-track and heading feedback."""

    def __init__(self, config: StanleyConfig) -> None:
        self.config = config

    def command(
        self, pursuer: VehicleState, lead: VehicleState, lateral_offset: float,
        max_steering: float,
    ) -> float:
        """Compute steering command using Stanley controller."""
        c = self.config
        # Path is a line parallel to Lead at lateral_offset (right positive).
        longitudinal, lateral = self._lead_frame(pursuer, lead)
        cross_track = lateral - lateral_offset
        heading_error = self._wrap_angle(lead.heading - pursuer.heading)
        lead_speed = max(lead.forward_speed, 0.5)
        # Lead curvature estimate from yaw rate (approximate)
        lead_yaw_rate = self._estimate_yaw_rate(lead)
        curvature = lead_yaw_rate / lead_speed if lead_speed > 0.5 else 0.0

        speed = max(pursuer.forward_speed, 0.5)
        steering = (
            heading_error
            + math.atan2(c.cross_track_gain * cross_track, speed)
            + math.atan2(c.wheelbase * curvature, 1.0)
        )
        # Positive steering = right (clockwise) in this codebase
        return self._clamp(-steering, -max_steering, max_steering)

    @staticmethod
    def _lead_frame(pursuer: VehicleState, lead: VehicleState) -> tuple[float, float]:
        dx, dy = pursuer.x - lead.x, pursuer.y - lead.y
        longitudinal = dx * lead.hx + dy * lead.hy
        lateral = dx * lead.hy - dy * lead.hx
        return longitudinal, lateral

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    def _estimate_yaw_rate(self, lead: VehicleState) -> float:
        # Approximate: use lateral velocity / speed
        lateral_vel = -lead.vx * lead.hy + lead.vy * lead.hx
        return lateral_vel / max(lead.forward_speed, 0.5)


def create_stanley_config(config: "PitConfig") -> StanleyConfig:
    """Create StanleyConfig from PitConfig."""
    return StanleyConfig(
        cross_track_gain=config.stanley_cross_track_gain,
        wheelbase=config.stanley_wheelbase,
        max_steering=config.max_steering,
    )
