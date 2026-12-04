"""Offline receding-horizon planner for a single car and a fixed waypoint."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

from .control import clamp, wrap_angle

if TYPE_CHECKING:
    from .pit_state_machine import VehicleState


SAMPLE_PERIOD = 0.05
HORIZON_STEPS = 40


def recoverable_lateral_speed_limit(forward_speed: float) -> float:
    """Return the lateral-speed bound used to accept planner states."""
    return max(0.25, 0.15 * forward_speed)


@dataclass(frozen=True)
class PlannerLimits:
    """Motion limits for waypoint planning, in SI units."""

    max_speed: float = 4.0
    max_acceleration: float = 1.0
    max_deceleration: float = 1.8
    max_curvature: float = 0.18
    max_curvature_rate: float = 0.35
    max_lateral_acceleration: float = 1.5
    goal_tolerance: float = 0.40
    stop_speed: float = 0.15

    def __post_init__(self) -> None:
        if any(not math.isfinite(value) or value <= 0 for value in vars(self).values()):
            raise ValueError("All waypoint planner limits must be positive and finite.")
        if self.stop_speed > self.max_speed:
            raise ValueError("stop_speed must not exceed max_speed.")


@dataclass(frozen=True)
class TrajectorySample:
    time: float
    x: float
    y: float
    heading: float
    curvature: float
    target_speed: float


@dataclass(frozen=True)
class PlanResult:
    samples: tuple[TrajectorySample, ...] = ()
    arrived: bool = False
    failure: str | None = None


@dataclass(frozen=True)
class RecedingHorizonPlanner:
    """Plan a low-speed approach to a fixed or dynamically supplied waypoint."""

    aim_x: float | None = None
    aim_y: float | None = None
    limits: PlannerLimits = PlannerLimits()

    def __post_init__(self) -> None:
        if (self.aim_x is None) != (self.aim_y is None):
            raise ValueError("Both fixed waypoint coordinates must be supplied together.")
        if (self.aim_x is not None and self.aim_y is not None
                and (not math.isfinite(self.aim_x) or not math.isfinite(self.aim_y))):
            raise ValueError("The fixed waypoint must have finite coordinates.")

    def plan(
        self, vehicle: VehicleState, *, previous_curvature: float = 0.0,
        goal: tuple[float, float] | None = None, goal_speed: float = 0.0,
        horizon_steps: int = HORIZON_STEPS,
        within_bounds: Callable[[TrajectorySample], bool] | None = None,
    ) -> PlanResult:
        """Recompute a preview toward ``goal`` and approach it at ``goal_speed``."""
        c = self.limits
        if not 1 <= horizon_steps <= HORIZON_STEPS:
            return PlanResult(failure="invalid prediction horizon")
        if goal is None:
            if self.aim_x is None or self.aim_y is None:
                return PlanResult(failure="dynamic waypoint is required")
            aim_x, aim_y = self.aim_x, self.aim_y
        else:
            aim_x, aim_y = goal
        if not math.isfinite(aim_x) or not math.isfinite(aim_y):
            return PlanResult(failure="invalid waypoint")
        if not math.isfinite(goal_speed) or not 0.0 <= goal_speed <= c.max_speed:
            return PlanResult(failure="invalid goal speed")
        if (not all(math.isfinite(v) for v in (*vars(vehicle).values(), previous_curvature))
                or not math.isclose(math.hypot(vehicle.hx, vehicle.hy), 1.0, abs_tol=1e-3)):
            return PlanResult(failure="invalid measured vehicle state")

        speed = vehicle.forward_speed
        lateral = -vehicle.vx * vehicle.hy + vehicle.vy * vehicle.hx
        if not 0.0 <= speed <= c.max_speed + 1e-8:
            return PlanResult(
                failure=f"forward speed {speed:.2f} m/s outside [0, {c.max_speed:.2f}] m/s",
            )
        max_lateral_speed = recoverable_lateral_speed_limit(speed)
        if abs(lateral) > max_lateral_speed:
            return PlanResult(
                failure=(f"lateral speed {lateral:.2f} m/s exceeds "
                         f"{max_lateral_speed:.2f} m/s at {speed:.2f} m/s"),
            )
        if abs(previous_curvature) > c.max_curvature + 1e-8:
            return PlanResult(failure="previous curvature exceeds the configured limit")

        dx, dy = aim_x - vehicle.x, aim_y - vehicle.y
        distance = math.hypot(dx, dy)
        if distance <= c.goal_tolerance and speed <= c.stop_speed and goal_speed <= c.stop_speed:
            return PlanResult(arrived=True)
        if distance > c.goal_tolerance and dx * vehicle.hx + dy * vehicle.hy <= 0.0:
            return PlanResult(failure="waypoint is behind the car for this forward-only test")

        best_cost = math.inf
        best = ()
        for turn_gain, brake_fraction in product((0.8, 1.0, 1.2), (0.55, 0.75, 1.0)):
            candidate = self._rollout(
                vehicle, previous_curvature, turn_gain, brake_fraction, aim_x, aim_y, goal_speed,
                horizon_steps, within_bounds,
            )
            if candidate is not None and candidate[0] < best_cost:
                best_cost, best = candidate
        if not best:
            if within_bounds is not None:
                return PlanResult(failure="no rollout satisfies motion and road limits")
            return PlanResult(failure="no rollout satisfies the configured motion limits")
        return PlanResult(samples=best)

    def _rollout(
        self, vehicle: VehicleState, curvature: float, turn_gain: float, brake_fraction: float,
        aim_x: float, aim_y: float, goal_speed: float,
        horizon_steps: int, within_bounds: Callable[[TrajectorySample], bool] | None,
    ) -> tuple[float, tuple[TrajectorySample, ...]] | None:
        c, dt = self.limits, SAMPLE_PERIOD
        x, y, heading = vehicle.x, vehicle.y, vehicle.heading
        speed = min(vehicle.forward_speed, c.max_speed)
        curvature_step = c.max_curvature_rate * dt
        samples = []
        effort = 0.0

        for step in range(1, horizon_steps + 1):
            dx, dy = aim_x - x, aim_y - y
            distance = math.hypot(dx, dy)
            bearing = wrap_angle(math.atan2(dy, dx) - heading)
            approaching = distance > c.goal_tolerance * 0.5 and abs(bearing) < math.pi * 0.5

            # Respect both steering slew and the lateral acceleration limit at this speed.
            allowed_curvature = min(c.max_curvature, c.max_lateral_acceleration / max(speed ** 2, 1e-6))
            lower = max(-allowed_curvature, curvature - curvature_step)
            upper = min(allowed_curvature, curvature + curvature_step)
            if lower > upper:
                # The measured car may enter a replan already above the
                # curvature allowed at its current speed. Keep the steering
                # slew limit, but only allow it to unwind toward the envelope.
                if curvature > allowed_curvature:
                    lower = max(-c.max_curvature, curvature - curvature_step)
                    upper = min(c.max_curvature, curvature)
                elif curvature < -allowed_curvature:
                    lower = max(-c.max_curvature, curvature)
                    upper = min(c.max_curvature, curvature + curvature_step)
                if lower > upper:
                    return None
            requested = 2.0 * turn_gain * math.sin(bearing) / max(distance, 1.0) if approaching else 0.0
            next_curvature = clamp(requested, lower, upper)

            # Start braking early enough to stop close to the waypoint.
            remaining = max(0.0, distance - c.goal_tolerance * 0.5)
            stop_limit = math.sqrt(
                goal_speed ** 2 + 2.0 * c.max_deceleration * brake_fraction * remaining
            )
            turn_limit = math.sqrt(c.max_lateral_acceleration / max(abs(next_curvature), 1e-6))
            desired = min(c.max_speed, stop_limit, turn_limit) if approaching else goal_speed
            next_speed = clamp(desired, max(0.0, speed - c.max_deceleration * dt),
                               speed + c.max_acceleration * dt)

            # Integrate the constant-curvature arc using average speed for the tick.
            travel = 0.5 * (speed + next_speed) * dt
            rotation = travel * next_curvature
            chord_scale = 2.0 * math.sin(rotation * 0.5) / rotation if rotation else 1.0
            x += travel * chord_scale * math.cos(heading + rotation * 0.5)
            y += travel * chord_scale * math.sin(heading + rotation * 0.5)
            heading = wrap_angle(heading + rotation)
            effort += (next_curvature - curvature) ** 2 + 0.01 * (next_speed - speed) ** 2
            speed, curvature = next_speed, next_curvature
            sample = TrajectorySample(
                vehicle.time + step * dt, x, y, heading, curvature, speed,
            )
            if within_bounds is not None and not within_bounds(sample):
                return None
            samples.append(sample)

        distance = math.hypot(aim_x - x, aim_y - y)
        overshoot = max(
            0.0, (speed ** 2 - goal_speed ** 2) / (2.0 * c.max_deceleration) - distance,
        )
        return distance + 3.0 * overshoot + effort, tuple(samples)
