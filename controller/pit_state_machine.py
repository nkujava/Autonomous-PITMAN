"""Pursuit-and-PIT state machine for the Pursuer (police) vehicle.

States::

    CHASE --(within chase_distance, moving, and behind the Lead)--> LINE_UP
      ^                                                        |
      +----(more than chase_distance + chase_hysteresis away --+
            for chase_reenter_hold s, and at least chase_cooldown s
            since the last collision with Lead)

    LINE_UP --(speed/position matched)--> PIT --(predicted loss of control,
                                                 Lead spun, or timeout)--> RECOVER
       ^                                                                 |
       +-------------(Pursuer stable, Lead still driving)----------------+
                                                                         |
    STOP <-----------(Pursuer stable, Lead stopped)----------------------+

    Lead stopping after at least one PIT attempt also ends the trial from
    CHASE or LINE_UP: Lead only counts as pitted once its speed is ~0.

In CHASE the Pursuer is handed to BeamNG's built-in chase AI (the returned
Command has ``ai_chase=True`` and no driver inputs); every other state is our
own controller. The caller switches the AI on and off.

This module is pure Python and does not import BeamNGpy, so it can be unit
tested without the simulator. It uses simulator ground-truth state (position,
velocity, heading); it is not a perception system.

Conventions (BeamNG ``state`` sensor, same as Scenarios/att/drive_forward.py):

- World frame: x and y horizontal, z up. Distances in m, speeds in m/s,
  angles in rad, headings measured counter-clockwise from +x.
- ``dir`` is the vehicle's forward unit vector.
- Steering command: positive steers right, negative steers left.
- "Lead frame": longitudinal = along Lead's heading (positive ahead of Lead),
  lateral = toward Lead's right side (positive right).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from .control import Command, SpeedPI, clamp, wrap_angle
from .recovery import (
    DEFAULT_RECOVERY_CONTROLLER, RecoveryLane, get_recovery_controller, heading_hold_steering,
)
from .stanley import StanleyController, create_stanley_config

if TYPE_CHECKING:
    from .stanley import StanleyConfig


class State(Enum):
    CHASE = "chase"
    LINE_UP = "line_up"
    PIT = "pit"
    RECOVER = "recover"
    STOP = "stop"


@dataclass(frozen=True)
class VehicleState:
    """Planar vehicle state. ``hx, hy`` is the unit forward vector."""

    time: float
    x: float
    y: float
    vx: float
    vy: float
    hx: float
    hy: float

    @classmethod
    def from_beamng(cls, state: dict) -> "VehicleState":
        """Build from a polled BeamNGpy ``vehicle.state`` dictionary."""
        dx, dy = state["dir"][0], state["dir"][1]
        norm = math.hypot(dx, dy) or 1.0
        return cls(
            float(state["time"]),
            float(state["pos"][0]), float(state["pos"][1]),
            float(state["vel"][0]), float(state["vel"][1]),
            dx / norm, dy / norm,
        )

    @property
    def heading(self) -> float:
        return math.atan2(self.hy, self.hx)

    @property
    def forward_speed(self) -> float:
        return self.vx * self.hx + self.vy * self.hy

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def sideslip(self, min_speed: float = 3.0) -> float:
        """Body sideslip angle (rad, velocity left of heading positive); 0 when slow."""
        if self.speed < min_speed:
            return 0.0
        lateral = -self.vx * self.hy + self.vy * self.hx
        return math.atan2(lateral, abs(self.forward_speed))


@dataclass(frozen=True)
class Transition:
    time: float
    source: State
    target: State
    reason: str


@dataclass
class PitConfig:
    # Line-up geometry, in the Lead frame (Pursuer centre relative to Lead centre).
    side: int = 1                      # +1: Pursuer lines up on Lead's right, -1: left
    lineup_behind: float = 3.5         # m behind Lead's centre (front bumper near Lead's rear axle)
    lineup_lateral: float = 2.4        # m centre-to-centre side offset (~car width + gap)

    # Size-scaled geometry knobs used by for_vehicles() to derive lineup_behind,
    # lineup_lateral, pit_lateral and contact_lateral from the cars' bounding boxes.
    rear_axle_fraction: float = 0.3    # Lead's rear axle position behind its centre, x length
    lineup_gap: float = 0.3            # m side gap between the cars while lining up
    pit_depth: float = 1.5             # m the PIT aim point sits inside Lead's flank
    contact_margin: float = 0.2        # m beyond touching that still counts as contact
    # CHASE: BeamNG's built-in chase AI drives while far from the line-up point.
    chase_distance: float = 5.0        # m from the line-up point: hand over to LINE_UP
    chase_hysteresis: float = 10.0     # m extra before LINE_UP hands back to CHASE
    chase_reenter_hold: float = 1.0    # s LINE_UP must stay that far back before CHASE
    chase_handoff_min_speed: float = 6.0  # m/s before handing control from chase AI
    chase_speed_margin: float = 2.0    # m/s above Lead speed while BeamNG chase AI is active
    chase_aggression: float = 1.0      # BeamNG AI aggression, 0..1
    chase_cooldown: float = 5.0        # s after a collision with Lead before CHASE may be re-entered

    lineup_max_slip: float = math.radians(12)
    lineup_max_yaw_rate: float = math.radians(65)
    lineup_slip_hold_time: float = 0.15  # s predicted slip/yaw must persist before RECOVER
    lineup_stabilization_hard_lateral_speed: float = 5.0  # m/s minimum hard-abort threshold
    lineup_stabilization_max_steering: float = 0.18
    lineup_stabilization_max_brake: float = 0.25
    lineup_stabilization_exit_fraction: float = 0.8
    lineup_stabilization_hold_time: float = 0.15  # s below exit threshold before resuming LINE_UP
    lineup_stabilization_timeout: float = 1.0  # s outside planner bound before RECOVER
    lookahead: float = 8.0             # m pure-pursuit look-ahead along the offset line
    lineup_lookahead_time: float = 0.75  # s minimum preview time for high-speed LINE_UP steering
    max_closing_speed: float = 8.0     # m/s max speed difference while closing the gap
    gap_gain: float = 2              # (m/s) per m of longitudinal error
    lineup_speed_deadband: float = 0.25  # m/s
    lineup_target_prediction_time: float = 0.75  # s
    lineup_terminal_acceleration: float = 2.0  # m/s^2 near the final lineup point
    lineup_terminal_deceleration: float = 2.5  # m/s^2 near the final lineup point
    lineup_staging_clearance: float = 2.0  # m behind the Lead's footprint before moving alongside
    pit_contact_grace_time: float = 0.6  # s to establish PIT contact before yaw-only aborts
    lineup_controller: str = "pure_pursuit"  # "pure_pursuit", "stanley", or "mpc"
    # Stanley controller for LINE_UP
    stanley_cross_track_gain: float = 1.0    # cross-track error gain
    stanley_wheelbase: float = 2.8           # m, for curvature feedforward

    # PIT entry tolerances.
    speed_tolerance: float = 2.5             # m/s
    longitudinal_tolerance: float = 1.5      # m
    lateral_tolerance: float = 0.9           # m
    pit_entry_speed_tolerance: float = 0.5  # m/s; effective gate is also capped by speed_tolerance
    pit_entry_longitudinal_tolerance: float = 0.75  # m
    pit_entry_lateral_tolerance: float = 0.6  # m
    pit_entry_lateral_clearance: float = 0.05  # m beyond estimated footprint overlap
    heading_tolerance: float = math.radians(12)
    min_lead_speed: float = 4.0              # m/s; no PIT on a stationary car
    entry_hold_time: float = 0.2             # s the alignment must hold before PIT

    # PIT execution: steer into Lead's rear quarter and keep pushing, with a
    # throttle ramp, until Pursuer predicts its own loss of control.
    pit_lateral: float = 0.4           # m target lateral offset (deep inside Lead's flank)
    pit_lookahead: float = 3.0         # m shorter look-ahead -> firmer steer-in
    pit_max_steering: float = .9
    pit_throttle_start: float = 0.7    # throttle at PIT entry
    pit_throttle_ramp: float = 1.5     # throttle added per second in PIT (full in 0.2 s)
    pit_max_throttle: float = 1.0
    contact_lateral: float = 2.1       # m centre-to-centre lateral distance treated as contact
    contact_longitudinal: float = 4.5  # m overlap window for contact
    pit_timeout: float = 5.0           # s safety limit on the push

    # Pursuer loss-of-control prediction: each signal is extrapolated
    # prediction_horizon s ahead with its filtered rate of change.
    # Wide limits: keep pushing through the impact and bail out late.
    prediction_horizon: float = 0.2                  # s
    pit_max_yaw_rate: float = math.radians(80)       # rad/s (impact spikes reach ~70 deg/s)
    pit_max_slip: float = math.radians(12)           # rad body sideslip
    pit_max_heading_error: float = math.radians(35)  # rad from road heading
    min_slip_speed: float = 3.0                      # m/s; sideslip ignored below this
    rate_filter: float = 0.3                         # low-pass weight on new rate samples

    # Recover: brake and hold the road heading (Lead's heading at PIT entry).
    recover_brake: float = 0.35        # brake while the Pursuer is still yawing
    recover_min_time: float = 1.0
    recover_timeout: float = 8.0       # ignored while Lead is slow
    # RECOVER tracks Lead's speed. Below recover_lead_slow_speed it never
    # accelerates, brakes, and stays in RECOVER until Lead passes
    # recover_lead_resume_speed again (or stops: STOP).
    recover_lead_slow_speed: float = 4.47    # m/s (10 mph)
    recover_lead_resume_speed: float = 5.36  # m/s (12 mph)
    recover_slow_brake: float = 0.6          # brake while Lead is slow
    recover_max_throttle: float = 0.5        # throttle cap while matching Lead's speed
    recover_throttle_yaw_rate: float = math.radians(15)  # no throttle while yawing faster
    stable_yaw_rate: float = math.radians(8)
    stable_heading_error: float = math.radians(10)
    stable_hold_time: float = 0.5
    # RECOVER lane-keeping
    recover_cross_track_gain: float = 0.5      # cross-track error gain
    recover_boundary_threshold: float = 0.7    # fraction of half_width where boundary gain activates
    recover_boundary_gain: float = 0.3         # additional gain when near lane boundary
    recover_wheelbase: float = 2.8             # m, for curvature feedforward

    # Outcome check: did the PIT work? Lead counts as pitted only once it has
    # stopped (speed below lead_stopped_speed for lead_stopped_hold) after at
    # least one PIT attempt.
    spin_heading: float = math.radians(60)   # Lead heading change that ends the PIT push early
    lead_stopped_speed: float = 0.1          # m/s, "speed of 0" with physics noise
    lead_stopped_hold: float = 0.5           # s Lead must stay stopped

    # Stop.
    stop_speed: float = 0.5

    # Gains and limits.
    steer_gain: float = 1.2            # steering per rad of pure-pursuit angle
    max_steering: float = 0.5
    heading_gain: float = 1.5          # recover/stop: steering per rad heading error (P)
    yaw_rate_gain: float = 0.4         # recover/stop: steering per rad/s yaw rate (D)
    speed_kp: float = 0.25
    speed_ki: float = 0.05
    integral_limit: float = 0.25
    max_throttle: float = 1.0
    max_brake: float = 0.6

    # Dynamic road-aware side selection ("fixed" uses `side`; "auto" picks the open side).
    side_mode: str = "fixed"
    side_decision_window: float = 1.5     # s window for Lead road-offset & weave detection
    side_center_deadband: float = 0.4     # m around centerline before Lead counts as left/right
    side_weave_threshold: float = 0.8     # m excursion in window to classify Lead as weaving
    side_weave_wait_timeout: float = 2.5  # s max patience in staging before committing during weave
    side_commit_hold: float = 3.0         # s minimum commitment after locking a side
    side_switch_hysteresis: float = 0.75  # m extra clearance required to switch committed side
    side_blocked_hold: float = 0.6        # s out-of-corridor hold before switching a blocked side

    @classmethod
    def for_vehicles(
        cls, lead_length: float, lead_width: float,
        pursuer_length: float, pursuer_width: float, **overrides,
    ) -> "PitConfig":
        """Scale the line-up and contact geometry to the two vehicles' sizes (m).

        Approximation: Lead's rear axle sits ``rear_axle_fraction * length``
        behind its centre, and the Pursuer's front bumper is placed level with
        that axle. Any derived field given in ``overrides`` is used as-is.
        """
        knobs = cls(**overrides)   # overrides may change the geometry knobs
        half_widths = 0.5 * (lead_width + pursuer_width)
        geometry = dict(
            lineup_behind=knobs.rear_axle_fraction * lead_length + 0.5 * pursuer_length,
            lineup_lateral=half_widths + knobs.lineup_gap,
            contact_lateral=half_widths + knobs.contact_margin,
            pit_lateral=half_widths - knobs.pit_depth,
            contact_longitudinal=0.5 * (lead_length + pursuer_length),
        )
        geometry.update(overrides)
        return cls(**geometry)


class YawRateEstimator:
    """Finite-difference yaw rate from successive headings (rad/s, CCW positive)."""

    def __init__(self) -> None:
        self._last: tuple[float, float] | None = None
        self.rate = 0.0

    def update(self, vehicle: VehicleState) -> float:
        if self._last is not None:
            dt = vehicle.time - self._last[0]
            if dt > 1e-6:
                self.rate = wrap_angle(vehicle.heading - self._last[1]) / dt
        self._last = (vehicle.time, vehicle.heading)
        return self.rate


class StabilityPredictor:
    """Predicts yaw rate, sideslip and heading error ``horizon`` s ahead.

    Each signal is extrapolated linearly with a low-pass-filtered finite
    difference: x_pred = x + horizon * dx/dt.
    """

    def __init__(self, filter_weight: float = 0.5) -> None:
        self.weight = filter_weight
        self._last: tuple[float, float, float, float] | None = None
        self.values = (0.0, 0.0, 0.0)   # yaw rate, sideslip, heading error
        self.rates = [0.0, 0.0, 0.0]

    def reset_rates(self) -> None:
        self.rates = [0.0, 0.0, 0.0]

    def update(self, time: float, yaw_rate: float, slip: float, heading_error: float) -> None:
        values = (yaw_rate, slip, heading_error)
        if self._last is not None:
            dt = time - self._last[0]
            if dt > 1e-6:
                for i, (new, old) in enumerate(zip(values, self._last[1:])):
                    delta = wrap_angle(new - old) if i == 2 else (new - old)
                    sample = delta / dt
                    self.rates[i] += self.weight * (sample - self.rates[i])
        self._last = (time, *values)
        self.values = values

    def predict(self, horizon: float) -> tuple[float, float, float]:
        return tuple(v + horizon * r for v, r in zip(self.values, self.rates))


class PitStateMachine:
    """Call :meth:`update` once per control interval with both vehicle states."""

    def __init__(
        self, config: PitConfig | None = None, *,
        recovery_controller: str = DEFAULT_RECOVERY_CONTROLLER,
        recovery_lane: RecoveryLane | None = None,
        recovery_max_speed: float | None = None,
        vehicle_model: str | None = None,
    ) -> None:
        self.config = config or PitConfig()
        if self.config.side not in (-1, 1):
            raise ValueError("PitConfig.side must be +1 (right) or -1 (left).")
        if self.config.side_mode not in ("fixed", "auto"):
            raise ValueError("PitConfig.side_mode must be 'fixed' or 'auto'.")
        for name in (
            "side_decision_window", "side_weave_threshold",
            "side_weave_wait_timeout", "side_commit_hold", "side_blocked_hold",
        ):
            value = getattr(self.config, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite.")
        for name in ("side_center_deadband", "side_switch_hysteresis"):
            value = getattr(self.config, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if (not math.isfinite(self.config.lineup_stabilization_hard_lateral_speed)
                or self.config.lineup_stabilization_hard_lateral_speed <= 0.0):
            raise ValueError("lineup_stabilization_hard_lateral_speed must be positive and finite.")
        if not 0.0 <= self.config.lineup_stabilization_max_steering <= 1.0:
            raise ValueError("lineup_stabilization_max_steering must be in [0, 1].")
        if not 0.0 <= self.config.lineup_stabilization_max_brake <= 1.0:
            raise ValueError("lineup_stabilization_max_brake must be in [0, 1].")
        if not 0.0 < self.config.lineup_stabilization_exit_fraction < 1.0:
            raise ValueError("lineup_stabilization_exit_fraction must be in (0, 1).")
        if (not math.isfinite(self.config.lineup_stabilization_hold_time)
                or self.config.lineup_stabilization_hold_time < 0.0):
            raise ValueError("lineup_stabilization_hold_time must be finite and non-negative.")
        if (not math.isfinite(self.config.lineup_stabilization_timeout)
                or self.config.lineup_stabilization_timeout <= 0.0):
            raise ValueError("lineup_stabilization_timeout must be positive and finite.")
        if (not math.isfinite(self.config.speed_tolerance)
                or self.config.speed_tolerance < 0.0):
            raise ValueError("speed_tolerance must be finite and non-negative.")
        if (not math.isfinite(self.config.lineup_speed_deadband)
                or self.config.lineup_speed_deadband < 0.0):
            raise ValueError("lineup_speed_deadband must be finite and non-negative.")
        for name in (
            "lineup_target_prediction_time", "pit_entry_speed_tolerance",
            "pit_entry_longitudinal_tolerance", "pit_entry_lateral_tolerance",
            "lineup_terminal_acceleration", "lineup_terminal_deceleration",
        ):
            value = getattr(self.config, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite.")
        self.state = State.CHASE
        self.transitions: list[Transition] = []
        self.pit_attempts = 0
        self._pursuer_yaw = YawRateEstimator()
        self._stability = StabilityPredictor(self.config.rate_filter)
        self.contact_made = False     # set once contact is detected during a PIT
        self._entered = None         # time the current state was entered
        self._timer_start = None      # start of the current hold/contact timer
        self._road_heading = None     # nearest road tangent, or Lead heading when unavailable
        self._road_lane: RecoveryLane | None = recovery_lane
        self._lead_road_lane: RecoveryLane | None = recovery_lane
        self._active_side: int = self.config.side
        self._side_history: list[tuple[float, float]] = []
        self._side_commit_until: float | None = None
        self._weave_wait_since: float | None = None
        self._side_blocked_since: float | None = None
        self._lead_weaving: bool = False
        self._side_decision_reason: str = "fixed config"
        self._lead_stopped_since = None   # time Lead's speed last dropped to ~0
        self.last_collision_time = None   # last time the two cars' footprints overlapped
        self._lead_slow = False           # RECOVER: Lead below the slow-speed threshold
        self._far_since = None            # time LINE_UP first fell past the CHASE distance
        self._lineup_slip_since = None
        self._lineup_stabilizing = False
        self._lineup_stabilization_since = None
        self._lineup_stabilization_recovered_since = None
        self._lineup_stabilization_commanded = False
        self._lineup_staging = True
        self._lineup_speed = SpeedPI(self.config)
        self._stanley = StanleyController(create_stanley_config(self.config))
        self._recovery = get_recovery_controller(
            recovery_controller, lane=recovery_lane,
            recovery_max_speed=recovery_max_speed,
            vehicle_model=vehicle_model,
        )(self.config)

    # ------------------------------------------------------------------ helpers

    @property
    def done(self) -> bool:
        return self.state is State.STOP

    @property
    def active_side(self) -> int:
        """Selected PIT side (+1 right of Lead, -1 left of Lead)."""
        return self._active_side

    @property
    def lead_weaving(self) -> bool:
        """Whether Lead is actively weaving across the center of the road."""
        return self._lead_weaving

    @property
    def side_decision_reason(self) -> str:
        """Human-readable summary of the latest side selection."""
        return self._side_decision_reason

    @property
    def recovery_fallback_reason(self) -> str | None:
        """Return the selected recovery controller's latest fallback reason."""
        reason = getattr(self._recovery, "last_fallback_reason", None)
        return reason if isinstance(reason, str) else None

    def lead_frame(self, pursuer: VehicleState, lead: VehicleState) -> tuple[float, float]:
        """Pursuer position relative to Lead as (longitudinal, lateral)."""
        dx, dy = pursuer.x - lead.x, pursuer.y - lead.y
        longitudinal = dx * lead.hx + dy * lead.hy
        lateral = dx * lead.hy - dy * lead.hx   # right vector = (hy, -hx)
        return longitudinal, lateral

    def lineup_point(self, lead: VehicleState) -> tuple[float, float]:
        """Return the moving world-space point used as the line-up target."""
        c = self.config
        longitudinal = -c.lineup_behind
        lateral = self._active_side * c.lineup_lateral
        return (
            lead.x + lead.hx * longitudinal + lead.hy * lateral,
            lead.y + lead.hy * longitudinal - lead.hx * lateral,
        )

    def lineup_staging_point(self, lead: VehicleState) -> tuple[float, float]:
        """Return a point behind the Lead's footprint, offset to the selected side."""
        c = self.config
        longitudinal = -c.lineup_behind - c.contact_longitudinal - c.lineup_staging_clearance
        lateral = self._active_side * c.lineup_lateral
        return (
            lead.x + lead.hx * longitudinal + lead.hy * lateral,
            lead.y + lead.hy * longitudinal - lead.hx * lateral,
        )

    def lineup_goal(self, lead: VehicleState) -> tuple[float, float]:
        """Return the active staged or final LINE_UP waypoint."""
        return self.lineup_point(lead) if not self._lineup_staging else self.lineup_staging_point(lead)

    def lineup_planner_goal(
        self, pursuer: VehicleState, lead: VehicleState, *, min_lookahead: float = 8.0,
    ) -> tuple[float, float]:
        """Return a forward MPC waypoint on the safe side-offset line."""
        longitudinal, _ = self.lead_frame(pursuer, lead)
        target_longitudinal = -self.config.lineup_behind
        if self._lineup_staging:
            target_longitudinal -= (
                self.config.contact_longitudinal + self.config.lineup_staging_clearance
            )
            planner_longitudinal = max(target_longitudinal, longitudinal + min_lookahead)
        else:
            # Once the staging phase is complete, MPC owns the final approach:
            # accelerate/brake and align both to this exact moving goal.
            planner_longitudinal = target_longitudinal
        lateral = self._active_side * self.config.lineup_lateral
        t_pred = self.config.lineup_target_prediction_time
        if self._lead_weaving and self._lead_road_lane is not None:
            # Project along the road tangent during active weaves so Lead swerves
            # do not whip the MPC preview target laterally across the highway.
            rhx = math.cos(self._lead_road_lane.heading)
            rhy = math.sin(self._lead_road_lane.heading)
            lead_x = lead.x + rhx * lead.forward_speed * t_pred
            lead_y = lead.y + rhy * lead.forward_speed * t_pred
            hx, hy = rhx, rhy
        else:
            lead_x = lead.x + lead.vx * t_pred
            lead_y = lead.y + lead.vy * t_pred
            hx, hy = lead.hx, lead.hy
        return (
            lead_x + hx * planner_longitudinal + hy * lateral,
            lead_y + hy * planner_longitudinal - hx * lateral,
        )

    def lineup_lookahead(self, pursuer: VehicleState) -> float:
        """Scale LINE_UP fallback preview with speed while preserving its configured minimum."""
        return max(
            self.config.lookahead,
            pursuer.forward_speed * self.config.lineup_lookahead_time,
        )

    @property
    def lineup_phase(self) -> str:
        """Current approach phase: reach the safe rear-side point or match speed beside Lead."""
        return "rear-side staging" if self._lineup_staging else "speed matching"

    @property
    def lineup_stabilizing(self) -> bool:
        """Whether LINE_UP is currently using its lateral-stability-only fallback."""
        return self._lineup_stabilizing

    @property
    def lineup_stabilization_commanded(self) -> bool:
        """Whether this update produced a stability-only LINE_UP command."""
        return self._lineup_stabilization_commanded

    def lineup_distance(self, pursuer: VehicleState, lead: VehicleState) -> float:
        """Distance (m) from the Pursuer's centre to its line-up point beside Lead."""
        aim_x, aim_y = self.lineup_point(lead)
        return math.hypot(pursuer.x - aim_x, pursuer.y - aim_y)

    def _lineup_stage_reached(self, longitudinal: float, lateral: float) -> bool:
        c = self.config
        stage_longitudinal = -c.lineup_behind - c.contact_longitudinal - c.lineup_staging_clearance
        return (
            stage_longitudinal - c.longitudinal_tolerance
            <= longitudinal
            <= -c.lineup_behind + c.longitudinal_tolerance
            and abs(lateral - self._active_side * c.lineup_lateral) <= c.lateral_tolerance
            and self._active_side * lateral >= c.contact_lateral + c.pit_entry_lateral_clearance
        )

    def lineup_target_speed(self, pursuer: VehicleState, lead: VehicleState) -> float:
        """Taper closing speed with remaining distance, reaching Lead speed at the target."""
        longitudinal, _ = self.lead_frame(pursuer, lead)
        target_longitudinal = -self.config.lineup_behind

        if self._lineup_staging:
            target_longitudinal -= (
                self.config.contact_longitudinal + self.config.lineup_staging_clearance
            )

        gap_error = target_longitudinal - longitudinal
        closing_speed = clamp(
            self.config.gap_gain * gap_error,
            -self.config.max_closing_speed,
            self.config.max_closing_speed,
        )
        if not self._lineup_staging and gap_error > 0.0:
            stopping_allowance = math.sqrt(
                2.0 * self.config.lineup_terminal_deceleration * gap_error
            )
            closing_speed = min(closing_speed, stopping_allowance)
        return max(0.0, lead.forward_speed + closing_speed)

    def chase_allowed(self, now: float) -> bool:
        """False until chase_cooldown s have passed since the last collision with Lead."""
        return (self.last_collision_time is None
                or now - self.last_collision_time >= self.config.chase_cooldown)

    def in_contact(self, longitudinal: float, lateral: float) -> bool:
        """Footprint-overlap estimate of a collision (Lead-frame position of Pursuer)."""
        c = self.config
        return abs(lateral) <= c.contact_lateral and abs(longitudinal) <= c.contact_longitudinal

    def _go(self, target: State, now: float, reason: str) -> None:
        self.transitions.append(Transition(now, self.state, target, reason))
        self.state = target
        self._entered = now
        self._timer_start = None
        self._lineup_speed.reset()
        self._lineup_slip_since = None
        self._lineup_stabilizing = False
        self._lineup_stabilization_since = None
        self._lineup_stabilization_recovered_since = None
        self._lineup_staging = target is State.LINE_UP
        self._stability.reset_rates()
        if target is State.LINE_UP:
            self._side_commit_until = None
            self._weave_wait_since = None
            self._side_blocked_since = None
        if target is State.RECOVER:
            self._recovery.reset()

    def _side_clearance_margin(self, offset: float, half_width: float, side: int) -> float:
        """Signed clearance inside road edges when lining up on ``side``."""
        return half_width - abs(offset - side * self.config.lineup_lateral)

    def _weave_holding_staging(self, now: float) -> bool:
        if self.config.side_mode != "auto" or self._side_commit_until is not None:
            return False
        if self._lead_weaving:
            return (
                self._weave_wait_since is None
                or (now - self._weave_wait_since) < self.config.side_weave_wait_timeout
            )
        if not self._side_history:
            return False
        min_span = min(0.5, 0.5 * self.config.side_decision_window)
        return (self._side_history[-1][0] - self._side_history[0][0]) < min_span

    def _commit_side(
        self, new_side: int, now: float, reason: str, *, longitudinal: float,
    ) -> None:
        c = self.config
        previous = self._active_side
        self._active_side = new_side
        self._side_commit_until = now + c.side_commit_hold
        self._side_blocked_since = None
        self._side_decision_reason = reason
        if new_side == previous:
            return
        if (self.state is State.LINE_UP and not self._lineup_staging
                and longitudinal > -c.lineup_behind - c.contact_longitudinal - 0.5 * c.lineup_staging_clearance):
            # Drop back behind Lead's rear bumper before crossing to the opposite flank.
            self._lineup_staging = True
            self._timer_start = None
        if self.state is State.LINE_UP:
            label = "right" if new_side > 0 else "left"
            self.transitions.append(Transition(
                now, State.LINE_UP, State.LINE_UP, f"committed {label} flank ({reason})",
            ))

    def _update_side_selection(
        self, pursuer: VehicleState, lead: VehicleState, now: float,
        lead_road_lane: RecoveryLane | None, longitudinal: float,
    ) -> None:
        c = self.config
        if c.side_mode != "auto" or lead_road_lane is None:
            return
        if self.state not in (State.CHASE, State.LINE_UP):
            self._lead_weaving = False
            return

        lead_offset = lead_road_lane.cross_track_error(lead.x, lead.y)
        self._side_history.append((now, lead_offset))
        cutoff = now - c.side_decision_window
        self._side_history = [sample for sample in self._side_history if sample[0] >= cutoff]

        offsets = [offset for _, offset in self._side_history]
        mean_offset = sum(offsets) / len(offsets)
        min_offset, max_offset = min(offsets), max(offsets)
        excursion = max_offset - min_offset
        recent_start = next(
            (sample for sample in reversed(self._side_history[:-1]) if (now - sample[0]) >= 0.15),
            self._side_history[0],
        )
        dt_recent = now - recent_start[0]
        lateral_rate = (lead_offset - recent_start[1]) / dt_recent if dt_recent >= 0.1 else 0.0
        crossed_center = (
            min_offset <= -0.5 * c.side_center_deadband
            and max_offset >= 0.5 * c.side_center_deadband
        )
        self._lead_weaving = (
            excursion >= c.side_weave_threshold
            and (crossed_center or abs(mean_offset) <= c.side_center_deadband or abs(lateral_rate) >= 0.6)
        )

        margin_right = self._side_clearance_margin(mean_offset, lead_road_lane.half_width, 1)
        margin_left = self._side_clearance_margin(mean_offset, lead_road_lane.half_width, -1)
        if abs(margin_right - margin_left) <= 1e-6:
            preferred = self._active_side
        else:
            preferred = 1 if margin_right > margin_left else -1
        opposite = -self._active_side
        margin_cur = margin_right if self._active_side == 1 else margin_left
        margin_opp = margin_left if self._active_side == 1 else margin_right

        if self.state is State.CHASE:
            if not self._lead_weaving:
                if abs(mean_offset) > c.side_center_deadband or margin_opp >= margin_cur + 0.25:
                    self._active_side = preferred
                    self._side_decision_reason = (
                        f"lead {'left' if mean_offset > 0 else 'right'} of road ({mean_offset:+.2f} m)"
                    )
            elif margin_cur < 0.0 and margin_opp >= margin_cur + c.side_switch_hysteresis:
                self._active_side = opposite
                self._side_decision_reason = f"avoiding blocked flank during weave ({mean_offset:+.2f} m)"
            return

        # State.LINE_UP
        live_cur_blocked = (
            self._side_clearance_margin(lead_offset, lead_road_lane.half_width, self._active_side) < 0.0
            and margin_opp > margin_cur + 0.25
        )
        if live_cur_blocked:
            if self._side_blocked_since is None:
                self._side_blocked_since = now
        else:
            self._side_blocked_since = None

        if self._lineup_staging and self._side_commit_until is None:
            history_span = self._side_history[-1][0] - self._side_history[0][0]
            min_span = min(0.5, 0.5 * c.side_decision_window)
            if history_span < min_span:
                self._side_decision_reason = "observing lead road position in staging"
                return
            if self._lead_weaving:
                if self._weave_wait_since is None:
                    self._weave_wait_since = now
                settled = (
                    abs(mean_offset) > c.side_center_deadband
                    and abs(lateral_rate) < 0.5
                    and (now - self._weave_wait_since) >= 0.5
                )
                if settled or (now - self._weave_wait_since) >= c.side_weave_wait_timeout:
                    reason = (
                        f"lead settled ({mean_offset:+.2f} m)" if settled
                        else f"weave window elapsed ({mean_offset:+.2f} m, exc={excursion:.2f} m)"
                    )
                    self._weave_wait_since = None
                    self._commit_side(preferred, now, reason, longitudinal=longitudinal)
                else:
                    self._side_decision_reason = (
                        f"waiting in staging during weave (exc={excursion:.2f} m)"
                    )
                return

            self._weave_wait_since = None
            reason = (
                f"lead {'left' if mean_offset > 0 else 'right'} of road ({mean_offset:+.2f} m)"
                if abs(mean_offset) > c.side_center_deadband
                else f"centered lead, best margin ({mean_offset:+.2f} m)"
            )
            chosen = (
                preferred if (abs(mean_offset) > c.side_center_deadband
                              or margin_opp >= margin_cur + c.side_switch_hysteresis)
                else self._active_side
            )
            self._commit_side(chosen, now, reason, longitudinal=longitudinal)
            return

        if (self._side_blocked_since is not None
                and (now - self._side_blocked_since) >= c.side_blocked_hold):
            self._commit_side(
                opposite, now,
                f"flank blocked near road edge ({lead_offset:+.2f} m)",
                longitudinal=longitudinal,
            )
            return

        if ((self._side_commit_until is None or now >= self._side_commit_until)
                and not self._lead_weaving
                and abs(mean_offset) > c.side_center_deadband
                and preferred != self._active_side
                and margin_opp >= margin_cur + c.side_switch_hysteresis):
            self._commit_side(
                preferred, now,
                f"lead moved {'left' if mean_offset > 0 else 'right'} ({mean_offset:+.2f} m)",
                longitudinal=longitudinal,
            )

    def _lineup_stabilization_command(
        self, pursuer: VehicleState, lateral_speed: float,
    ) -> Command:
        c = self.config
        steering = clamp(
            0.08 * lateral_speed,
            -c.lineup_stabilization_max_steering,
            c.lineup_stabilization_max_steering,
        )
        brake = c.lineup_stabilization_max_brake if pursuer.forward_speed > 2.0 else 0.0
        return Command(steering=steering, throttle=0.0, brake=brake)

    def _update_lineup_stabilization(
        self, pursuer: VehicleState, lead: VehicleState, now: float,
        recoverable_limit: float,
    ) -> Command | None:
        c = self.config
        lateral_speed = -pursuer.vx * pursuer.hy + pursuer.vy * pursuer.hx
        hard_limit = max(
            c.lineup_stabilization_hard_lateral_speed,
            1.25 * recoverable_limit,
        )
        if abs(lateral_speed) > hard_limit:
            if self._road_heading is None:
                self._road_heading = lead.heading
            self._go(
                State.RECOVER, now,
                f"line-up lateral hard limit exceeded: lateral_speed={lateral_speed:+.2f} "
                f"m/s; hard_threshold={hard_limit:.2f} m/s; response=RECOVER",
            )
            return None

        if not self._lineup_stabilizing:
            if abs(lateral_speed) <= recoverable_limit:
                return None
            self._lineup_stabilizing = True
            self._lineup_stabilization_since = now
            self._lineup_stabilization_recovered_since = None
            self._lineup_speed.reset()
            self._lineup_slip_since = None
            self._timer_start = None
            command = self._lineup_stabilization_command(pursuer, lateral_speed)
            self.transitions.append(Transition(
                now, State.LINE_UP, State.LINE_UP,
                f"temporary stability-only response: lateral_speed={lateral_speed:+.2f} "
                f"m/s; recoverable_threshold={recoverable_limit:.2f} m/s; "
                f"response=steering {command.steering:+.2f}, throttle 0.00, "
                f"brake {command.brake:.2f}",
            ))
            return command

        stabilization_since = self._lineup_stabilization_since
        if stabilization_since is None:
            raise RuntimeError("LINE_UP stabilization timer is missing.")
        if abs(lateral_speed) <= recoverable_limit * c.lineup_stabilization_exit_fraction:
            if self._lineup_stabilization_recovered_since is None:
                self._lineup_stabilization_recovered_since = now
            elif (now - self._lineup_stabilization_recovered_since
                  >= c.lineup_stabilization_hold_time):
                command = self._lineup_stabilization_command(pursuer, lateral_speed)
                self._lineup_stabilizing = False
                self._lineup_stabilization_since = None
                self._lineup_stabilization_recovered_since = None
                self.transitions.append(Transition(
                    now, State.LINE_UP, State.LINE_UP,
                    f"stability-only response complete: lateral_speed={lateral_speed:+.2f} "
                    f"m/s; recoverable_threshold={recoverable_limit:.2f} m/s; "
                    "response=resume LINE_UP after this tick",
                ))
                return command
        else:
            self._lineup_stabilization_recovered_since = None

        if (abs(lateral_speed) > recoverable_limit
                and now - stabilization_since >= c.lineup_stabilization_timeout):
            if self._road_heading is None:
                self._road_heading = lead.heading
            self._go(
                State.RECOVER, now,
                f"line-up stabilization failed: lateral_speed={lateral_speed:+.2f} m/s "
                f"remains above recoverable_threshold={recoverable_limit:.2f} m/s after "
                f"{now - stabilization_since:.2f} s; response=RECOVER",
            )
            return None
        return self._lineup_stabilization_command(pursuer, lateral_speed)

    def _held(self, condition: bool, now: float, duration: float) -> bool:
        """True once ``condition`` has been continuously true for ``duration`` s."""
        if not condition:
            self._timer_start = None
            return False
        if self._timer_start is None:
            self._timer_start = now
        return now - self._timer_start >= duration

    def _track_offset_line(
        self, pursuer: VehicleState, lead: VehicleState, lateral: float,
        lookahead: float, max_steering: float, *,
        max_longitudinal: float | None = None,
    ) -> float:
        """Pure-pursuit steering toward a line parallel to Lead at ``lateral`` m."""
        longitudinal, _ = self.lead_frame(pursuer, lead)
        ahead = longitudinal + lookahead
        if (max_longitudinal is not None
                and max_longitudinal - longitudinal >= 4.0):
            ahead = min(ahead, max_longitudinal)
        aim_x = lead.x + lead.hx * ahead + lead.hy * lateral
        aim_y = lead.y + lead.hy * ahead - lead.hx * lateral
        to_x, to_y = aim_x - pursuer.x, aim_y - pursuer.y
        # Signed angle from Pursuer heading to the aim point, CCW (left) positive.
        angle = math.atan2(pursuer.hx * to_y - pursuer.hy * to_x,
                           pursuer.hx * to_x + pursuer.hy * to_y)
        return clamp(-self.config.steer_gain * angle, -max_steering, max_steering)

    def loss_of_control_warnings(self) -> list[str]:
        """Pursuer signals predicted to exceed their PIT limits within the horizon."""
        c = self.config
        yaw_rate, slip, heading = self._stability.predict(c.prediction_horizon)
        checks = (("yaw rate", yaw_rate, c.pit_max_yaw_rate, " deg/s"),
                  ("sideslip", slip, c.pit_max_slip, " deg"),
                  ("heading", heading, c.pit_max_heading_error, " deg"))
        return [f"{name} {math.degrees(value):+.0f}{unit}"
                for name, value, limit, unit in checks if abs(value) > limit]

    def lineup_loss_of_control_warnings(self) -> list[str]:
        """Predicted slip/yaw violations for the MPC's LINE_UP operating envelope."""
        c = self.config
        yaw_rate, slip, _ = self._stability.predict(c.prediction_horizon)
        checks = (("yaw rate", yaw_rate, c.lineup_max_yaw_rate, " deg/s"),
                  ("sideslip", slip, c.lineup_max_slip, " deg"))
        return [f"{name} {math.degrees(value):+.0f}{unit}"
                for name, value, limit, unit in checks if abs(value) > limit]

    def lead_pitted(self, now: float) -> bool:
        """Lead has been stopped for lead_stopped_hold s after at least one PIT attempt."""
        return (self.pit_attempts > 0 and self._lead_stopped_since is not None
                and now - self._lead_stopped_since >= self.config.lead_stopped_hold)

    def _track_lead_stopped(self, lead: VehicleState, now: float) -> None:
        if lead.speed >= self.config.lead_stopped_speed:
            self._lead_stopped_since = None
        elif self._lead_stopped_since is None:
            self._lead_stopped_since = now

    # ------------------------------------------------------------------- update

    def update(
        self, pursuer: VehicleState, lead: VehicleState, *,
        road_lane: RecoveryLane | None = None,
        lead_road_lane: RecoveryLane | None = None,
        lineup_lateral_speed_limit: float | None = None,
    ) -> Command:
        c = self.config
        now = pursuer.time
        self._lineup_stabilization_commanded = False
        if road_lane is not None:
            self._road_lane = road_lane
            self._road_heading = road_lane.heading
        active_lead_lane = lead_road_lane if lead_road_lane is not None else road_lane
        if active_lead_lane is not None:
            self._lead_road_lane = active_lead_lane
        if self._entered is None:
            self._entered = now
        pursuer_yaw = self._pursuer_yaw.update(pursuer)
        reference = lead.heading if self._road_heading is None else self._road_heading
        self._stability.update(
            now, pursuer_yaw, pursuer.sideslip(c.min_slip_speed),
            wrap_angle(pursuer.heading - reference),
        )
        longitudinal, lateral = self.lead_frame(pursuer, lead)
        in_state = now - self._entered
        self._track_lead_stopped(lead, now)
        self._update_side_selection(
            pursuer, lead, now,
            active_lead_lane if active_lead_lane is not None else self._lead_road_lane,
            longitudinal,
        )
        if self.in_contact(longitudinal, lateral):
            self.last_collision_time = now
        if self.state in (State.CHASE, State.LINE_UP) and self.lead_pitted(now):
            self._go(State.STOP, now, "Lead stopped")

        if self.state is State.CHASE:
            distance = self.lineup_distance(pursuer, lead)
            staging_longitudinal = -(
                c.lineup_behind + c.contact_longitudinal + c.lineup_staging_clearance
            )
            handoff_ready = (
                pursuer.forward_speed >= c.chase_handoff_min_speed
                and lead.forward_speed >= c.min_lead_speed
                and longitudinal <= staging_longitudinal
            )
            if distance > c.chase_distance or not handoff_ready:
                return Command(ai_chase=True)
            self._go(State.LINE_UP, now, f"{distance:.1f} m from line-up point; approach geometry ready")

        if self.state is State.LINE_UP and lineup_lateral_speed_limit is not None:
            stabilization_command = self._update_lineup_stabilization(
                pursuer, lead, now, lineup_lateral_speed_limit,
            )
            if self.state is State.RECOVER:
                pass
            elif stabilization_command is not None:
                slip_or_yaw = self.lineup_loss_of_control_warnings()
                if slip_or_yaw:
                    if self._lineup_slip_since is None:
                        self._lineup_slip_since = now
                    if now - self._lineup_slip_since >= c.lineup_slip_hold_time:
                        if self._road_heading is None:
                            self._road_heading = lead.heading
                        self._go(
                            State.RECOVER, now,
                            f"line-up loss of control: {', '.join(slip_or_yaw)}",
                        )
                        in_state = 0.0
                else:
                    self._lineup_slip_since = None
                if self.state is State.LINE_UP:
                    self._lineup_stabilization_commanded = True
                    return stabilization_command

        if self.state is State.LINE_UP:
            if (self._lineup_staging and not self._weave_holding_staging(now)
                    and self._lineup_stage_reached(longitudinal, lateral)):
                self._lineup_staging = False
            goal_x, goal_y = self.lineup_goal(lead)
            distance = math.hypot(pursuer.x - goal_x, pursuer.y - goal_y)
            slip_or_yaw = self.lineup_loss_of_control_warnings()
            if slip_or_yaw:
                if self._lineup_slip_since is None:
                    self._lineup_slip_since = now
            else:
                self._lineup_slip_since = None
            if (self._lineup_slip_since is not None
                    and now - self._lineup_slip_since >= c.lineup_slip_hold_time):
                if self._road_heading is None:
                    self._road_heading = lead.heading
                reason = ", ".join(slip_or_yaw)
                self._go(State.RECOVER, now, f"line-up loss of control: {reason}")
                in_state = 0.0
            else:
                if self._lineup_staging:
                    # The final lineup point is intentionally farther away
                    # than the active staging waypoint. Do not hand control
                    # back to CHASE before the staged approach is complete.
                    self._far_since = None
                elif distance <= c.chase_distance + c.chase_hysteresis:
                    self._far_since = None
                elif self._far_since is None:
                    self._far_since = now
                if (self._far_since is not None and self.chase_allowed(now)
                        and now - self._far_since >= c.chase_reenter_hold):
                    self._far_since = None
                    self._go(State.CHASE, now, f"{distance:.1f} m from line-up point")
                    return Command(ai_chase=True)
                speed_error = pursuer.forward_speed - lead.forward_speed
                road_corridor_safe = True
                if self._road_lane is not None:
                    road_offset = self._road_lane.cross_track_error(pursuer.x, pursuer.y)
                    lateral_speed = (
                        -pursuer.vx * math.sin(self._road_lane.heading)
                        + pursuer.vy * math.cos(self._road_lane.heading)
                    )
                    horizon = min(0.75, c.lineup_lookahead_time)
                    projected_offset = (
                        road_offset + lateral_speed * horizon
                        + 0.5 * pursuer.forward_speed * pursuer_yaw * horizon**2
                    )
                    road_corridor_safe = (
                        abs(road_offset) <= self._road_lane.half_width
                        and abs(projected_offset) <= self._road_lane.half_width
                    )
                aligned = (
                    lead.forward_speed >= c.min_lead_speed
                    and abs(speed_error) <= min(
                        c.pit_entry_speed_tolerance, c.speed_tolerance,
                    )
                    and abs(longitudinal + c.lineup_behind)
                    <= c.pit_entry_longitudinal_tolerance
                    and abs(lateral - self._active_side * c.lineup_lateral)
                    <= c.pit_entry_lateral_tolerance
                    and self._active_side * lateral >= c.contact_lateral + c.pit_entry_lateral_clearance
                    and not self.in_contact(longitudinal, lateral)
                    and abs(wrap_angle(pursuer.heading - lead.heading)) <= c.heading_tolerance
                    and road_corridor_safe
                )
                if self._held(aligned, now, c.entry_hold_time):
                    if self._road_heading is None:
                        self._road_heading = lead.heading
                    self.pit_attempts += 1
                    self.contact_made = False
                    self._go(State.PIT, now, f"aligned (attempt {self.pit_attempts})")
                    in_state = 0.0
                else:
                    target_speed = self.lineup_target_speed(pursuer, lead)
                    speed_error = target_speed - pursuer.forward_speed
                    if abs(speed_error) <= c.lineup_speed_deadband:
                        self._lineup_speed.reset()
                        throttle, brake = 0.0, 0.0
                    else:
                        throttle, brake = self._lineup_speed.command(
                            pursuer.forward_speed, target_speed,
                        )
                    if c.lineup_controller == "stanley":
                        steering = self._stanley.command(
                            pursuer, lead, self._active_side * c.lineup_lateral, c.max_steering,
                        )
                    else:
                        steering = self._track_offset_line(
                            pursuer, lead, self._active_side * c.lineup_lateral,
                            self.lineup_lookahead(pursuer), c.max_steering,
                            max_longitudinal=(
                                -c.lineup_behind - c.contact_longitudinal - c.lineup_staging_clearance
                                if self._lineup_staging else -c.lineup_behind
                            ),
                        )
                    return Command(steering, throttle, brake)

        if self.state is State.PIT:
            if self.in_contact(longitudinal, lateral):
                self.contact_made = True
            tag = "after contact" if self.contact_made else "no contact"
            warnings = self.loss_of_control_warnings()
            if warnings and not self.contact_made and in_state < c.pit_contact_grace_time:
                predicted_yaw, _, _ = self._stability.predict(c.prediction_horizon)
                hard_yaw_limit = max(
                    1.5 * c.pit_max_yaw_rate,
                    c.pit_max_yaw_rate + math.radians(25.0),
                )
                if abs(predicted_yaw) < hard_yaw_limit:
                    warnings = [warning for warning in warnings
                                if not warning.startswith("yaw rate")]
            if warnings:
                self._go(State.RECOVER, now,
                         f"predicted loss of control: {', '.join(warnings)} ({tag})")
            elif abs(wrap_angle(lead.heading - self._road_heading)) > c.spin_heading:
                self._go(State.RECOVER, now, f"Lead spun out ({tag})")
            elif in_state >= c.pit_timeout:
                self._go(State.RECOVER, now, f"PIT timeout ({tag})")
            else:
                throttle = min(c.pit_max_throttle,
                               c.pit_throttle_start + c.pit_throttle_ramp * in_state)
                steering = self._track_offset_line(
                    pursuer, lead, self._active_side * c.pit_lateral, c.pit_lookahead, c.pit_max_steering
                )
                return Command(steering, throttle, 0.0)

        if self.state is State.RECOVER:
            reference = self._road_lane.heading if self._road_lane is not None else self._road_heading
            heading_error = wrap_angle(pursuer.heading - reference)
            stable = (abs(pursuer_yaw) <= c.stable_yaw_rate
                      and abs(heading_error) <= c.stable_heading_error)
            settled = in_state >= c.recover_min_time and self._held(
                stable, now, c.stable_hold_time
            )
            # Lead slow/moving, with hysteresis so it doesn't flicker at the threshold.
            if self._lead_slow:
                self._lead_slow = lead.speed < c.recover_lead_resume_speed
            else:
                self._lead_slow = lead.speed < c.recover_lead_slow_speed

            if settled and self.lead_pitted(now):
                self._go(State.STOP, now, "stable; Lead stopped")
            elif settled and not self._lead_slow:
                self._go(State.LINE_UP, now, "stable; Lead still driving")
                # Coast for this tick; LINE_UP speed control starts next update.
                return Command(self._track_offset_line(
                    pursuer, lead, self._active_side * c.lineup_lateral,
                    self.lineup_lookahead(pursuer), c.max_steering,
                    max_longitudinal=(
                        -c.lineup_behind - c.contact_longitudinal - c.lineup_staging_clearance
                    ),
                ))
            elif in_state >= c.recover_timeout and not settled:
                self._go(State.STOP, now, "recovery timeout before stability; controlled stop")
            else:
                return self._recovery.command(
                    pursuer, lead, road_heading=reference, yaw_rate=pursuer_yaw,
                    lead_slow=self._lead_slow, lane=self._road_lane,
                )

        # State.STOP
        parked = pursuer.speed < c.stop_speed
        # If sliding sideways with zero forward speed, apply full brake but no parking brake
        lateral_speed = -pursuer.vx * math.sin(pursuer.heading) + pursuer.vy * math.cos(pursuer.heading)
        sliding_sideways = abs(pursuer.forward_speed) < 1e-3 and abs(lateral_speed) > 1e-3
        if sliding_sideways:
            return Command(
                heading_hold_steering(
                    wrap_angle(pursuer.heading - (self._road_lane.heading if self._road_lane is not None else self._road_heading)),
                    pursuer_yaw, c
                ),
                0.0,
                1.0,
                0.0,
            )
        return Command(
            0.0 if parked else heading_hold_steering(
                wrap_angle(pursuer.heading - (self._road_lane.heading if self._road_lane is not None else self._road_heading)),
                pursuer_yaw, c
            ),
            0.0,
            1.0,
            1.0 if parked else 0.0,
        )
