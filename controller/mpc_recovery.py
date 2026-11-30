"""Linear MPC for path tracking and post-disturbance stabilization."""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import Enum
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import osqp
from scipy import sparse

from .control import Command, clamp, wrap_angle
from .recovery import RecoveryLane

if TYPE_CHECKING:
    from .pit_state_machine import PitConfig, VehicleState
    from .planner import TrajectorySample


CONTROL_PERIOD = 0.05  # s
HORIZON = 20
MODEL_SPEED = 12.0  # m/s, nominal linearization speed
MIN_MODEL_SPEED, MAX_MODEL_SPEED = 6.0, 30.0
HIGH_SPEED_MODEL_MIN = 18.0
MAX_MODEL_SLIP = math.radians(20.0)
MAX_MODEL_HEADING_ERROR = math.radians(35.0)
MAX_MODEL_YAW_RATE = math.radians(65.0)
THROTTLE_SLIP_LIMIT = math.radians(4.0)
MAX_STEERING_STEP = 0.10  # normalized input per tick
SMOOTH_SPEED_DEADBAND = 0.25  # m/s
SMOOTH_THROTTLE_CAP = 0.18
MAX_RECOVERY_THROTTLE = 0.5
MAX_PATH_TRACKING_THROTTLE = 0.7
MAX_MPC_BRAKE = 0.30
THROTTLE_GAIN, BRAKE_GAIN = 3.0, 6.0  # estimated m/s² per unit input
SOLVER_TIME_LIMIT = 0.040  # s
SOLVED = osqp.constant("OSQP_SOLVED")


class MPCMode(str, Enum):
    PATH_TRACKING = "path_tracking"
    RECOVERY = "recovery"


def _prediction_model(model_speed: float = MODEL_SPEED) -> tuple[np.ndarray, np.ndarray]:
    """Euler-discretize steering and acceleration response at ``model_speed``."""
    # State: lane offset, heading error, lateral speed, yaw rate, speed error.
    dynamics = np.array([
        [0.0, model_speed, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, -3.2, -1.5, 0.0],
        [0.0, 0.0, 0.25, -4.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    # Prototype gains. Positive BeamNG steering turns right, opposite positive yaw.
    inputs = np.array([[0.0, 0.0], [0.0, 0.0], [-1.2, 0.0], [-2.2, 0.0], [0.0, 1.0]])
    a = np.eye(5) + CONTROL_PERIOD * dynamics
    b = CONTROL_PERIOD * inputs
    if model_speed >= HIGH_SPEED_MODEL_MIN:
        # Provisional ETK 800 fit from single-car BeamNG telemetry around 18-21 m/s.
        a[2, 2], a[2, 3] = 0.8141, -0.6796
        a[3, 2], a[3, 3] = 0.1031, 0.9618
        b[2, 0], b[3, 0] = -0.1064, -0.3118
    return a, b


def _smooth_prediction_model(model_speed: float = MODEL_SPEED) -> tuple[np.ndarray, np.ndarray]:
    """Use the previous steering input to model lag observed in the ETK at 9–11 m/s."""
    a, b = np.zeros((6, 6)), np.zeros((6, 2))
    a[:2, :5] = _prediction_model(model_speed)[0][:2]
    # Lateral velocity and yaw use a discrete fit from the single-car runs.
    a[2, [2, 3, 5]], b[2, 0] = (0.83, -0.19, -0.31), -0.07
    a[3, [2, 3, 5]], b[3, 0] = (0.61, 0.37, -0.125), -0.04
    a[4, 4], b[4, 1] = 1.0, CONTROL_PERIOD
    b[5, 0] = 1.0
    return a, b


class MPCRecoveryController:
    """Use one QP for a planned path or a straight stabilization reference."""

    def __init__(
        self, config: PitConfig, *, lane: RecoveryLane | None = None,
        smooth_recovery: bool = False,
    ) -> None:
        self.config = config
        self._configured_lane = lane
        self._smooth_recovery = smooth_recovery
        self._model_speed = MODEL_SPEED
        self._max_steering = clamp(config.max_steering, 0.0, 1.0)
        self._min_accel = -BRAKE_GAIN * clamp(
            min(config.max_brake, MAX_MPC_BRAKE), 0.0, MAX_MPC_BRAKE,
        )
        self._max_recovery_accel = THROTTLE_GAIN * clamp(
            min(config.max_throttle, config.recover_max_throttle, MAX_RECOVERY_THROTTLE),
            0.0, MAX_RECOVERY_THROTTLE,
        )
        self._max_path_accel = THROTTLE_GAIN * clamp(
            min(config.max_throttle, MAX_PATH_TRACKING_THROTTLE),
            0.0, MAX_PATH_TRACKING_THROTTLE,
        )
        self._build_problem()
        self.reset()

    def reset(self, *, previous_steering: float = 0.0) -> None:
        """Clear the local reference and solver history between recoveries."""
        self._lane = self._configured_lane
        self._previous = np.array([clamp(previous_steering, -self._max_steering, self._max_steering), 0.0])
        self.last_fallback_reason: str | None = None
        self._entry_speed: float | None = None
        self._stable_since: float | None = None
        self._solver.warm_start(x=np.zeros(3 * HORIZON), y=np.zeros(6 * HORIZON))

    def _build_problem(self) -> None:
        """Precompute the quadratic program and its fixed constraint matrices."""
        a, b = (
            _smooth_prediction_model(self._model_speed) if self._smooth_recovery
            else _prediction_model(self._model_speed)
        )
        states = len(a)
        state_map = np.empty((HORIZON * states, states))
        input_map = np.zeros((HORIZON * states, HORIZON * 2))
        free, forced = np.eye(states), np.zeros((states, HORIZON * 2))
        for step in range(HORIZON):
            free, forced = a @ free, a @ forced
            forced[:, 2 * step:2 * step + 2] = b
            state_map[states * step:states * (step + 1)] = free
            input_map[states * step:states * (step + 1)] = forced

        # Cost: predicted state error, input effort, input changes, and lane slack.
        n_inputs = 2 * HORIZON
        if self._smooth_recovery:
            # Allow a gradual return to the reference and suppress countersteer reversals.
            state_weights = np.tile([14.0, 60.0, 12.0, 28.0, 0.5, 0.0], HORIZON)
            input_cost = np.diag(np.tile([3.0, 0.50], HORIZON))
            delta_weights = np.tile([7.0, 0.40], HORIZON)
        else:
            state_weights = np.tile([5.0, 12.0, 15.0, 25.0, 0.5], HORIZON)
            input_cost = np.diag(np.tile([0.75, 0.35], HORIZON))
            delta_weights = np.tile([1.5, 0.25], HORIZON)
        delta = np.eye(n_inputs) - np.eye(n_inputs, k=-2)
        weighted_input_map = input_map.T * state_weights
        self._reference_cost = -2.0 * weighted_input_map
        self._state_cost = 2.0 * weighted_input_map @ state_map
        self._previous_cost = -2.0 * delta.T[:, :2] * delta_weights[:2]
        control_cost = (
            weighted_input_map @ input_map + input_cost + (delta.T * delta_weights) @ delta
        )
        hessian = sparse.block_diag(
            (np.triu(2.0 * control_cost), 80.0 * sparse.eye(HORIZON)), format="csc"
        )

        # Bounds: input magnitudes, nonnegative slack, steering slew, and soft lane edges.
        lane_input = input_map[::states]
        self._lane_state = state_map[::states]
        slack = -np.eye(HORIZON)
        constraints = sparse.vstack((
            sparse.eye(3 * HORIZON),
            sparse.csc_matrix(np.hstack((delta[::2], np.zeros_like(slack)))),
            sparse.csc_matrix(np.hstack((lane_input, slack))),
            sparse.csc_matrix(np.hstack((-lane_input, slack))),
        ), format="csc")
        self._solver = osqp.OSQP()
        self._solver.setup(
            P=hessian, q=np.zeros(3 * HORIZON), A=constraints,
            l=np.full(6 * HORIZON, -np.inf), u=np.full(6 * HORIZON, np.inf),
            verbose=False, time_limit=SOLVER_TIME_LIMIT, eps_abs=1e-4, eps_rel=1e-4,
        )

    def _update_model_speed(self, speed: float) -> None:
        """Relinearize the QP in 2 m/s increments across its supported speed range."""
        model_speed = clamp(round(speed / 2.0) * 2.0, MIN_MODEL_SPEED, MAX_MODEL_SPEED)
        if model_speed == self._model_speed:
            return
        self._model_speed = model_speed
        self._build_problem()
        self._solver.warm_start(x=np.zeros(3 * HORIZON), y=np.zeros(6 * HORIZON))

    def _solve(
        self, state: np.ndarray, half_width: float, max_accel: float,
        reference: np.ndarray | None,
    ) -> np.ndarray | None:
        """Update measured-state terms and return the first feasible command."""
        q_inputs = self._state_cost @ state + self._previous_cost @ self._previous
        if reference is not None:
            q_inputs += self._reference_cost @ reference.ravel()
        q = np.concatenate((q_inputs, np.zeros(HORIZON)))
        drift = self._lane_state @ state
        steer_change = np.zeros(HORIZON)
        steer_change[0] = self._previous[0]
        lower = np.concatenate((
            np.tile([-self._max_steering, self._min_accel], HORIZON),
            np.zeros(HORIZON), steer_change - MAX_STEERING_STEP,
            np.full(2 * HORIZON, -np.inf),
        ))
        upper = np.concatenate((
            np.tile([self._max_steering, max_accel], HORIZON),
            np.full(HORIZON, np.inf), steer_change + MAX_STEERING_STEP,
            half_width - drift, half_width + drift,
        ))
        started = perf_counter()
        self._solver.update(q=q, l=lower, u=upper)
        result = self._solver.solve(raise_error=False)
        if (result.info.status_val != SOLVED or result.x is None
                or perf_counter() - started >= SOLVER_TIME_LIMIT
                or not np.all(np.isfinite(result.x[:2]))):
            return None
        return result.x[:2]

    def _steering(self, requested: float) -> float:
        lo = max(-self._max_steering, self._previous[0] - MAX_STEERING_STEP)
        hi = min(self._max_steering, self._previous[0] + MAX_STEERING_STEP)
        return clamp(requested, lo, hi)

    def _fallback(self, lead_slow: bool, reason: str) -> Command:
        """Return steering toward neutral while braking without throttle."""
        self.last_fallback_reason = reason
        self._stable_since = None
        c = self.config
        requested_brake = c.recover_slow_brake if lead_slow else c.recover_brake
        brake = clamp(requested_brake, 0.0, clamp(c.max_brake, 0.0, 1.0))
        steering = self._steering(0.0)
        self._previous[:] = steering, -BRAKE_GAIN * brake
        return Command(steering=steering, brake=brake)

    def _smooth_acceleration_limit(self, now: float, stable: bool) -> float:
        """Coast during correction and reintroduce capped throttle after a stable hold."""
        if not stable or not math.isfinite(now):
            self._stable_since = None
            return 0.0
        if self._stable_since is None or now < self._stable_since:
            self._stable_since = now
        available = min(self._max_recovery_accel, THROTTLE_GAIN * SMOOTH_THROTTLE_CAP)
        ramp = (now - self._stable_since - self.config.stable_hold_time) / 0.5
        return available * clamp(ramp, 0.0, 1.0)

    @staticmethod
    def _path_reference(
        path: Sequence[TrajectorySample] | None, lane: RecoveryLane,
        now: float, target_speed: float,
    ) -> np.ndarray | None:
        """Project the next 20 fresh samples into the fixed prediction frame."""
        if path is None or len(path) < HORIZON or not math.isfinite(now):
            return None
        reference = []
        for i, sample in enumerate(path[:HORIZON], 1):
            if (not all(math.isfinite(v) for v in (sample.time, sample.x, sample.y,
                                                   sample.heading, sample.curvature,
                                                   sample.target_speed))
                    or abs(sample.time - (now + i * CONTROL_PERIOD)) > 0.01
                    or not 0.0 <= sample.target_speed <= MAX_MODEL_SPEED):
                return None
            lateral = lane.cross_track_error(sample.x, sample.y)
            heading = wrap_angle(sample.heading - lane.heading)
            yaw = sample.curvature * sample.target_speed
            if (not math.isfinite(lateral) or abs(lateral) > lane.half_width
                    or abs(heading) > MAX_MODEL_HEADING_ERROR
                    or abs(yaw) > MAX_MODEL_YAW_RATE):
                return None
            reference.append((lateral, heading, 0.0, yaw, sample.target_speed - target_speed))
        return np.array(reference)

    def command(
        self, pursuer: VehicleState, lead: VehicleState, *,
        road_heading: float, yaw_rate: float, lead_slow: bool,
        mode: MPCMode = MPCMode.RECOVERY,
        path: Sequence[TrajectorySample] | None = None,
        lane: RecoveryLane | None = None,
    ) -> Command:
        """Track a time-aligned path or stabilize independently of that path."""
        speed = pursuer.forward_speed
        lateral_speed = -pursuer.vx * pursuer.hy + pursuer.vy * pursuer.hx
        lead_speed = lead.forward_speed
        if not all(math.isfinite(v) for v in (
            pursuer.x, pursuer.y, speed, lateral_speed, yaw_rate, pursuer.heading,
            road_heading, lead_speed,
        )):
            return self._fallback(lead_slow, "invalid vehicle state")
        if mode not in (MPCMode.RECOVERY, MPCMode.PATH_TRACKING):
            return self._fallback(lead_slow, "unknown MPC mode")
        smooth = self._smooth_recovery
        if smooth and mode != MPCMode.RECOVERY:
            return self._fallback(lead_slow, "single-car smooth profile requires recovery mode")
        if mode == MPCMode.RECOVERY and lane is not None:
            self._lane = lane
        if self._lane is None:
            # An entry-pose reference supports stabilization without surveyed lane data.
            self._lane = RecoveryLane(pursuer.x, pursuer.y, road_heading, half_width=1.5)
        lane = self._lane
        if mode == MPCMode.PATH_TRACKING and not lead_slow:
            lane = RecoveryLane(
                pursuer.x, pursuer.y, pursuer.heading, half_width=lane.half_width,
            )
        cross_track = lane.cross_track_error(pursuer.x, pursuer.y)
        heading_error = wrap_angle(pursuer.heading - lane.heading)
        sideslip = math.atan2(lateral_speed, speed)
        c = self.config
        if mode == MPCMode.RECOVERY:
            target_speed = (0.0 if lead_slow else
                            clamp(lead_speed, MIN_MODEL_SPEED, MAX_MODEL_SPEED))
        else:
            target_speed = clamp(lead_speed, 0.0, MAX_MODEL_SPEED)
            if (path is not None and len(path) > 0
                    and math.isfinite(path[0].target_speed)):
                target_speed = clamp(path[0].target_speed, 0.0, MAX_MODEL_SPEED)

        model_violations = (
            abs(sideslip) > MAX_MODEL_SLIP or abs(yaw_rate) > MAX_MODEL_YAW_RATE
            or abs(heading_error) > MAX_MODEL_HEADING_ERROR
        )
        if model_violations:
            reason = (
                "outside the MPC model envelope "
                f"(sideslip={math.degrees(sideslip):+.1f} deg, "
                f"yaw_rate={math.degrees(yaw_rate):+.1f} deg/s, "
                f"heading_error={math.degrees(heading_error):+.1f} deg)"
            )
            if mode == MPCMode.RECOVERY and not smooth and not lead_slow and 0.0 <= speed < MIN_MODEL_SPEED:
                self._previous[:] = self._steering(0.0), 0.0
                self.last_fallback_reason = f"{reason}; coasting below MPC minimum speed"
                return Command(steering=self._previous[0])
            return self._fallback(
                lead_slow, reason,
            )

        if not MIN_MODEL_SPEED <= speed <= MAX_MODEL_SPEED:
            if (mode == MPCMode.RECOVERY and not smooth and not lead_slow
                    and 0.0 <= speed < MIN_MODEL_SPEED):
                stable_enough_to_accelerate = (
                    abs(sideslip) <= THROTTLE_SLIP_LIMIT
                    and abs(yaw_rate) <= c.stable_yaw_rate
                    and abs(heading_error) <= c.stable_heading_error
                )
                throttle = (
                    min(c.recover_max_throttle, MAX_RECOVERY_THROTTLE, c.max_throttle)
                    if stable_enough_to_accelerate and speed < target_speed else 0.0
                )
                acceleration = THROTTLE_GAIN * throttle
                self._previous[:] = self._steering(0.0), acceleration
                self.last_fallback_reason = (
                    f"below MPC model speed range ({speed:.2f} m/s); "
                    f"low-speed recovery throttle={throttle:.2f}"
                )
                return Command(steering=self._previous[0], throttle=throttle)
            return self._fallback(
                lead_slow,
                f"outside the MPC model speed range ({speed:.2f} m/s; "
                f"expected {MIN_MODEL_SPEED:.2f}-{MAX_MODEL_SPEED:.2f} m/s)",
            )

        self._update_model_speed(speed)

        if smooth and not lead_slow:
            if self._entry_speed is None:
                self._entry_speed = speed
            # Keep entry speed without responding to small speed measurement changes.
            target_speed = clamp(speed, max(MIN_MODEL_SPEED, self._entry_speed - SMOOTH_SPEED_DEADBAND),
                                 min(MAX_MODEL_SPEED, self._entry_speed + SMOOTH_SPEED_DEADBAND))

        reference = None
        if mode == MPCMode.PATH_TRACKING and not lead_slow:
            reference = self._path_reference(path, lane, pursuer.time, target_speed)
            if reference is None:
                return self._fallback(lead_slow, "missing, stale, or infeasible path reference")

        target_heading, target_yaw = (
            (reference[0, 1], reference[0, 3]) if reference is not None else (0.0, 0.0)
        )
        throttle_allowed = (
            not lead_slow and abs(cross_track) <= lane.half_width
            and abs(yaw_rate - target_yaw) <= c.stable_yaw_rate
            and abs(wrap_angle(heading_error - target_heading)) <= c.stable_heading_error
            and abs(sideslip) <= THROTTLE_SLIP_LIMIT
        )
        configured_max_accel = (
            self._max_path_accel if mode == MPCMode.PATH_TRACKING
            else self._max_recovery_accel
        )
        max_accel = configured_max_accel if throttle_allowed else 0.0
        if smooth:
            max_accel = self._smooth_acceleration_limit(pursuer.time, throttle_allowed)
        state = [
            cross_track, heading_error, lateral_speed, yaw_rate, speed - target_speed,
        ]
        if smooth:
            state.append(self._previous[0])
        try:
            result = self._solve(np.array(state), lane.half_width, max_accel, reference)
        except (osqp.OSQPException, ValueError, RuntimeError):
            result = None
        if result is None:
            return self._fallback(lead_slow, "no timely solver result")
        self.last_fallback_reason = None
        steering = self._steering(float(result[0]))
        accel = clamp(float(result[1]), self._min_accel, max_accel)
        self._previous[:] = steering, accel
        return Command(
            steering=steering, throttle=max(0.0, accel) / THROTTLE_GAIN,
            brake=max(0.0, -accel) / BRAKE_GAIN,
        )
