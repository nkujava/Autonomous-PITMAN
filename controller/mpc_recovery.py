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
MAX_EXPERIMENTAL_PATH_SPEED = 45.0
HIGH_SPEED_MODEL_MIN = 18.0
MAX_MODEL_SLIP = math.radians(20.0)
MAX_MODEL_HEADING_ERROR = math.radians(35.0)
MAX_MODEL_YAW_RATE = math.radians(65.0)
THROTTLE_SLIP_LIMIT = math.radians(4.0)
MAX_STEERING_STEP = 0.06  # normalized input per tick
PATH_TRACKING_STEERING_REFERENCE_SPEED = 15.0  # m/s
STEERING_SETTLE_HOLD = 0.25  # s
SETTLED_STEERING_LIMIT = 0.06  # normalized input
SMOOTH_SPEED_DEADBAND = 0.25  # m/s
SMOOTH_THROTTLE_CAP = 0.18
MAX_RECOVERY_THROTTLE = 0.5
MAX_PATH_TRACKING_THROTTLE = 1.0
MAX_MPC_BRAKE = 0.30
THROTTLE_GAIN, BRAKE_GAIN = 3.0, 6.0  # estimated m/s² per unit input
SOLVER_TIME_LIMIT = 0.040  # s
SOLVED = osqp.constant("OSQP_SOLVED")

# Mirrored ETK 800 pulse runs on tech_ground at 20 Hz. Each row predicts next-tick
# [lateral_speed, yaw_rate] from [lateral_speed, yaw_rate, previous_steering, steering].
ETK800_SPEED_KNOTS = (10.2923, 15.3253, 19.8952, 23.5359, 27.1245, 29.8884)
ETK800_RESPONSE = np.array([
    [[0.470610, -0.093969, -0.856124, -0.305942], [0.615619, 0.255609, -0.291131, 0.000029]],
    [[0.417617, -0.316076, -0.904563, -0.421004], [0.488201, 0.616519, -0.321726, -0.014402]],
    [[0.544673, -0.716680, -0.653727, -0.477225], [0.252630, 0.841775, -0.587813, 0.027583]],
    [[0.580842, -0.846546, -0.600612, -0.448995], [0.201712, 0.872723, -0.713009, 0.047257]],
    [[0.671632, -1.065307, -0.287387, -0.521321], [0.134743, 0.910174, -0.785712, 0.087732]],
    [[0.611500, -1.173012, -0.271310, -0.557772], [0.150692, 0.930349, -0.770829, 0.083956]],
])


class MPCMode(str, Enum):
    PATH_TRACKING = "path_tracking"
    RECOVERY = "recovery"


def _prediction_model(model_speed: float = MODEL_SPEED) -> tuple[np.ndarray, np.ndarray]:
    """Euler-discretize steering and acceleration response at ``model_speed``."""
    # State: lane offset, heading error, lateral speed, yaw rate, speed error.
    dynamics = np.array([
        [0.0, model_speed, 1.0, 0.0, 0.0], #cross track
        [0.0, 0.0, 0.0, 1.0, 0.0], #heading error
        [0.0, 0.0, -3.2, -1.5, 0.0], #lateral speed
        [0.0, 0.0, 0.25, -4.0, 0.0], #yaw rate
        [0.0, 0.0, 0.0, 0.0, 0.0], #speed error 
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


def _etk800_prediction_model(model_speed: float) -> tuple[np.ndarray, np.ndarray]:
    """Use the 6-state ETK 800 steering-lag fit across 10–45 m/s."""
    base_a, base_b = _prediction_model(model_speed)
    if model_speed < 10.0:
        return base_a, base_b
    index = int(np.clip(np.searchsorted(ETK800_SPEED_KNOTS, model_speed), 1, len(ETK800_SPEED_KNOTS) - 1))
    lo, hi = ETK800_SPEED_KNOTS[index - 1], ETK800_SPEED_KNOTS[index]
    fraction = float(np.clip((model_speed - lo) / (hi - lo), 0.0, 1.0))
    response = ETK800_RESPONSE[index - 1] + fraction * (ETK800_RESPONSE[index] - ETK800_RESPONSE[index - 1])
    a, b = np.zeros((6, 6)), np.zeros((6, 2))
    a[:5, :5], b[:5] = base_a, base_b
    a[2:4, 2:4], a[2:4, 5], b[2:4, 0] = response[:, :2], response[:, 2], response[:, 3]
    b[5, 0] = 1.0
    return a, b


class MPCRecoveryController:
    """Use one QP for a planned path or a straight stabilization reference."""

    def __init__(
        self, config: PitConfig, *, lane: RecoveryLane | None = None,
        smooth_recovery: bool = False,
        path_tracking_max_speed: float = MAX_MODEL_SPEED,
        recovery_max_speed: float = MAX_MODEL_SPEED,
        vehicle_model: str | None = None,
    ) -> None:
        if (not math.isfinite(path_tracking_max_speed)
                or not MAX_MODEL_SPEED <= path_tracking_max_speed <= MAX_EXPERIMENTAL_PATH_SPEED):
            raise ValueError(
                f"path_tracking_max_speed must be between {MAX_MODEL_SPEED:g} and "
                f"{MAX_EXPERIMENTAL_PATH_SPEED:g} m/s."
            )
        if (not math.isfinite(recovery_max_speed)
                or not MAX_MODEL_SPEED <= recovery_max_speed <= MAX_EXPERIMENTAL_PATH_SPEED):
            raise ValueError(
                f"recovery_max_speed must be between {MAX_MODEL_SPEED:g} and "
                f"{MAX_EXPERIMENTAL_PATH_SPEED:g} m/s."
            )
        self.config = config
        self._configured_lane = lane
        self._smooth_recovery = smooth_recovery
        self._path_tracking_max_speed = path_tracking_max_speed
        self._recovery_max_speed = recovery_max_speed
        self._vehicle_model = vehicle_model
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
        self.last_used_recovery_path = False
        self._entry_speed: float | None = None
        self._stable_since: float | None = None
        self._clear_steering_hold()
        self._solver.warm_start(x=np.zeros(3 * HORIZON), y=np.zeros(6 * HORIZON))

    def _prediction_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        if self._smooth_recovery:
            return _smooth_prediction_model(self._model_speed)
        if self._vehicle_model == "etk800":
            return _etk800_prediction_model(self._model_speed)
        return _prediction_model(self._model_speed)

    def _build_problem(self) -> None:
        """Precompute the quadratic program and its fixed constraint matrices."""
        a, b = self._prediction_matrices()
        states = len(a)
        self._prediction_states = states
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
            speed_scale = max(1.0, self._model_speed / MODEL_SPEED)
            state_weights = np.tile(
                [5.0, 12.0, 15.0 / speed_scale, 25.0, 10.0] + [0.0] * (states - 5),
                HORIZON,
            )
            input_cost = np.diag(np.tile([1.0 * speed_scale**2, 0.04], HORIZON))
            delta_weights = np.tile([6.0 * speed_scale**2, 0.05], HORIZON)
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

    def _update_model_speed(
        self, speed: float, max_model_speed: float = MAX_MODEL_SPEED,
    ) -> None:
        """Relinearize the QP in 2 m/s increments across its supported speed range."""
        model_speed = clamp(round(speed / 2.0) * 2.0, MIN_MODEL_SPEED, max_model_speed)
        if model_speed == self._model_speed:
            return
        self._model_speed = model_speed
        self._build_problem()
        self._solver.warm_start(x=np.zeros(3 * HORIZON), y=np.zeros(6 * HORIZON))

    def _solve(
        self, state: np.ndarray, half_width: float, max_accel: float,
        reference: np.ndarray | None, steering_step: float = MAX_STEERING_STEP,
        road_bounds: Sequence[tuple[float, float]] | None = None,
    ) -> np.ndarray | None:
        """Update measured-state terms and return the first feasible command."""
        q_inputs = self._state_cost @ state + self._previous_cost @ self._previous
        if reference is not None:
            if self._prediction_states == 6:
                reference = np.column_stack((reference, np.zeros(HORIZON)))
            q_inputs += self._reference_cost @ reference.ravel()
        edge_penalty = np.zeros(HORIZON)
        lower_edge, upper_edge = -half_width, half_width
        if road_bounds is not None:
            lower_edge, upper_edge = np.asarray(road_bounds).T
            edge_penalty[np.isfinite(upper_edge)] = 200.0
        q = np.concatenate((q_inputs, edge_penalty))
        drift = self._lane_state @ state
        steer_change = np.zeros(HORIZON)
        steer_change[0] = self._previous[0]
        lower = np.concatenate((
            np.tile([-self._max_steering, self._min_accel], HORIZON),
            np.zeros(HORIZON), steer_change - steering_step,
            np.full(2 * HORIZON, -np.inf),
        ))
        upper = np.concatenate((
            np.tile([self._max_steering, max_accel], HORIZON),
            np.full(HORIZON, np.inf), steer_change + steering_step,
            upper_edge - drift, drift - lower_edge,
        ))
        started = perf_counter()
        self._solver.update(q=q, l=lower, u=upper)
        result = self._solver.solve(raise_error=False)
        if (result.info.status_val != SOLVED or result.x is None
                or perf_counter() - started >= SOLVER_TIME_LIMIT
                or not np.all(np.isfinite(result.x[:2]))):
            return None
        return result.x[:2]

    def _steering(self, requested: float, max_step: float = MAX_STEERING_STEP) -> float:
        lo = max(-self._max_steering, self._previous[0] - max_step)
        hi = min(self._max_steering, self._previous[0] + max_step)
        return clamp(requested, lo, hi)

    @staticmethod
    def _path_tracking_steering_step(speed: float) -> float:
        """Limit LINE_UP steering slew more strongly at high speed."""
        scale = min(1.0, PATH_TRACKING_STEERING_REFERENCE_SPEED / max(speed, 1.0))
        return MAX_STEERING_STEP * scale

    def _clear_steering_hold(self) -> None:
        self._quiet_steering_since: float | None = None
        self._steering_settled = False

    def _recovery_steering(
        self, requested: float, now: float, *, cross_track: float,
        half_width: float, heading_error: float, yaw_rate: float, sideslip: float,
    ) -> float:
        """Fade small corrections and coast until the car drifts outside the wider band."""
        lateral_error = max(
            abs(cross_track) / min(0.15, half_width / 2.0),
            abs(heading_error) / math.radians(1.5),
            abs(yaw_rate) / math.radians(6.0),
            abs(sideslip) / math.radians(1.0),
        )
        if not math.isfinite(now):
            self._clear_steering_hold()
            return requested
        if self._steering_settled and lateral_error <= 1.5:
            return 0.0

        correction = requested * clamp(2.0 * lateral_error - 1.0, 0.0, 1.0)
        if lateral_error > 1.0 or abs(correction) > SETTLED_STEERING_LIMIT:
            self._clear_steering_hold()
            return correction
        if self._quiet_steering_since is None or now < self._quiet_steering_since:
            self._quiet_steering_since = now
        self._steering_settled = now - self._quiet_steering_since >= STEERING_SETTLE_HOLD - 1e-8
        return 0.0 if self._steering_settled else correction

    def _fallback(
        self, lead_slow: bool, reason: str, *, steering_step: float = MAX_STEERING_STEP,
    ) -> Command:
        """Return steering toward neutral while braking without throttle."""
        self.last_fallback_reason = reason
        self._stable_since = None
        self._clear_steering_hold()
        c = self.config
        requested_brake = c.recover_slow_brake if lead_slow else c.recover_brake
        brake = clamp(requested_brake, 0.0, clamp(c.max_brake, 0.0, 1.0))
        steering = self._steering(0.0, steering_step)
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
        now: float, target_speed: float, max_speed: float = MAX_MODEL_SPEED,
        road_bounds: Sequence[tuple[float, float]] | None = None,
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
                    or not 0.0 <= sample.target_speed <= max_speed):
                return None
            lateral = lane.cross_track_error(sample.x, sample.y)
            heading = wrap_angle(sample.heading - lane.heading)
            yaw = sample.curvature * sample.target_speed
            lower, upper = road_bounds[i - 1] if road_bounds is not None else (-lane.half_width, lane.half_width)
            if (not math.isfinite(lateral) or not lower <= lateral <= upper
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
        road_bounds: Sequence[tuple[float, float]] | None = None,
        recovery_offset: float | None = None,
    ) -> Command:
        """Track a time-aligned path or stabilize independently of that path."""
        self.last_used_recovery_path = False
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
        if mode == MPCMode.PATH_TRACKING:
            steering_step = self._path_tracking_steering_step(speed)
        elif speed > MAX_MODEL_SPEED:
            steering_step = MAX_STEERING_STEP * min(1.0, MAX_MODEL_SPEED / max(speed, 1.0))
        else:
            steering_step = MAX_STEERING_STEP
        if mode == MPCMode.PATH_TRACKING:
            self._clear_steering_hold()
        smooth = self._smooth_recovery
        if smooth and mode != MPCMode.RECOVERY:
            return self._fallback(lead_slow, "single-car smooth profile requires recovery mode")
        road_aware = mode == MPCMode.RECOVERY and lane is not None and road_bounds is not None
        if road_aware:
            if len(road_bounds) != HORIZON or any(not lower <= upper for lower, upper in road_bounds):
                return self._fallback(lead_slow, "invalid recovery road bounds", steering_step=steering_step)
        else:
            road_bounds = None
        if mode == MPCMode.RECOVERY and lane is not None and not road_aware:
            self._lane = lane
        if self._lane is None and not road_aware:
            # An entry-pose reference supports stabilization without surveyed lane data.
            self._lane = RecoveryLane(pursuer.x, pursuer.y, road_heading, half_width=1.5)
        lane = lane if road_aware else self._lane
        if mode == MPCMode.PATH_TRACKING and not lead_slow:
            lane = RecoveryLane(
                pursuer.x, pursuer.y, pursuer.heading, half_width=lane.half_width,
            )
        cross_track = lane.cross_track_error(pursuer.x, pursuer.y)
        heading_error = wrap_angle(pursuer.heading - lane.heading)
        c = self.config
        sideslip = pursuer.sideslip(c.min_slip_speed)
        mode_max_speed = (
            self._path_tracking_max_speed
            if mode == MPCMode.PATH_TRACKING else self._recovery_max_speed
        )
        if mode == MPCMode.RECOVERY:
            target_speed = (0.0 if lead_slow else
                            clamp(lead_speed, MIN_MODEL_SPEED, mode_max_speed))
        else:
            target_speed = clamp(lead_speed, 0.0, mode_max_speed)
            if (path is not None and len(path) > 0
                    and math.isfinite(path[0].target_speed)):
                target_speed = clamp(path[0].target_speed, 0.0, mode_max_speed)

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
            return self._fallback(lead_slow, reason, steering_step=steering_step)

        if not MIN_MODEL_SPEED <= speed <= mode_max_speed:
            if (mode == MPCMode.RECOVERY and not smooth and not lead_slow
                    and 0.0 <= speed < MIN_MODEL_SPEED):
                self._clear_steering_hold()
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
                f"expected {MIN_MODEL_SPEED:.2f}-{mode_max_speed:.2f} m/s)",
                steering_step=steering_step,
            )

        self._update_model_speed(speed, mode_max_speed)

        if smooth and not lead_slow:
            if self._entry_speed is None:
                self._entry_speed = speed
            # Keep entry speed without responding to small speed measurement changes.
            target_speed = clamp(speed, max(MIN_MODEL_SPEED, self._entry_speed - SMOOTH_SPEED_DEADBAND),
                                 min(MAX_MODEL_SPEED, self._entry_speed + SMOOTH_SPEED_DEADBAND))

        reference = None
        recovery_path_valid = False
        if mode == MPCMode.PATH_TRACKING and not lead_slow:
            reference = self._path_reference(
                path, lane, pursuer.time, target_speed, mode_max_speed,
            )
            if reference is None:
                return self._fallback(
                    lead_slow, "missing, stale, or infeasible path reference",
                    steering_step=steering_step,
                )
        elif road_aware:
            reference = self._path_reference(
                path, lane, pursuer.time, target_speed, mode_max_speed, road_bounds,
            )
            recovery_path_valid = reference is not None
            if reference is None:
                offset = cross_track if recovery_offset is None else recovery_offset
                reference = np.tile((offset, 0.0, 0.0, 0.0, 0.0), (HORIZON, 1))

        target_heading, target_yaw = (
            (reference[0, 1], reference[0, 3]) if reference is not None else (0.0, 0.0)
        )
        if mode == MPCMode.PATH_TRACKING:
            throttle_allowed = not lead_slow
        else:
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
        if self._prediction_states == 6:
            state.append(self._previous[0])
        try:
            result = self._solve(
                np.array(state), lane.half_width, max_accel, reference, steering_step, road_bounds,
            )
        except (osqp.OSQPException, ValueError, RuntimeError):
            result = None
        if result is None:
            return self._fallback(
                lead_slow, "no timely solver result", steering_step=steering_step,
            )
        self.last_fallback_reason = None
        self.last_used_recovery_path = recovery_path_valid
        requested_steering = float(result[0])
        right_lane_has_room = (
            road_aware and recovery_offset is not None
            and all(lower + 0.3 <= cross_track <= upper - 0.3 for lower, upper in road_bounds)
        )
        if mode == MPCMode.RECOVERY and (not road_aware or right_lane_has_room):
            requested_steering = self._recovery_steering(
                requested_steering, pursuer.time, cross_track=cross_track - (recovery_offset or 0.0),
                half_width=lane.half_width, heading_error=heading_error,
                yaw_rate=yaw_rate, sideslip=sideslip,
            )
        elif road_aware:
            self._clear_steering_hold()
        steering = self._steering(requested_steering, steering_step)
        accel = clamp(float(result[1]), self._min_accel, max_accel)
        self._previous[:] = steering, accel
        return Command(
            steering=steering, throttle=max(0.0, accel) / THROTTLE_GAIN,
            brake=max(0.0, -accel) / BRAKE_GAIN,
        )
