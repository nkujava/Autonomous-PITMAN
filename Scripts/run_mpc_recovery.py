"""Test MPC recovery, optionally preceded by fixed-waypoint path tracking."""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from beamngpy import BeamNGpy, Scenario, Vehicle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controller import Command, PitConfig, VehicleState  # noqa: E402
from controller.control import wrap_angle  # noqa: E402
from controller.mpc_recovery import (  # noqa: E402
    CONTROL_PERIOD, HORIZON, MAX_MODEL_SPEED, MIN_MODEL_SPEED, MPCMode,
    MPCRecoveryController, THROTTLE_SLIP_LIMIT,
)
from controller.pit_state_machine import YawRateEstimator  # noqa: E402
from controller.planner import PlannerLimits, RecedingHorizonPlanner, TrajectorySample  # noqa: E402
from controller.recovery import RecoveryLane  # noqa: E402
from Scripts.run_telemetry import DEFAULT_LOG_DIR, RunTelemetry  # noqa: E402


HOST = "127.0.0.1"
STEPS_PER_SECOND = 60
STEPS_PER_TICK = round(CONTROL_PERIOD * STEPS_PER_SECOND)
START_SPEED = 12.0
PULSE_STEERING = 0.18
PULSE_TICKS = 8
RECOVERY_TICKS = 100
TRACK_TICKS = 60
REPLAN_TICKS = 4
LEVEL = "tech_ground"
VEHICLE_MODEL = "etk800"
VEHICLE_PART_CONFIG = "vehicles/etk800/854_police_A.pc"


@dataclass(frozen=True)
class Sample:
    time: float
    x: float
    y: float
    forward_speed: float
    heading_error: float
    yaw_rate: float
    sideslip: float
    cross_track: float
    command: Command
    fallback_reason: str | None
    controller_ms: float
    mode: str = MPCMode.RECOVERY.value
    next_reference: TrajectorySample | None = None


@dataclass(frozen=True)
class WaypointTrial:
    goal: tuple[float, float]
    samples: list[Sample]


def summarize_waypoint(trial: WaypointTrial, lane: RecoveryLane) -> dict:
    samples = trial.samples
    fallbacks = Counter(s.fallback_reason for s in samples if s.fallback_reason is not None)
    steering = [float(s.command.steering) for s in samples]
    substantial = [value for value in steering if abs(value) >= 0.03]
    goal_heading = math.atan2(trial.goal[1] - lane.y, trial.goal[0] - lane.x)
    goal_line = RecoveryLane(lane.x, lane.y, goal_heading, lane.half_width)
    return {
        "mpc_ticks": len(samples) - sum(fallbacks.values()),
        "fallback_ticks_by_reason": dict(fallbacks),
        "min_speed_m_s": min(s.forward_speed for s in samples),
        "max_speed_m_s": max(s.forward_speed for s in samples),
        "peak_yaw_rate_deg_s": math.degrees(max(abs(s.yaw_rate) for s in samples)),
        "steering_reversals": sum(1 for a, b in zip(substantial, substantial[1:]) if a * b < 0),
        "steering_travel": sum(abs(b - a) for a, b in zip(steering, steering[1:])),
        "peak_waypoint_line_error_m": max(abs(goal_line.cross_track_error(s.x, s.y)) for s in samples),
    }


def summarize(samples: list[Sample], config: PitConfig) -> dict:
    """Measure the first continuous stable interval and count real MPC solves."""
    def stable(sample: Sample) -> bool:
        return (
            abs(sample.yaw_rate) <= config.stable_yaw_rate
            and abs(sample.sideslip) <= THROTTLE_SLIP_LIMIT
            and abs(sample.heading_error) <= config.stable_heading_error
        )

    stable_since = None
    stabilization_time = None
    for sample in samples:
        if not stable(sample):
            stable_since = None
        elif stable_since is None:
            stable_since = sample.time
        elif (stabilization_time is None
              and sample.time - stable_since >= config.stable_hold_time - 1e-8):
            stabilization_time = sample.time

    stable_hold_at_end = (stable_since is not None
                          and samples[-1].time - stable_since >= config.stable_hold_time - 1e-8)

    fallbacks = Counter(s.fallback_reason for s in samples if s.fallback_reason is not None)
    return {
        "disturbed_at_handoff": not stable(samples[0]),
        "first_stable_hold_s": stabilization_time,
        "stable_hold_at_end": stable_hold_at_end,
        "mpc_ticks": len(samples) - sum(fallbacks.values()),
        "fallback_ticks_by_reason": dict(fallbacks),
        "peak_yaw_rate_deg_s": math.degrees(max(abs(s.yaw_rate) for s in samples)),
        "peak_sideslip_deg": math.degrees(max(abs(s.sideslip) for s in samples)),
        "peak_cross_track_m": max(abs(s.cross_track) for s in samples),
        "cross_track_overshoot_m": max(
            0.0, max(-math.copysign(1.0, samples[0].cross_track) * s.cross_track for s in samples)
        ),
        "steering_travel": sum(abs(b.command.steering - a.command.steering)
                               for a, b in zip(samples, samples[1:])),
        "entry_speed_m_s": samples[0].forward_speed,
        "min_speed_m_s": min(s.forward_speed for s in samples),
        "final_speed_m_s": samples[-1].forward_speed,
        "peak_controller_ms": max(s.controller_ms for s in samples),
    }


def _poll(vehicle: Vehicle) -> VehicleState:
    vehicle.sensors.poll("state")
    return VehicleState.from_beamng(vehicle.state)


def _control_sample(
    controller: MPCRecoveryController, state: VehicleState, yaw_rate: float,
    lane: RecoveryLane, start: float, *, mode: MPCMode, path: tuple[TrajectorySample, ...] = (),
) -> Sample:
    started = perf_counter()
    command = controller.command(state, state, road_heading=lane.heading, yaw_rate=yaw_rate,
                                 lead_slow=False, mode=mode, path=path)
    elapsed_ms = (perf_counter() - started) * 1000.0
    return Sample(
        state.time - start, state.x, state.y, state.forward_speed,
        wrap_angle(state.heading - lane.heading), yaw_rate, state.sideslip(),
        lane.cross_track_error(state.x, state.y), command,
        controller.last_fallback_reason, elapsed_ms, mode.value, path[0] if path else None,
    )


def _apply(bng: BeamNGpy, vehicle: Vehicle, yaw: YawRateEstimator, command: Command) -> VehicleState:
    vehicle.control(steering=command.steering, throttle=command.throttle, brake=command.brake)
    bng.control.step(STEPS_PER_TICK)
    state = _poll(vehicle)
    yaw.update(state)
    return state


def _record_mpc_sample(
    log: RunTelemetry | None, vehicle: Vehicle, state: VehicleState, sample: Sample, reason: str,
) -> None:
    if log is not None:
        log.record(state, sample.command, z=vehicle.state["pos"][2], yaw_rate=sample.yaw_rate,
                   phase=sample.mode, case="single_car", profile="mpc", reason=reason,
                   heading_error_deg=math.degrees(sample.heading_error), cross_track_m=sample.cross_track,
                   fallback_reason=sample.fallback_reason, controller_ms=sample.controller_ms,
                   reference=sample.next_reference,
                   used_path=sample.next_reference is not None and sample.fallback_reason is None)


def _track_waypoint(
    bng: BeamNGpy, vehicle: Vehicle, state: VehicleState, yaw: YawRateEstimator,
    lane: RecoveryLane, controller: MPCRecoveryController, log: RunTelemetry | None,
) -> tuple[VehicleState, WaypointTrial]:
    """Follow a planned path toward an unoccupied waypoint on the test pad."""
    forward_x, forward_y = math.cos(lane.heading), math.sin(lane.heading)
    goal = (lane.x + 85.0 * forward_x - 1.5 * forward_y,
            lane.y + 85.0 * forward_y + 1.5 * forward_x)
    planner = RecedingHorizonPlanner(*goal, limits=PlannerLimits(
        max_speed=MAX_MODEL_SPEED, max_acceleration=0.30, max_deceleration=1.6,
    ))
    start = state.time
    samples = []
    plan = ()
    for tick in range(TRACK_TICKS):
        offset = tick % REPLAN_TICKS
        if offset == 0:
            result = planner.plan(state, previous_curvature=yaw.rate / max(state.forward_speed, 1.0))
            if not result.samples:
                vehicle.control(throttle=0.0, brake=0.6)
                reason = result.failure or "arrived"
                if log is not None:
                    log.record(state, Command(brake=0.6), z=vehicle.state["pos"][2], yaw_rate=yaw.rate,
                               phase="planner_stopped", case="single_car", profile="mpc",
                               reason=reason, planner_failure=reason)
                raise RuntimeError(f"Waypoint planning ended during the preview: {reason}.")
            plan = result.samples
        sample = _control_sample(controller, state, yaw.rate, lane, start,
                                 mode=MPCMode.PATH_TRACKING, path=plan[offset:offset + HORIZON])
        samples.append(sample)
        _record_mpc_sample(log, vehicle, state, sample, "Fixed waypoint reference")
        state = _apply(bng, vehicle, yaw, sample.command)
    return state, WaypointTrial(goal, samples)


def run_recovery(
    bng: BeamNGpy, vehicle: Vehicle, config: PitConfig, *,
    track_path: bool = False, start_speed: float = START_SPEED,
    smooth_recovery: bool = False, waypoint_only: bool = False, baseline_waypoint: bool = False,
    log: RunTelemetry | None = None,
) -> tuple[RecoveryLane, list[Sample], WaypointTrial | None]:
    """Run a timed single-car disturbance and recovery on a clear surface."""
    bng.control.pause()
    bng.settings.set_deterministic(STEPS_PER_SECOND)
    vehicle.set_shift_mode("realistic_automatic")
    vehicle.control(steering=0.0, throttle=0.0, brake=0.0, parkingbrake=0.0)
    bng.control.step(STEPS_PER_SECOND)
    vehicle.set_velocity(start_speed, dt=1.0)
    bng.control.step(STEPS_PER_SECOND)
    state = _poll(vehicle)
    if not MIN_MODEL_SPEED <= state.forward_speed <= MAX_MODEL_SPEED:
        raise RuntimeError(f"Warmup reached {state.forward_speed:.2f} m/s, outside the MPC speed range.")

    lane = RecoveryLane(state.x, state.y, state.heading, half_width=3.0)
    controller = MPCRecoveryController(config, lane=lane)
    yaw = YawRateEstimator()
    yaw.update(state)
    waypoint = None
    if track_path or waypoint_only:
        from Scripts.waypoint_mpc import CalibratedWaypointMPC

        waypoint_controller_type = MPCRecoveryController if baseline_waypoint else CalibratedWaypointMPC
        waypoint_controller = waypoint_controller_type(config, lane=lane)
        print(f"Tracking a fixed waypoint from {state.forward_speed:.2f} m/s.", flush=True)
        state, waypoint = _track_waypoint(bng, vehicle, state, yaw, lane, waypoint_controller, log)
    if waypoint_only:
        vehicle.control(steering=0.0, throttle=0.0, brake=0.6)
        return lane, [], waypoint

    print("Applying a steering disturbance and switching to MPC recovery.", flush=True)
    vehicle.control(steering=PULSE_STEERING, throttle=0.0, brake=0.0)
    pulse = Command(steering=PULSE_STEERING)
    for _ in range(PULSE_TICKS):
        if log is not None:
            log.record(state, pulse, z=vehicle.state["pos"][2], yaw_rate=yaw.rate,
                       phase="disturbance", case="single_car", profile="mpc", reason="Scripted steering pulse")
        bng.control.step(STEPS_PER_TICK)
        state = _poll(vehicle)
        yaw.update(state)
    if smooth_recovery:
        controller = MPCRecoveryController(config, lane=lane, smooth_recovery=True)
    controller.reset(previous_steering=PULSE_STEERING)

    handoff = state.time
    samples = []
    for _ in range(RECOVERY_TICKS):
        sample = _control_sample(controller, state, yaw.rate, lane, handoff, mode=MPCMode.RECOVERY)
        samples.append(sample)
        _record_mpc_sample(log, vehicle, state, sample, "Steering pulse ended")
        state = _apply(bng, vehicle, yaw, sample.command)
    vehicle.control(steering=0.0, throttle=0.0, brake=0.6)
    return lane, samples, waypoint


def launch_trial(
    home: Path, *, headless: bool, output: Path | None = None,
    track_path: bool = False, start_speed: float = START_SPEED,
    smooth_recovery: bool = False, waypoint_only: bool = False, baseline_waypoint: bool = False,
    log: RunTelemetry | None = None,
) -> dict:
    config = PitConfig()
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
    with TemporaryDirectory(prefix="mpc-recovery-", ignore_cleanup_errors=True) as user_path:
        bng = BeamNGpy(HOST, port, home=str(home), user=user_path,
                       headless=headless, socket_timeout=120)
        try:
            print(f"Starting dedicated BeamNG.tech at {home}", flush=True)
            bng.open()
            if bng.process is None:
                raise RuntimeError("Expected a dedicated BeamNG.tech process.")
            car = Vehicle("recovery_car", model=VEHICLE_MODEL, part_config=VEHICLE_PART_CONFIG)
            scenario = Scenario(LEVEL, "single_car_mpc_recovery")
            scenario.add_vehicle(car, pos=(0.0, 0.0, 0.0))
            scenario.make(bng)
            print(f"Loading {LEVEL} with one {VEHICLE_MODEL}.", flush=True)
            bng.scenario.load(scenario, precompile_shaders=False)
            bng.scenario.start()
            lane, samples, waypoint = run_recovery(
                bng, car, config, track_path=track_path, start_speed=start_speed,
                smooth_recovery=smooth_recovery, waypoint_only=waypoint_only, baseline_waypoint=baseline_waypoint,
                log=log,
            )
        finally:
            if bng.process is not None:
                bng.close()
            else:
                bng.disconnect()

    summary = summarize(samples, config) if samples else {}
    if waypoint is not None:
        summary["path_tracking"] = summarize_waypoint(waypoint, lane)
    report = {
        "controller": "mpc",
        "recovery_profile": "smooth" if smooth_recovery else "baseline",
        "level": LEVEL,
        "vehicle_part_config": VEHICLE_PART_CONFIG,
        "virtual_reference": asdict(lane),
        "settings": {"requested_start_speed_m_s": start_speed, "pulse_steering": PULSE_STEERING,
                     "pulse_duration_s": PULSE_TICKS * CONTROL_PERIOD, "sample_period_s": CONTROL_PERIOD},
        "summary": summary,
        "samples": [asdict(sample) for sample in samples],
    }
    if waypoint is not None:
        report["path_tracking"] = asdict(waypoint)
        report["waypoint_profile"] = "baseline" if baseline_waypoint else "calibrated"
    if log is not None:
        log.write_report(report, output)
    elif output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beamng-home", type=Path, required=True, help="BeamNG.tech installation root")
    parser.add_argument("--headless", action="store_true", help="Run without a simulator window")
    parser.add_argument("--track-path", action="store_true", help="Track a fixed waypoint before the disturbance")
    parser.add_argument("--waypoint-only", action="store_true", help="Run only the single-car fixed-waypoint test")
    parser.add_argument("--baseline-waypoint", action="store_true", help="Use the original waypoint model for comparison")
    parser.add_argument("--start-speed", type=float, default=START_SPEED, help="Requested launch speed in m/s")
    parser.add_argument("--smooth-recovery", action="store_true",
                        help="Try the smooth recovery profile in this single-car trial")
    parser.add_argument("--output", type=Path, help="Also export the full JSON report to this path")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR, help="Parent directory for per-run artifacts")
    args = parser.parse_args()
    if not MIN_MODEL_SPEED <= args.start_speed <= MAX_MODEL_SPEED:
        parser.error(f"--start-speed must be within {MIN_MODEL_SPEED:g}–{MAX_MODEL_SPEED:g} m/s.")
    settings = {"level": LEVEL, "vehicle": VEHICLE_MODEL, "vehicle_part_config": VEHICLE_PART_CONFIG,
                "requested_start_speed_m_s": args.start_speed, "sample_period_s": CONTROL_PERIOD,
                "track_path": args.track_path or args.waypoint_only, "waypoint_only": args.waypoint_only,
                "waypoint_profile": "baseline" if args.baseline_waypoint else "calibrated",
                "recovery_profile": "smooth" if args.smooth_recovery else "baseline"}
    with RunTelemetry(args.log_dir, "mpc-recovery", settings) as log:
        print(f"Run artifacts: {log.directory.resolve()}", flush=True)
        summary = launch_trial(args.beamng_home.resolve(), headless=args.headless, output=args.output,
                               track_path=args.track_path, start_speed=args.start_speed,
                               smooth_recovery=args.smooth_recovery, waypoint_only=args.waypoint_only,
                               baseline_waypoint=args.baseline_waypoint, log=log)
        log.metrics = summary
        print(json.dumps(summary, indent=2), flush=True)
        if args.waypoint_only:
            log.checks_passed = summary["path_tracking"]["mpc_ticks"] == TRACK_TICKS
        else:
            if not summary["stable_hold_at_end"]:
                print("Recovery did not hold stability through the end of the trial.", flush=True)
            tracked = not args.track_path or summary["path_tracking"]["mpc_ticks"] > 0
            log.checks_passed = bool(tracked and summary["disturbed_at_handoff"] and summary["mpc_ticks"]
                                     and summary["stable_hold_at_end"])
        return int(not log.checks_passed)


if __name__ == "__main__":
    raise SystemExit(main())
