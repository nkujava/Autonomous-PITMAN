"""Compare standalone recovery profiles on a surveyed Johnson Valley road."""

from __future__ import annotations

import argparse
import math
import socket
import sys
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from beamngpy import BeamNGpy, Scenario, Vehicle

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Scripts.run_lane_preview import ANCHOR, HOST, LEVEL, load_surveyed_road, verify_paint  # noqa: E402
from Scripts.run_mpc_recovery import STEPS_PER_SECOND, STEPS_PER_TICK, _apply, _poll  # noqa: E402
from controller import Command, PitConfig, VehicleState  # noqa: E402
from controller.lane_geometry import PREVIEW_METERS, LanePublisher, RoadStrip  # noqa: E402
from controller.mpc_recovery import CONTROL_PERIOD, MAX_MODEL_SPEED, MIN_MODEL_SPEED, MPCRecoveryController  # noqa: E402
from controller.pit_state_machine import YawRateEstimator  # noqa: E402
from controller.recovery import RecoveryLane  # noqa: E402
from controller.road_recovery import RoadRecovery, VehicleFootprint  # noqa: E402
from Scripts.run_telemetry import DEFAULT_LOG_DIR, RunTelemetry  # noqa: E402


@dataclass(frozen=True)
class Case:
    station_offset: float
    lateral_offset: float
    pulse: float
    pulse_ticks: int = 8
    recovery_ticks: int = 82


CASES = {
    "left_edge": Case(-27.0, 1.6, -0.17, recovery_ticks=92),
    "right_edge": Case(-27.0, -2.0, 0.18),
    "divider": Case(-27.0, -1.1, -0.19, pulse_ticks=12),
    "right_lane": Case(-27.0, -2.0, 0.0),
    "short_preview": Case(18.0, 1.8, -0.16, recovery_ticks=38),
}

PHASE_REASONS = {
    "baseline": "Steering pulse ended",
    "stabilize": "Waiting for stable yaw, heading, and sideslip",
    "return_right": "Stable hold reached with a valid right-lane path",
    "right_lane": "Within right-lane centering tolerance",
    "geometry_unavailable": "No current position match within the verified road preview",
}


def measure_footprint(vehicle: Vehicle, margin: float) -> VehicleFootprint:
    box = vehicle.get_bbox()
    width = math.dist(box["front_bottom_left"], box["front_bottom_right"])
    length = math.dist(box["front_bottom_left"], box["rear_bottom_left"])
    return VehicleFootprint(width * 0.5, length * 0.5, margin)


def start_case(
    bng: BeamNGpy, car: Vehicle, road: RoadStrip, station: float, lateral: float, speed: float,
) -> tuple[VehicleState, float]:
    section, (tx, ty) = road.section_at(station)
    x, y, z = section.middle
    heading = math.atan2(ty, tx)
    yaw = -(heading + math.pi / 2)
    rotation = 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)
    if not car.teleport((x - ty * lateral, y + tx * lateral, z + 0.15), rotation, safe_spawn=False):
        raise RuntimeError("Could not position the car on the surveyed road.")
    car.set_shift_mode("realistic_automatic")
    car.control(steering=0.0, throttle=0.0, brake=1.0, parkingbrake=1.0)
    bng.control.step(STEPS_PER_SECOND // 2)
    car.control(steering=0.0, throttle=0.0, brake=0.0, parkingbrake=0.0)
    car.set_velocity(speed, dt=1.0)
    bng.control.step(STEPS_PER_SECOND)
    state = _poll(car)
    error = math.remainder(state.heading - heading, 2 * math.pi)
    if abs(error) > math.radians(6):
        raise RuntimeError(f"Warmup left the car {math.degrees(error):+.1f}° from the road heading.")
    return state, heading


def summarize(rows: list[dict], config: PitConfig) -> dict:
    clearances = [row["clearance_m"] for row in rows if row["clearance_m"] is not None]
    substantial = [row["steering"] for row in rows if abs(row["steering"]) >= 0.03]
    right_since = None
    first_right_hold = None
    for row in rows:
        error = row["right_lane_error_m"]
        aligned = (error is not None and abs(error) <= 0.35
                   and abs(row["yaw_rate_deg_s"]) <= math.degrees(config.stable_yaw_rate)
                   and abs(row["sideslip_deg"]) <= 4.0
                   and abs(row["road_heading_error_deg"]) <= math.degrees(config.stable_heading_error))
        if not aligned:
            right_since = None
        elif right_since is None:
            right_since = row["time_s"]
        if (first_right_hold is None and right_since is not None
                and row["time_s"] - right_since >= config.stable_hold_time - 1e-6):
            first_right_hold = row["time_s"]
    return {
        "min_road_edge_clearance_m": min(clearances, default=None),
        "measured_clearance_ticks": len(clearances),
        "peak_yaw_rate_deg_s": max(abs(row["yaw_rate_deg_s"]) for row in rows),
        "peak_sideslip_deg": max(abs(row["sideslip_deg"]) for row in rows),
        "steering_reversals": sum(1 for a, b in zip(substantial, substantial[1:]) if a * b < 0),
        "speed_lost_m_s": rows[0]["speed_m_s"] - min(row["speed_m_s"] for row in rows),
        "first_right_lane_hold_s": first_right_hold,
        "return_path_ticks": sum(row["used_path"] for row in rows),
        "phase_ticks": dict(Counter(row["phase"] for row in rows)),
        "planner_failures": dict(Counter(row["plan_failure"] for row in rows if row["plan_failure"])),
        "solver_fallbacks": dict(Counter(row["solver_fallback"] for row in rows if row["solver_fallback"])),
    }


def run_case(
    bng: BeamNGpy, car: Vehicle, road: RoadStrip, anchor: float, footprint: VehicleFootprint,
    config: PitConfig, case: Case, speed: float, *, case_name: str, profile: str, log: RunTelemetry,
) -> dict:
    use_road = profile == "road_aware"
    state, heading = start_case(bng, car, road, anchor + case.station_offset, case.lateral_offset, speed)
    if not MIN_MODEL_SPEED <= state.forward_speed <= MAX_MODEL_SPEED:
        raise RuntimeError(f"Warmup reached {state.forward_speed:.2f} m/s, outside the recovery model range.")
    entry = RecoveryLane(state.x, state.y, heading, half_width=3.0)
    controller = MPCRecoveryController(config, lane=entry, smooth_recovery=True)
    publisher = LanePublisher(road, verified_start=anchor - PREVIEW_METERS,
                              verified_end=anchor + PREVIEW_METERS, vehicle_width=2 * footprint.half_width)
    publisher.publish(state, z=car.state["pos"][2])
    guidance = RoadRecovery(config, footprint)
    yaw = YawRateEstimator()
    yaw.update(state)
    pulse = Command(steering=case.pulse)
    for _ in range(case.pulse_ticks):
        log.record(state, pulse, z=car.state["pos"][2], yaw_rate=yaw.rate, phase="disturbance",
                   case=case_name, profile=profile, reason="Scripted steering pulse")
        state = _apply(bng, car, yaw, pulse)

    controller.reset(previous_steering=case.pulse)
    start = state.time
    rows = []
    for _ in range(case.recovery_ticks):
        publisher.publish(state, z=car.state["pos"][2])
        observation = publisher.latest
        reference = guidance.reference(state, yaw.rate, observation)
        started = perf_counter()
        command = controller.command(
            state, state, road_heading=heading, yaw_rate=yaw.rate, lead_slow=False,
            path=reference.path if use_road else (), lane=reference.lane if use_road else None,
            road_bounds=reference.bounds if use_road else None,
            recovery_offset=reference.right_lane_offset if use_road else None,
        )
        controller_ms = 1000.0 * (perf_counter() - started)
        road_heading = reference.lane.heading if reference.lane is not None else heading
        row = {
            "time_s": state.time - start, "x": state.x, "y": state.y, "speed_m_s": state.forward_speed,
            "yaw_rate_deg_s": math.degrees(yaw.rate), "sideslip_deg": math.degrees(state.sideslip()),
            "road_heading_error_deg": math.degrees(math.remainder(state.heading - road_heading, 2 * math.pi)),
            "steering": float(command.steering), "throttle": float(command.throttle), "brake": float(command.brake),
            "phase": reference.phase if use_road else "baseline",
            "lane_status": observation.status, "preview_length_m": observation.preview_length_m,
            "covered_prediction_steps": sum(math.isfinite(upper) for _, upper in reference.bounds or ()),
            "clearance_m": reference.edge_clearance, "right_lane_error_m": reference.right_lane_error,
            "plan_failure": reference.plan_failure if use_road else None,
            "used_path": controller.last_used_recovery_path, "solver_fallback": controller.last_fallback_reason,
        }
        rows.append(row)
        phase = row["phase"]
        next_reference = reference.path[0] if use_road and reference.path else None
        log.record(state, command, z=car.state["pos"][2], yaw_rate=yaw.rate,
                   phase=phase, case=case_name, profile=profile,
                   reason=row["plan_failure"] or PHASE_REASONS[phase], reference=next_reference,
                   heading_error_deg=row["road_heading_error_deg"], lane_status=row["lane_status"],
                   preview_length_m=row["preview_length_m"], covered_prediction_steps=row["covered_prediction_steps"],
                   clearance_m=row["clearance_m"], right_lane_error_m=row["right_lane_error_m"],
                   used_path=row["used_path"], planner_failure=row["plan_failure"],
                   fallback_reason=row["solver_fallback"], controller_ms=controller_ms)
        state = _apply(bng, car, yaw, command)
    car.control(throttle=0.0, brake=0.6)
    return {"summary": summarize(rows, config), "samples": rows}


def run_comparison(args: argparse.Namespace, log: RunTelemetry) -> None:
    home = args.beamng_home.resolve()
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
    results = {}
    with TemporaryDirectory(prefix="road-recovery-", ignore_cleanup_errors=True) as user:
        bng = BeamNGpy(HOST, port, home=str(home), user=user, headless=args.headless, socket_timeout=120)
        try:
            print(f"Loading {LEVEL} for the single-car recovery comparison.", flush=True)
            bng.open()
            if bng.process is None:
                raise RuntimeError("Expected a dedicated BeamNG.tech process.")
            car = Vehicle("recovery_car", model="etk800")
            scenario = Scenario(LEVEL, "single_car_road_recovery")
            scenario.add_vehicle(car, pos=ANCHOR)
            scenario.make(bng)
            bng.scenario.load(scenario, precompile_shaders=False)
            bng.scenario.start()
            road, anchor, _, _ = load_surveyed_road(bng)
            verify_paint(home, road, anchor)
            bng.control.pause()
            bng.settings.set_deterministic(STEPS_PER_SECOND)
            footprint = measure_footprint(car, args.edge_margin)
            config = PitConfig()
            for name in CASES if args.case == "all" else (args.case,):
                case = CASES[name]
                ticks = min(case.recovery_ticks, math.ceil(50.0 / args.start_speed / CONTROL_PERIOD))
                case = replace(case, recovery_ticks=ticks)
                results[name] = {"settings": asdict(case)}
                log.metrics[name] = {"settings": asdict(case)}
                for profile in ("baseline", "road_aware"):
                    result = run_case(bng, car, road, anchor, footprint, config, case, args.start_speed,
                                      case_name=name, profile=profile, log=log)
                    results[name][profile] = result
                    summary = result["summary"]
                    log.metrics[name][profile] = summary
                    print(f"{name} / {profile}: clearance={summary['min_road_edge_clearance_m']}, "
                          f"path ticks={summary['return_path_ticks']}, "
                          f"right-lane hold={summary['first_right_lane_hold_s']}, "
                          f"fallbacks={sum(summary['solver_fallbacks'].values())}", flush=True)
        finally:
            if bng.process is not None:
                bng.close()
            else:
                bng.disconnect()
    report = {"level": LEVEL, "road_id": road.road_id, "requested_speed_m_s": args.start_speed,
              "footprint": asdict(footprint), "cases": results}
    log.write_report(report, args.output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beamng-home", type=Path, required=True)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--case", choices=(*CASES, "all"), default="left_edge")
    parser.add_argument("--start-speed", type=float, default=11.0, help="Requested launch speed in m/s")
    parser.add_argument("--edge-margin", type=float, default=0.25, help="Map uncertainty margin in m")
    parser.add_argument("--output", type=Path, help="Also export the full JSON report to this path")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR, help="Parent directory for per-run artifacts")
    args = parser.parse_args()
    if not MIN_MODEL_SPEED <= args.start_speed <= MAX_MODEL_SPEED:
        parser.error(f"--start-speed must be within {MIN_MODEL_SPEED:g}–{MAX_MODEL_SPEED:g} m/s")
    if not math.isfinite(args.edge_margin) or args.edge_margin < 0:
        parser.error("--edge-margin must be finite and nonnegative")

    settings = {"level": LEVEL, "vehicle": "etk800", "case": args.case,
                "requested_start_speed_m_s": args.start_speed, "edge_margin_m": args.edge_margin,
                "sample_period_s": CONTROL_PERIOD}
    with RunTelemetry(args.log_dir, "road-recovery", settings) as log:
        print(f"Run artifacts: {log.directory.resolve()}", flush=True)
        run_comparison(args, log)


if __name__ == "__main__":
    main()
