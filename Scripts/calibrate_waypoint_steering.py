"""Collect steering-response data from one car on the BeamNG test pad."""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from beamngpy import BeamNGpy, Scenario, Vehicle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Scripts.run_mpc_recovery import (  # noqa: E402
    CONTROL_PERIOD, HOST, LEVEL, STEPS_PER_SECOND, VEHICLE_MODEL, VEHICLE_PART_CONFIG, _apply, _poll,
)
from controller import Command  # noqa: E402
from controller.mpc_recovery import _prediction_model  # noqa: E402
from controller.pit_state_machine import YawRateEstimator  # noqa: E402


LAUNCH_SPEEDS = (12.0, 17.0, 22.0, 26.0, 30.0, 33.0)
STEERING_SEQUENCE = ((0.0, 5), (0.045, 3), (0.0, 6), (-0.045, 3), (0.0, 6),
                     (-0.065, 5), (0.0, 7), (0.065, 5), (0.0, 8))


def sample_pulses(bng: BeamNGpy, car: Vehicle, launch_speed: float, direction: int) -> list[dict]:
    if not car.teleport((0.0, 0.0, 0.25), (0.0, 0.0, 0.0, 1.0)):
        raise RuntimeError("Could not reset the car on the test pad.")
    car.set_shift_mode("realistic_automatic")
    car.control(steering=0.0, throttle=0.0, brake=0.0, parkingbrake=0.0)
    bng.control.step(STEPS_PER_SECOND)
    car.set_velocity(launch_speed, dt=1.0)
    bng.control.step(STEPS_PER_SECOND)
    yaw = YawRateEstimator()
    state = _poll(car)
    yaw.update(state)
    rows = []
    previous_steering = 0.0
    for amplitude, count in STEERING_SEQUENCE + ((0.0, 1),):
        steering = direction * amplitude
        for _ in range(count):
            rows.append({"time": state.time, "speed": state.forward_speed,
                         "lateral_speed": -state.vx * state.hy + state.vy * state.hx,
                         "yaw_rate": yaw.rate, "steering": steering, "previous_steering": previous_steering})
            state = _apply(bng, car, yaw, Command(steering=steering))
            previous_steering = steering
    return rows


def fit_response(runs: list[dict]) -> list[dict]:
    """Fit lateral speed and yaw rate. Validate on the opposite pulse sequence."""
    knots = []
    for launch_speed in LAUNCH_SPEEDS:
        sequences = [run["samples"] for run in runs if run["launch_speed"] == launch_speed]
        inputs, outputs = [], []
        for sequence in sequences:
            inputs.append(np.array([[r[k] for k in ("lateral_speed", "yaw_rate", "previous_steering", "steering")]
                                    for r in sequence[:-1]]))
            outputs.append(np.array([[r["lateral_speed"], r["yaw_rate"]] for r in sequence[1:]]))
        speed = float(np.median([row["speed"] for sequence in sequences for row in sequence]))
        a, b = _prediction_model(speed)
        original = np.array([a[3, 2], a[3, 3], 0.0, b[3, 0]])
        measured_error, baseline_error = [], []
        for train, holdout in ((0, 1), (1, 0)):
            fit, _, _, _ = np.linalg.lstsq(inputs[train], outputs[train], rcond=None)
            measured_error.extend((inputs[holdout] @ fit - outputs[holdout])[:, 1])
            baseline_error.extend(inputs[holdout] @ original - outputs[holdout][:, 1])
        fit, _, rank, _ = np.linalg.lstsq(np.vstack(inputs), np.vstack(outputs), rcond=None)
        if rank != 4 or max(abs(np.linalg.eigvals(fit.T[:, :2]))) >= 1.0:
            raise RuntimeError(f"Could not fit stable lateral dynamics near {speed:.1f} m/s.")
        knots.append({"speed": speed, "rows": fit.T.tolist(),
                      "held_out_yaw_rmse_deg_s": math.degrees(float(np.sqrt(np.mean(np.square(measured_error))))),
                      "original_yaw_rmse_deg_s": math.degrees(float(np.sqrt(np.mean(np.square(baseline_error)))))})
    return knots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beamng-home", type=Path, required=True)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
    runs = []
    with TemporaryDirectory(prefix="waypoint-steering-", ignore_cleanup_errors=True) as user:
        bng = BeamNGpy(HOST, port, home=str(args.beamng_home.resolve()), user=user,
                       headless=args.headless, socket_timeout=120)
        try:
            print("Starting the single-car steering calibration.", flush=True)
            bng.open()
            if bng.process is None:
                raise RuntimeError("Expected a dedicated BeamNG.tech process.")
            car = Vehicle("calibration_car", model=VEHICLE_MODEL, part_config=VEHICLE_PART_CONFIG)
            scenario = Scenario(LEVEL, "waypoint_steering_calibration")
            scenario.add_vehicle(car, pos=(0.0, 0.0, 0.0))
            scenario.make(bng)
            bng.scenario.load(scenario, precompile_shaders=False)
            bng.scenario.start()
            bng.control.pause()
            bng.settings.set_deterministic(STEPS_PER_SECOND)
            for speed in LAUNCH_SPEEDS:
                for direction in (1, -1):
                    rows = sample_pulses(bng, car, speed, direction)
                    if not all(math.isfinite(value) for row in rows for value in row.values()):
                        raise RuntimeError("The car returned non-finite calibration telemetry.")
                    runs.append({"launch_speed": speed, "direction": direction, "samples": rows})
                print(f"Recorded mirrored pulses at launch speed {speed:g} m/s.", flush=True)
        finally:
            if bng.process is not None:
                bng.close()
            else:
                bng.disconnect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"period_s": CONTROL_PERIOD, "runs": runs, "speed_knots": fit_response(runs)}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Telemetry at {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
