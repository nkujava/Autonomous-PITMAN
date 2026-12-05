"""Publish lane observations from a standalone one-car Johnson Valley scenario."""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from beamngpy import BeamNGpy, Scenario, Vehicle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controller import VehicleState
from controller.lane_geometry import PREVIEW_METERS, PUBLISH_PERIOD, LanePublisher, RoadStrip


LEVEL = "johnson_valley"
ROAD_ID = "34fb0522-b2a4-476e-966d-8706a72605c5"
ANCHOR = (1747.212035, -2987.20886, 105.7901)
HOST = "127.0.0.1"


def read_paint(home: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read white edge and yellow divider decal segments from the stock level."""
    lines = {"white": [], "yellow": []}
    with ZipFile(home / "content" / "levels" / f"{LEVEL}.zip") as archive:
        for name in archive.namelist():
            if not name.endswith("items.level.json"):
                continue
            for line in archive.read(name).splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                if item.get("class") != "DecalRoad":
                    continue
                material = item.get("material", "")
                for color, segments in lines.items():
                    if material.startswith(f"m_line_{color}"):
                        nodes = [node[:3] for node in item.get("nodes", [])]
                        segments.extend(zip(nodes, nodes[1:]))
    paint = {}
    for color, segments in lines.items():
        if not segments:
            raise RuntimeError(f"The stock {LEVEL} map has no readable {color} paint segments.")
        endpoints = np.array(segments)
        start = endpoints[:, 0]
        paint[color] = start, endpoints[:, 1] - start
    return paint


def verify_paint(home: Path, road: RoadStrip, anchor: float) -> list[dict]:
    """Compare the live road cross sections against nearby parallel paint decals."""
    paint = read_paint(home)
    measurements = []
    for offset in range(-30, 31, 5):
        section, tangent = road.section_at(anchor + offset)
        normal = -tangent[1], tangent[0]
        errors = {}
        for edge, color in (("left", "white"), ("middle", "yellow"), ("right", "white")):
            target = np.array(getattr(section, edge))
            start, delta = paint[color]
            length = np.linalg.norm(delta[:, :2], axis=1)
            fraction = np.sum((target[:2] - start[:, :2]) * delta[:, :2], axis=1)
            fraction /= np.maximum(length**2, 1e-8)
            difference = start + delta * np.clip(fraction, 0, 1)[:, None] - target
            distance = np.linalg.norm(difference[:, :2], axis=1)
            valid = ((length > 1) & (np.abs(delta[:, :2] @ tangent) >= 0.99 * length)
                     & (np.abs(difference[:, 2]) < 0.7) & (distance <= 1.0))
            if not valid.any():
                raise RuntimeError(f"No matching {color} paint for {edge} at {offset:+} m.")
            nearest = np.argmin(np.where(valid, distance, np.inf))
            error = abs(float(difference[nearest, :2] @ normal))
            if error > 0.30:
                raise RuntimeError(f"Map {edge} differs from its paint by {error:.2f} m at {offset:+} m.")
            errors[edge] = error
        measurements.append({"station_offset_m": offset, "lateral_errors_m": errors})
    return measurements


def sample_pose(
    bng: BeamNGpy, car: Vehicle, publisher: LanePublisher, station: float, lateral: float,
) -> list[dict]:
    section, (tx, ty) = publisher.road.section_at(station)
    x, y, z = section.middle
    yaw = math.atan2(ty, tx) + math.pi / 2
    rotation = 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)
    if not car.teleport((x - ty * lateral, y + tx * lateral, z + 0.15), rotation, safe_spawn=False):
        raise RuntimeError("Could not position the parked observation car.")
    car.control(throttle=0.0, brake=1.0, parkingbrake=1.0)
    bng.control.step(30)
    frames = []
    for _ in range(9):
        car.sensors.poll("state")
        state = VehicleState.from_beamng(car.state)
        observation = publisher.publish(state, z=car.state["pos"][2])
        if observation is not None:
            frames.append(asdict(observation))
        bng.control.step(3)
    return frames


def load_surveyed_road(bng: BeamNGpy) -> tuple[RoadStrip, float, str, dict]:
    network = bng.scenario.get_road_network(include_edges=False, drivable_only=True)
    for road_id, meta in network.items():
        if str(meta.get("persistentId", "")).strip("{}").lower() == ROAD_ID:
            break
    else:
        raise RuntimeError("The surveyed Johnson Valley road ID was absent from the live map.")
    if str(meta.get("oneWay")).lower() in ("true", "1", "1.0"):
        raise RuntimeError("The surveyed road is marked one-way in this map version.")
    road = RoadStrip(ROAD_ID, bng.scenario.get_road_edges(road_id))
    anchor = road.project(ANCHOR)
    if anchor is None or anchor < PREVIEW_METERS or anchor + PREVIEW_METERS >= road.length:
        raise RuntimeError("The live road does not contain the surveyed 60 m strip.")
    return road, anchor, road_id, meta


def run_probe(bng: BeamNGpy, car: Vehicle, home: Path) -> dict:
    road, anchor, road_id, meta = load_surveyed_road(bng)
    paint_measurements = verify_paint(home, road, anchor)

    bng.control.pause()
    bng.settings.set_deterministic(60)
    box = car.get_bbox()
    width = math.dist(box["front_bottom_left"], box["front_bottom_right"])
    publisher = LanePublisher(road, verified_start=anchor - PREVIEW_METERS,
                              verified_end=anchor + PREVIEW_METERS, vehicle_width=width)
    cases = {}
    for name, station_offset, lateral, expected, length in (
        ("left", 0.0, 2.0, "left", 30.0),
        ("divider", 0.0, 0.0, "straddling", 30.0),
        ("right", 0.0, -2.0, "right", 30.0),
        ("near_end", 20.0, -2.0, "right", 10.0),
        ("outside_coverage", 32.0, -2.0, "unknown", 0.0),
    ):
        if anchor + station_offset > road.length:
            raise RuntimeError("The road ends before the outside-coverage probe pose.")
        frames = sample_pose(bng, car, publisher, anchor + station_offset, lateral)
        if not frames or any(frame["status"] != expected for frame in frames):
            raise RuntimeError(f"{name}: expected {expected}, got {[frame['status'] for frame in frames]}.")
        observed_tick_intervals = [b["time"] - a["time"] for a, b in zip(frames, frames[1:])]
        if len(frames) != 5 or any(abs(gap - PUBLISH_PERIOD) > 0.002 for gap in observed_tick_intervals):
            raise RuntimeError(f"{name}: expected 10 Hz publication, got intervals {observed_tick_intervals}.")
        measured = frames[-1]["preview_length_m"]
        if abs(measured - length) > 0.35:
            raise RuntimeError(f"{name}: expected a {length:.1f} m preview, got {measured:.2f} m.")
        print(f"{name}: {expected}, {measured:.2f} m preview, {len(frames)} frames at 10 Hz", flush=True)
        cases[name] = frames
    return {"level": LEVEL, "road_id": ROAD_ID, "beamng_road_id": road_id,
            "beamng_lane_metadata": {key: meta.get(key) for key in ("oneWay", "autoLanes", "lanesLeft", "lanesRight")},
            "vehicle_width_m": width, "paint_checks": paint_measurements, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beamng-home", type=Path, required=True, help="BeamNG.tech installation root")
    parser.add_argument("--headless", action="store_true", help="Run without a simulator window")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON observations and validation results")
    args = parser.parse_args()
    home = args.beamng_home.resolve()
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
    with TemporaryDirectory(prefix="lane-preview-", ignore_cleanup_errors=True) as user_path:
        bng = BeamNGpy(HOST, port, home=str(home), user=user_path, headless=args.headless, socket_timeout=120)
        try:
            print(f"Starting a dedicated BeamNG.tech instance for {LEVEL}.", flush=True)
            bng.open()
            if bng.process is None:
                raise RuntimeError("Expected a dedicated BeamNG.tech process.")
            car = Vehicle("observation_car", model="etk800")
            scenario = Scenario(LEVEL, "lane_preview_probe")
            scenario.add_vehicle(car, pos=ANCHOR)
            scenario.make(bng)
            bng.scenario.load(scenario, precompile_shaders=False)
            bng.scenario.start()
            report = run_probe(bng, car, home)
        finally:
            if bng.process is not None:
                bng.close()
            else:
                bng.disconnect()
    worst = max(max(row["lateral_errors_m"].values()) for row in report["paint_checks"])
    print(f"Largest lateral difference from paint: {worst:.3f} m.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
