"""Sweep pursuer PIT controllers across lead-vehicle variants in one BeamNG session.

Each trial reloads the scenario, optionally swaps the lead vehicle model and/or
route speed, runs a PIT attempt with a chosen line-up/recovery controller, then
records whether the lead was stopped and how much damage the pursuer took.

Runs headless by default, deterministically (``realtime=False``), with no camera
or replay capture, so it is the low-overhead way to gather success-rate and
damage statistics.
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import yaml
from beamngpy import BeamNGpy, Scenario
from beamngpy.sensors import Damage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Scripts.run_trials import TrialConfig, find_beamng_home, stage_scenario  # noqa: E402
from controller.metrics import MetricsCollector, MetricsSink  # noqa: E402
from controller.pit_trial import run_pit_trial  # noqa: E402

DEFAULT_BATCH = ROOT / "Configs" / "batch_jv_hw_2.yaml"
LEAD_NAME = "lead"
PURSUER_NAME = "pursue"


class CaptureSink(MetricsSink):
    """Keep the most recent trial summary in memory instead of writing files."""

    def __init__(self) -> None:
        self.summary: dict[str, float] = {}

    def write_trial(self, trial) -> None:
        self.summary = dict(trial.summary)

    def close(self) -> None:
        pass


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(name))


def build_variant_prefab(base: Path, variant: dict, out: Path) -> Path:
    """Copy a prefab, swapping the lead's model and/or start pose when given."""
    lines = [ln for ln in base.read_text(encoding="utf-8").splitlines() if ln.strip()]
    objects = [json.loads(ln) for ln in lines]
    for obj in objects:
        if obj.get("name") != LEAD_NAME:
            continue
        for key in ("jbeam", "partConfig", "color", "paints", "licenseText"):
            if variant.get(key) is not None:
                obj[key] = variant[key]
        for key in ("position", "rotationMatrix"):
            if variant.get(key) is not None:
                obj[key] = variant[key]
    out.write_text("\n".join(json.dumps(obj) for obj in objects) + "\n", encoding="utf-8")
    return out


def _lead_setup_run(scenario: str):
    import runpy

    for candidate in (
        ROOT / "Scenarios" / scenario / "drive_to_southern_highway.py",
        ROOT / "Scenarios" / "jv_hw_1" / "drive_to_southern_highway.py",
    ):
        if candidate.is_file():
            return runpy.run_path(str(candidate))["run"]
    raise FileNotFoundError(f"No drive_to_southern_highway.py found for scenario {scenario!r}.")


def configure_environment(batch: dict) -> None:
    """Apply optional process-wide tweaks the head-to-head runs relied on."""
    if batch.get("road_total_width") is not None:
        import controller.pit_trial as pit_trial

        pit_trial.ROAD_TOTAL_WIDTH = float(batch["road_total_width"])
        print(f"ROAD_TOTAL_WIDTH = {pit_trial.ROAD_TOTAL_WIDTH:g} m "
              "(shoulder use enabled)", flush=True)
    if batch.get("lead_centerline"):
        from beamngpy.api.vehicle.ai import AIApi

        original = AIApi.drive_using_waypoints

        def centered(self, *args, **kwargs):
            kwargs["drive_in_lane"] = False
            return original(self, *args, **kwargs)

        AIApi.drive_using_waypoints = centered
        print("Lead AI drive_in_lane forced OFF (rides road centerline)", flush=True)


def _part_damage_sum(part_damage) -> float | None:
    if not isinstance(part_damage, dict):
        return None
    total = 0.0
    seen = False
    for value in part_damage.values():
        if isinstance(value, (int, float)):
            total += float(value)
            seen = True
        elif isinstance(value, dict):
            for nested in value.values():
                if isinstance(nested, (int, float)):
                    total += float(nested)
                    seen = True
    return total if seen else None


def read_damage(vehicle) -> dict:
    vehicle.sensors.poll("damage")
    data = dict(vehicle.sensors["damage"])
    return {
        "total": data.get("damage"),
        "part_sum": _part_damage_sum(data.get("part_damage")),
    }


def run_one(
    beamng: BeamNGpy,
    user_folder: Path,
    batch: dict,
    controller: dict,
    lead_variant: dict,
    repeat: int,
    index: int,
    sandbox: Path,
) -> dict:
    scenario_name = batch["scenario"]
    level = batch.get("level", "johnson_valley")
    lead_setup = _lead_setup_run(scenario_name)
    lead_step = lead_variant.get("lead_start_mph", batch.get("lead_start_mph"))
    route_speed_mph = float(
        lead_variant.get("route_speed_mph", batch.get("route_speed_mph", 50.0))
    )
    timeout = float(controller.get("timeout_s", batch.get("timeout_s", 120.0)))

    record = {
        "controller": controller["name"],
        "lineup_controller": controller.get("lineup_controller", "pure_pursuit"),
        "recovery_controller": controller.get("recovery_controller", "pd"),
        "side": controller.get("side", 1),
        "lead_variant": lead_variant["name"],
        "route_speed_mph": route_speed_mph,
        "repeat": repeat,
    }

    prefab_out = sandbox / f"variant_{index}.prefab.json"
    build_variant_prefab(Path(batch.get("prefab", ROOT / "Scenarios" / scenario_name / f"{scenario_name}.prefab.json")),
                         lead_variant, prefab_out)
    name = _safe(f"batch_{scenario_name}_{index}")
    config = TrialConfig(
        scenario=scenario_name,
        trials=1,
        pipeline=["cleanup", "setup", "run"],
        level=level,
        prefab=prefab_out,
        player_vehicle=PURSUER_NAME,
        script=ROOT / "Scenarios" / scenario_name / "pit.py",
    )
    scenario_path = stage_scenario(user_folder, config, name)

    scenario = Scenario(level, name, path=scenario_path)
    beamng.scenario.load(scenario, precompile_shaders=False)
    beamng.scenario.start()
    try:
        lead = scenario.vehicles[LEAD_NAME]
        pursuer = scenario.vehicles[PURSUER_NAME]
        for vehicle, tag in ((pursuer, "pursuer"), (lead, "lead")):
            vehicle.sensors.attach("damage", Damage())
        if lead_step is not None:
            lead.set_velocity(float(lead_step) * 0.44704, dt=1.0)
        lead_setup(beamng, scenario, repeat, speed_limit_mph=route_speed_mph)

        sink = CaptureSink()
        collector = MetricsCollector([sink])
        overrides = dict(controller.get("pit_overrides") or {})
        overrides.setdefault("side", record["side"])
        machine = run_pit_trial(
            beamng, lead, pursuer,
            pit_config=batch.get("pit_config"),
            recovery_controller=record["recovery_controller"],
            lineup_controller=record["lineup_controller"],
            lineup_mpc_max_speed=controller.get(
                "lineup_mpc_max_speed", batch.get("lineup_mpc_max_speed")),
            recovery_mpc_max_speed=controller.get(
                "recovery_mpc_max_speed", batch.get("recovery_mpc_max_speed")),
            metrics_collector=collector,
            timeout=timeout,
            **overrides,
        )
        record["pit_success"] = sink.summary.get("pit_success")
        record["pit_attempts"] = sink.summary.get("pit_attempts")
        record["lead_final_speed_mph"] = sink.summary.get("lead_final_speed_mph")
        record["recovery_settle_time_s"] = sink.summary.get("recovery_settle_time_s")
        record["final_state"] = machine.state.value
        record["transitions"] = len(machine.transitions)
        pursuer_damage = read_damage(pursuer)
        record["pursuer_damage"] = pursuer_damage.get("total")
        record["pursuer_part_damage_sum"] = pursuer_damage.get("part_sum")
        record["lead_damage"] = read_damage(lead).get("total")
    finally:
        try:
            beamng.scenario.stop()
        except Exception:  # noqa: BLE001 - stop is best-effort across versions
            pass
    return record


def _stats(records: list[dict]) -> dict:
    if not records:
        return {"n": 0}
    success = [1.0 if float(r.get("pit_success") or 0.0) >= 0.5 else 0.0 for r in records]
    damage = [r["pursuer_damage"] for r in records if r.get("pursuer_damage") is not None]
    attempts = [r["pit_attempts"] for r in records if r.get("pit_attempts") is not None]
    settle = [r["recovery_settle_time_s"] for r in records if r.get("recovery_settle_time_s") is not None]
    lead_speed = [r["lead_final_speed_mph"] for r in records if r.get("lead_final_speed_mph") is not None]
    return {
        "n": len(records),
        "success_rate": mean(success),
        "pursuer_damage_mean": mean(damage) if damage else None,
        "pursuer_damage_min": min(damage) if damage else None,
        "pursuer_damage_max": max(damage) if damage else None,
        "pit_attempts_mean": mean(attempts) if attempts else None,
        "recovery_settle_time_mean": mean(settle) if settle else None,
        "lead_final_speed_mph_mean": mean(lead_speed) if lead_speed else None,
    }


def summarise(records: list[dict]) -> dict:
    by_controller: dict[str, list[dict]] = defaultdict(list)
    by_combo: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        by_controller[record["controller"]].append(record)
        by_combo[(record["controller"], record["lead_variant"])].append(record)
    return {
        "by_controller": {k: _stats(v) for k, v in sorted(by_controller.items())},
        "by_controller_lead": {
            f"{c}/{l}": _stats(v) for (c, l), v in sorted(by_combo.items())
        },
    }


def write_results(output: Path, records: list[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    summary = summarise(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    columns = [
        "controller", "lineup_controller", "recovery_controller", "side",
        "lead_variant", "route_speed_mph", "repeat", "pit_success", "pit_attempts",
        "lead_final_speed_mph", "recovery_settle_time_s", "pursuer_damage",
        "pursuer_part_damage_sum", "lead_damage", "final_state", "transitions",
    ]
    lines = [",".join(columns)]
    for record in records:
        lines.append(",".join(str(record.get(c, "")) for c in columns))
    (output / "results.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep PIT controllers across lead variants.")
    parser.add_argument("config", type=Path, nargs="?", default=DEFAULT_BATCH,
                        help="Batch YAML (default: Configs/batch_jv_hw_1.yaml)")
    parser.add_argument("--beamng-home", type=Path, help="BeamNG.tech install directory")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--gui", dest="headless", action="store_false")
    parser.add_argument("--repeats", type=int, help="Override the per-combo repeat count")
    parser.add_argument("--timeout", type=float, help="Override the per-trial timeout seconds")
    parser.add_argument("--only-controller", action="append", help="Run only these controller names")
    parser.add_argument("--only-lead", action="append", help="Run only these lead variant names")
    parser.add_argument("--limit", type=int, help="Stop after this many trials (smoke test)")
    parser.add_argument("--output", type=Path, help="Output directory")
    args = parser.parse_args()

    batch = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(batch, dict):
        parser.error("Batch config must be a mapping.")
    configure_environment(batch)
    controllers = batch.get("controllers") or []
    leads = batch.get("lead_variants") or []
    if args.only_controller:
        controllers = [c for c in controllers if c["name"] in args.only_controller]
    if args.only_lead:
        leads = [l for l in leads if l["name"] in args.only_lead]
    if not controllers or not leads:
        parser.error("No controllers or lead variants selected.")
    repeats = args.repeats if args.repeats is not None else int(batch.get("repeats", 1))
    if args.timeout is not None:
        batch["timeout_s"] = args.timeout

    output = args.output or (
        ROOT / "artifacts" / "batches"
        / f"{_safe(args.config.stem)}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    home = find_beamng_home(args.beamng_home)

    records: list[dict] = []
    index = 0
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    with TemporaryDirectory(prefix="pitman-batch-", ignore_cleanup_errors=True) as temp:
        sandbox = Path(temp).resolve()
        beamng = BeamNGpy("127.0.0.1", port, home=str(home), user=str(sandbox),
                          headless=args.headless, socket_timeout=240)
        try:
            beamng.open()
            user_folder = Path(beamng.user_with_version).resolve()
            for controller in controllers:
                for lead_variant in leads:
                    for repeat in range(1, repeats + 1):
                        if args.limit is not None and len(records) >= args.limit:
                            break
                        index += 1
                        label = (f"[{controller['name']} | {lead_variant['name']} | "
                                 f"rep {repeat}/{repeats}]")
                        print(f"\n=== {label} ===", flush=True)
                        try:
                            record = run_one(beamng, user_folder, batch, controller,
                                             lead_variant, repeat, index, sandbox)
                        except Exception as error:  # noqa: BLE001 - keep sweeping
                            print(f"  FAILED: {error}", flush=True)
                            record = {
                                "controller": controller["name"],
                                "lead_variant": lead_variant["name"],
                                "repeat": repeat,
                                "error": repr(error),
                            }
                        records.append(record)
                        write_results(output, records)
                        print(f"  -> {record}", flush=True)
                    if args.limit is not None and len(records) >= args.limit:
                        break
                if args.limit is not None and len(records) >= args.limit:
                    break
        finally:
            beamng.close()

    write_results(output, records)
    summary = summarise(records)
    print("\n=== Per controller ===", flush=True)
    for name, stats in summary["by_controller"].items():
        print(f"  {name}: {json.dumps(stats)}", flush=True)
    print(f"\nResults: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
