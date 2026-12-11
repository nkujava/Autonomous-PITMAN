#!/usr/bin/env python3
"""Run comparison trials for all three controllers."""

import socket
import sys
import tempfile
import yaml
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(r"D:\UW Madison\CS 580\Final Project\Autonomous-PITMAN")
sys.path.insert(0, str(ROOT / "Scripts"))
sys.path.insert(0, str(ROOT))

import run_trials as rt
from beamngpy import BeamNGpy


def run_trial(controller_name: str, lineup_controller: str, recovery: str, output_dir: Path) -> dict:
    """Run a single trial and return summary metrics."""
    config_path = ROOT / "Configs" / "jv_hw_2_pit.yaml"
    data = yaml.safe_load((ROOT / "Configs" / "jv_hw_2_pit.yaml").read_text(encoding="utf-8"))
    data["recovery_controller"] = recovery
    data["lineup_controller"] = lineup_controller
    data["manual"] = False
    data["replay_on_reset"] = False

    import tempfile
    temp_config = Path(tempfile.mktemp(suffix='.yaml'))
    temp_config.write_text(yaml.safe_dump(data))

    try:
        config = rt.read_config(temp_config)
        home = rt.find_beamng_home(None)
        print(f"\n=== {controller_name} ===")
        print(f"  lineup_controller={lineup_controller}, recovery={recovery}", flush=True)

        with socket.socket() as listener:
            listener.bind((rt.HOST, 0))
            port = listener.getsockname()[1]

        with TemporaryDirectory(prefix=f"pitman_{controller_name}-") as temp:
            # Use a path without spaces for BeamNG sandbox
            sandbox = Path("D:/beamng_sandbox") / Path(temp).name
            sandbox.mkdir(parents=True, exist_ok=True)
            print(f"  Sandbox path: {sandbox}", flush=True)
            beamng = BeamNGpy(
                rt.HOST, port, home=str(home), user=str(sandbox), headless=True,
                socket_timeout=240,
            )
            try:
                beamng.open()
                user_folder = Path(beamng.user_with_version).resolve()
                name = f"pitman_{controller_name}"
                scenario_path = rt.stage_scenario(user_folder, config, name)
                scenario = rt.run_pipeline(beamng, config, name, scenario_path)
                return {"status": "complete", "controller": controller_name}
            finally:
                beamng.close()
    finally:
        temp_config.unlink(missing_ok=True)


def main():
    controllers = [
        ("PurePursuit", "pure_pursuit", "pd"),
        ("Stanley", "stanley", "pd"),
        ("MPC", "stanley", "mpc"),
    ]

    results = {}
    for name, lineup, recovery in controllers:
        result = run_trial(name, lineup, recovery, Path("results"))
        results[name] = result

    print("\n=== COMPARISON COMPLETE ===")
    for name, result in results.items():
        print(f"{name}: {result}")


if __name__ == "__main__":
    main()
