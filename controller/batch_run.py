#!/usr/bin/env python3
"""Run multiple trials for a controller configuration."""

import argparse
import subprocess
import sys
from pathlib import Path


def run_trial(config_path: str, output_dir: Path, trial_num: int, recovery: str = "pd", 
              lineup: str = "pure_pursuit", manual: bool = False) -> bool:
    """Run a single trial via run_trials.py."""
    import tempfile
    import yaml
    
    # Load base config
    with open(config_path) as f:
        data = yaml.safe_load(f)
    
    data["recovery_controller"] = "pd"  # Force PD to avoid MPC deps
    data["lineup_controller"] = "stanley" if "stanley" in str(config_path) else "pure_pursuit"
    data["manual"] = manual
    data["replay_on_reset"] = False
    
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        import yaml as yaml_lib
        yaml_lib.safe_dump(data, f)
        temp_config = f.name
    
    output_subdir = Path(f"results/{Path(config_path).stem}/trial_{trial_num:03d}")
    output_subdir.parent.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        sys.executable, "-m", "Scripts.run_trials",
        temp_config,
        "--headless",
    ]
    
    try:
        result = subprocess.run(cmd, cwd="D:\\UW Madison\\CS 580\\Final Project\\Autonomous-PITMAN",
                                capture_output=True, text=True, timeout=300)
        print(f"Trial {trial_num}: {'PASS' if result.returncode == 0 else 'FAIL'}")
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print(f"Trial {trial_num}: TIMEOUT")
        return False
    except Exception as e:
        print(f"Trial {trial_num}: ERROR - {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Run batch trials for controller comparison")
    parser.add_argument("--config", type=str, default="Configs/jv_hw_2_pit.yaml")
    parser.add_argument("--trials", type=int, default=10, help="Number of trials per controller")
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()
    
    print(f"Running {args.trials} trials...")
    for i in range(1, args.trials + 1):
        run_trial(args.config, Path("results"), i)
    
    print("Done.")


if __name__ == "__main__":
    main()