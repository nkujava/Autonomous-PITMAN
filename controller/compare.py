#!/usr/bin/env python3
"""Compare controller trial results from CSV/JSONL logs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


def load_csv_summary(path: Path) -> dict[str, float]:
    """Load trial summary from CSV file."""
    summary = {}
    if path.exists():
        with path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                for k, v in row.items():
                    try:
                        summary[k] = float(v)
                    except ValueError:
                        pass
    return summary


def load_jsonl_summary(path: Path) -> dict[str, float]:
    """Load trial summary from JSONL file."""
    summary = {}
    if path.exists():
        with path.open() as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if data.get("type") == "summary":
                        return data.get("summary", {})
                except json.JSONDecodeError:
                    continue
    return {}


def load_trial_dir(dir_path: Path) -> dict[str, float]:
    """Load trial summary from a trial directory (CSV or JSONL)."""
    # Try JSONL first
    for jsonl in dir_path.glob("*.jsonl"):
        return load_jsonl_summary(jsonl)
    # Fallback to CSV
    for csv_file in dir_path.glob("*_summary.csv"):
        return load_csv_summary(csv_file)
    return {}


def compare_controllers(controller_dirs: dict[str, Path]) -> None:
    """Compare multiple controller result directories."""
    results = {}
    for name, dir_path in controller_dirs.items():
        if not dir_path.exists():
            print(f"Warning: {dir_path} does not exist")
            continue
        # Load all trials in directory
        trials = []
        for trial_dir in dir_path.iterdir():
            if trial_dir.is_dir():
                summary = load_trial_dir(trial_dir)
                if summary:
                    trials.append(summary)
        if not trials:
            # Try loading files directly in the directory
            summary = load_trial_dir(dir_path)
            if summary:
                trials = [summary]
        results[name] = trials

    if not results:
        print("No valid trial data found")
        return

    # Compute aggregate statistics
    print("\n=== Controller Comparison ===\n")
    print(f"{'Metric':<35} {'Stanley':>12} {'Pure Pursuit':>12} {'MPC':>12}")
    print("-" * 75)

    metrics = [
        ("PIT Success Rate", "pit_success", "avg", "{:.1%}"),
        ("Avg PIT Attempts", "pit_attempts", "avg", "{:.1f}"),
        ("Avg Total Time (s)", "total_time_s", "avg", "{:.1f}"),
        ("Avg Recovery Settle (s)", "recovery_settle_time_s", "avg", "{:.1f}"),
        ("Lead Final Speed (mph)", "lead_final_speed_mph", "avg", "{:.1f}"),
        ("PIT Success Count", "pit_success", "sum", "{:.0f}"),
    ]

    for label, key, agg, fmt in metrics:
        row = f"{label:<35}"
        for name in ["Stanley", "Pure Pursuit", "MPC"]:
            trials = results.get(name, [])
            if trials:
                vals = [t.get(key, 0) for t in trials if key in t]
                if agg == "avg" and vals:
                    val = sum(vals) / len(vals)
                elif agg == "sum" and vals:
                    val = sum(vals)
                else:
                    val = 0
                row += f" {fmt.format(val):>12}"
            else:
                row += f" {'N/A':>12}"
        print(row)

    print(f"\nTrials per controller: { {k: len(v) for k, v in results.items()} }")


def main():
    parser = argparse.ArgumentParser(description="Compare controller trial results")
    parser.add_argument("results_dir", type=Path, help="Root directory with controller subdirs")
    parser.add_argument("--controllers", nargs="+", default=["Stanley", "Pure Pursuit", "MPC"],
                        help="Controller names (subdirectory names)")
    args = parser.parse_args()

    controller_dirs = {name: args.results_dir / name for name in args.controllers}
    compare_controllers(controller_dirs)


if __name__ == "__main__":
    main()
