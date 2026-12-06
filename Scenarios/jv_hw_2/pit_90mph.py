"""Experimental 90 mph JV HW 2 PIT trial with extended LINE_UP MPC speed."""

import runpy
from pathlib import Path

SCENARIOS = Path(__file__).resolve().parents[1]
_route = runpy.run_path(
    str(SCENARIOS / "jv_hw_1" / "drive_to_southern_highway.py"),
)["run"]
_make_run = runpy.run_path(str(SCENARIOS / "jv_hw_1" / "pit.py"))["make_run"]


def _start_fast_lead(beamng, scenario, trial):
    _route(beamng, scenario, trial, speed_limit_mph=90.0)


run = _make_run(
    _start_fast_lead,
    timeout_seconds=45.0,
    lineup_mpc_max_speed=44.0,
    recovery_mpc_max_speed=44.0,
)
