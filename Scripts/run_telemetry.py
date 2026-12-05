"""Write incremental telemetry for BeamNG test runs."""

from __future__ import annotations

import csv
import json
import math
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from controller import Command, VehicleState
    from controller.planner import TrajectorySample


DEFAULT_LOG_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "runs"
TIMING = ("case", "profile", "tick", "sim_time_s", "elapsed_s")
SAMPLE_FIELDS = (
    *TIMING, "phase", "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "heading_deg",
    "lead_x_m", "lead_y_m", "lead_z_m",
    "lead_vx_m_s", "lead_vy_m_s", "lead_heading_deg", "lead_forward_speed_m_s",
    "relative_longitudinal_m", "relative_lateral_m", "lineup_phase", "pit_entry",
    "controller_mode", "control_route", "road_edge_guard", "road_edge_limit_m", "road_edge_margin_m",
    "forward_speed_m_s", "yaw_rate_deg_s", "sideslip_deg", "steering", "throttle", "brake", "parking_brake",
    "heading_error_deg", "cross_track_m", "lane_status", "preview_length_m", "covered_prediction_steps",
    "clearance_m", "right_lane_error_m", "used_path", "planner_failure", "fallback_reason", "controller_ms",
    "recovery_elapsed_s", "recovery_control", "road_reference", "road_reference_age_s",
    "road_x_m", "road_y_m", "road_heading_deg",
    "road_half_width_m", "yaw_stability_limit_deg_s", "heading_stability_limit_deg", "stability_hold_s",
    "recovery_timeout_s",
    "reference_x_m", "reference_y_m", "reference_heading_deg", "reference_curvature_1_m", "reference_speed_m_s",
)


class RunTelemetry:
    """Keep samples and transitions available while the simulator is running."""

    def __init__(self, root: Path, name: str, settings: dict) -> None:
        self._files = ExitStack()
        self._streams: dict[tuple[str, str], tuple[int, float, str]] = {}
        self.metrics: dict = {}
        self.checks_passed: bool | None = None
        self.interrupted = False
        start = datetime.now(timezone.utc)
        self.directory = root / f"{start:%Y%m%dT%H%M%SZ}-{name}-{uuid4().hex[:12]}"
        self.directory.mkdir(parents=True)
        self._metadata = {"schema_version": 1, "run_id": self.directory.name, "test": name,
                          "started_at_utc": start.isoformat(), "settings": settings}

    def __enter__(self) -> RunTelemetry:
        with ExitStack() as opened:
            self._samples_file = opened.enter_context((self.directory / "samples.csv").open(
                "w", newline="", encoding="utf-8", buffering=1,
            ))
            self._transitions_file = opened.enter_context((self.directory / "transitions.csv").open(
                "w", newline="", encoding="utf-8", buffering=1,
            ))
            self._samples = csv.DictWriter(self._samples_file, SAMPLE_FIELDS)
            self._transitions = csv.DictWriter(self._transitions_file, (*TIMING, "from_phase", "to_phase", "reason"))
            self._samples.writeheader()
            self._transitions.writeheader()
            self._write_summary("running")
            self._files = opened.pop_all()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if exc is None:
                self._write_summary("interrupted" if self.interrupted else "completed")
            else:
                status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
                self._write_summary(status, error={"type": exc_type.__name__, "message": str(exc)})
        finally:
            self._files.close()

    def _write_summary(self, status: str, **details) -> None:
        summary = {**self._metadata, "status": status,
                   "sample_count": sum(count for count, _, _ in self._streams.values()),
                   "checks_passed": self.checks_passed, "metrics": self.metrics, **details}
        if status != "running":
            summary["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        path = self.directory / "summary.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(path)

    def write_report(self, report: dict, output: Path | None = None) -> None:
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        path = self.directory / "report.json"
        path.write_text(payload, encoding="utf-8")
        if output is not None and output.resolve() != path.resolve():
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(payload, encoding="utf-8")

    def record(
        self, state: VehicleState, command: Command | None, *, z: float, yaw_rate: float, phase: str,
        case: str, profile: str, reference: TrajectorySample | None = None, reason: str = "",
        lead_position: tuple[float, float, float] | None = None, **details,
    ) -> None:
        stream = case, profile
        tick, start, previous = self._streams.get(stream, (0, state.time, ""))
        timing = {"case": case, "profile": profile, "tick": tick,
                  "sim_time_s": state.time, "elapsed_s": state.time - start}
        row = {**timing, "phase": phase, "x_m": state.x, "y_m": state.y, "z_m": float(z),
               "vx_m_s": state.vx, "vy_m_s": state.vy, "heading_deg": math.degrees(state.heading),
               "forward_speed_m_s": state.forward_speed, "yaw_rate_deg_s": math.degrees(yaw_rate),
               "sideslip_deg": math.degrees(state.sideslip()), **details}
        if lead_position is not None:
            row.update(lead_x_m=lead_position[0], lead_y_m=lead_position[1], lead_z_m=lead_position[2])
        if command is not None:
            row.update(steering=float(command.steering), throttle=float(command.throttle),
                       brake=float(command.brake), parking_brake=float(command.parkingbrake))
        if reference is not None:
            row.update(reference_x_m=reference.x, reference_y_m=reference.y,
                       reference_heading_deg=math.degrees(reference.heading),
                       reference_curvature_1_m=reference.curvature, reference_speed_m_s=reference.target_speed)
        self._samples.writerow(row)
        if phase != previous:
            self._transitions.writerow({**timing, "from_phase": previous, "to_phase": phase, "reason": reason})
        self._streams[stream] = tick + 1, start, phase
