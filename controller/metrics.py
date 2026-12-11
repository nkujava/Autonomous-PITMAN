"""Universal, pluggable metrics and logging system for controller comparison."""

from __future__ import annotations

import csv
import json
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class MetricSample:
    """A single metric measurement at a point in time."""
    timestamp: float
    name: str
    value: float
    unit: str
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class TrialMetrics:
    """Aggregated metrics for a single trial."""
    trial_id: str
    start_time: float
    end_time: float | None = None
    samples: list[MetricSample] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, float] = field(default_factory=dict)

    def add_sample(self, name: str, value: float, unit: str, **tags) -> None:
        self.samples.append(MetricSample(
            timestamp=time.time() - self.start_time,
            name=name,
            value=value,
            unit=unit,
            tags=tags,
        ))

    def add_event(self, event_type: str, **data) -> None:
        self.events.append({
            "timestamp": time.time() - self.start_time,
            "type": event_type,
            **data,
        })


class MetricsSink(ABC):
    """Abstract base class for metrics output sinks."""

    @abstractmethod
    def write_trial(self, trial: TrialMetrics) -> None:
        pass

    @abstractmethod
    def close(self) -> None:
        pass


class CSVSink(MetricsSink):
    """Write metrics to CSV files (one per trial + summary)."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._files: dict[str, csv.writer] = {}

    def write_trial(self, trial: TrialMetrics) -> None:
        # Write samples CSV
        samples_file = self.output_dir / f"{trial.trial_id}_samples.csv"
        with samples_file.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_s", "name", "value", "unit", "tags_json"])
            for s in trial.samples:
                writer.writerow([
                    f"{s.timestamp:.3f}",
                    s.name,
                    f"{s.value:.6f}",
                    s.unit,
                    json.dumps(s.tags),
                ])

        # Write events CSV
        events_file = self.output_dir / f"{trial.trial_id}_events.csv"
        with events_file.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_s", "type", "data_json"])
            for e in trial.events:
                writer.writerow([
                    f"{e['timestamp']:.3f}",
                    e["type"],
                    json.dumps({k: v for k, v in e.items() if k != "timestamp" and k != "type"}),
                ])

        # Write summary JSON
        summary_file = self.output_dir / f"{trial.trial_id}_summary.json"
        with summary_file.open("w") as f:
            json.dump({
                "trial_id": trial.trial_id,
                "duration_s": trial.end_time - trial.start_time if trial.end_time else None,
                "summary": trial.summary,
            }, f, indent=2)

    def close(self) -> None:
        pass


class JSONLinesSink(MetricsSink):
    """Write metrics as JSON Lines (one JSON object per line)."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._file_handles: dict[str, Any] = {}

    def write_trial(self, trial: TrialMetrics) -> None:
        trial_file = self.output_dir / f"{trial.trial_id}.jsonl"
        with trial_file.open("w") as f:
            # Write metadata
            f.write(json.dumps({
                "type": "metadata",
                "trial_id": trial.trial_id,
                "start_time": trial.start_time,
                "end_time": trial.end_time,
            }) + "\n")

            # Write samples
            for s in trial.samples:
                f.write(json.dumps({
                    "type": "sample",
                    "timestamp": s.timestamp,
                    "name": s.name,
                    "value": s.value,
                    "unit": s.unit,
                    "tags": s.tags,
                }) + "\n")

            # Write events
            for e in trial.events:
                f.write(json.dumps({
                    "type": "event",
                    **e,
                }) + "\n")

            # Write summary
            f.write(json.dumps({
                "type": "summary",
                "summary": trial.summary,
            }) + "\n")

    def close(self) -> None:
        pass


class ConsoleSink(MetricsSink):
    """Print metrics to console in real-time."""

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        self._last_print: dict[str, float] = {}

    def write_trial(self, trial: TrialMetrics) -> None:
        print(f"\n=== Trial {trial.trial_id} Summary ===")
        for name, value in trial.summary.items():
            print(f"  {name}: {value}")
        if self.verbose:
            print(f"  Events: {len(trial.events)}")
            for e in trial.events:
                print(f"  {e['timestamp']:.1f}s: {e['type']}")

    def close(self) -> None:
        pass


class MetricsCollector:
    """Central metrics collection and dispatch."""

    def __init__(self, sinks: list[MetricsSink] | None = None) -> None:
        self.sinks = sinks or [ConsoleSink()]
        self._current_trial: TrialMetrics | None = None

    def start_trial(self, trial_id: str) -> TrialMetrics:
        self._current_trial = TrialMetrics(
            trial_id=trial_id,
            start_time=time.time(),
        )
        return self._current_trial

    def sample(self, name: str, value: float, unit: str, **tags) -> None:
        if self._current_trial:
            self._current_trial.add_sample(name, value, unit)

    def event(self, event_type: str, **data) -> None:
        if self._current_trial:
            self._current_trial.add_event(event_type, **data)

    def end_trial(self, summary: dict[str, float] | None = None) -> None:
        if not self._current_trial:
            return
        self._current_trial.end_time = time.time()
        if summary:
            self._current_trial.summary = summary
        for sink in self.sinks:
            sink.write_trial(self._current_trial)
        self._current_trial = None

    def close(self) -> None:
        for sink in self.sinks:
            sink.close()


# Global default collector
_default_collector: MetricsCollector | None = None


def get_collector() -> MetricsCollector:
    global _default_collector
    if _default_collector is None:
        _default_collector = MetricsCollector()
    return _default_collector


def set_collector(collector: MetricsCollector) -> None:
    global _default_collector
    _default_collector = collector


def create_trial_collector(
    trial_id: str,
    output_dir: Path,
    formats: list[str] = ("csv", "jsonl"),
) -> MetricsCollector:
    """Factory to create a collector with common sinks."""
    sinks: list[MetricsSink] = [ConsoleSink()]
    if "csv" in formats:
        sinks.append(CSVSink(output_dir))
    if "jsonl" in formats:
        sinks.append(JSONLinesSink(output_dir))
    collector = MetricsCollector(sinks)
    collector.start_trial(trial_id)
    return collector


# Standard metric names for PIT trials
class PitMetrics:
    """Standard metric names for PIT maneuver trials."""
    # State transitions
    STATE_TRANSITION = "state_transition"
    PIT_ATTEMPT = "pit_attempt"
    RECOVERY_SETTLE_TIME = "recovery_settle_time_s"
    PIT_TO_RECOVER_TIME = "pit_to_recover_time_s"

    # Vehicle state
    PURSUER_SPEED = "pursuer_speed_m_s"
    LEAD_SPEED = "lead_speed_m_s"
    PURSUER_YAW_RATE = "pursuer_yaw_rate_deg_s"
    PURSUER_SIDESLIP = "pursuer_sideslip_deg"
    CROSS_TRACK_ERROR = "cross_track_error_m"
    HEADING_ERROR = "heading_error_deg"

    # Control
    STEERING = "steering_cmd"
    THROTTLE = "throttle_cmd"
    BRAKE = "brake_cmd"

    # Performance
    PIT_ATTEMPTS = "pit_attempts"
    TOTAL_TIME = "total_time_s"
    RECOVERY_SETTLE_TIME = "recovery_settle_time_s"
    LEAD_FINAL_SPEED = "lead_final_speed_mph"
    PIT_SUCCESS = "pit_success"  # 1.0 if lead stopped, 0.0 otherwise

    @staticmethod
    def unit(name: str) -> str:
        units = {
            PitMetrics.STATE_TRANSITION: "count",
            PitMetrics.PIT_ATTEMPT: "count",
            PitMetrics.RECOVERY_SETTLE_TIME: "s",
            PitMetrics.PIT_TO_RECOVER_TIME: "s",
            PitMetrics.PURSUER_SPEED: "m/s",
            PitMetrics.LEAD_SPEED: "m/s",
            PitMetrics.PURSUER_YAW_RATE: "deg/s",
            PitMetrics.PURSUER_SIDESLIP: "deg",
            PitMetrics.CROSS_TRACK_ERROR: "m",
            PitMetrics.HEADING_ERROR: "deg",
            PitMetrics.STEERING: "norm",
            PitMetrics.THROTTLE: "norm",
            PitMetrics.BRAKE: "norm",
            PitMetrics.PIT_ATTEMPTS: "count",
            PitMetrics.TOTAL_TIME: "s",
            PitMetrics.RECOVERY_SETTLE_TIME: "s",
            PitMetrics.LEAD_FINAL_SPEED: "mph",
            PitMetrics.PIT_SUCCESS: "bool",
        }
        return units.get(name, "")


def compute_trial_summary(trial: TrialMetrics) -> dict[str, float]:
    """Compute standard summary statistics from trial samples/events."""
    summary = {}

    # Count state transitions
    transitions = [e for e in trial.events if e["type"] == "state_transition"]
    summary[PitMetrics.STATE_TRANSITION] = len(transitions)

    # Count PIT attempts
    pit_attempts = [e for e in trial.events if e["type"] == "pit_attempt"]
    summary[PitMetrics.PIT_ATTEMPTS] = len(pit_attempts)

    # Total time
    if trial.end_time:
        summary[PitMetrics.TOTAL_TIME] = trial.end_time - trial.start_time

    # Lead final speed (from last sample)
    lead_speed_samples = [s for s in trial.samples if s.name == PitMetrics.LEAD_SPEED]
    if lead_speed_samples:
        summary[PitMetrics.LEAD_FINAL_SPEED] = lead_speed_samples[-1].value * 2.23694  # m/s to mph

    # PIT success: lead stopped (< 0.5 m/s)
    if lead_speed_samples and lead_speed_samples[-1].value < 0.5:
        summary[PitMetrics.PIT_SUCCESS] = 1.0
    else:
        summary[PitMetrics.PIT_SUCCESS] = 0.0

    # Recovery settle time (time from PIT->RECOVER to RECOVER->LINE_UP/STOP)
    pit_to_recover = [e for e in trial.events if e["type"] == "state_transition" and e.get("target") == "recover"]
    recover_to_next = [e for e in trial.events if e["type"] == "state_transition" and e.get("source") == "recover"]
    if pit_to_recover and recover_to_next:
        settle_time = recover_to_next[0]["timestamp"] - pit_to_recover[0]["timestamp"]
        summary[PitMetrics.RECOVERY_SETTLE_TIME] = settle_time

    return summary
