"""Tests for controller/metrics.py logging system."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from controller.metrics import (
    MetricsCollector, TrialMetrics, CSVSink, JSONLinesSink, ConsoleSink,
    compute_trial_summary, PitMetrics
)


class LoggingTest(unittest.TestCase):
    def test_csv_sink_writes_correct_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = CSVSink(Path(tmp))
            trial = TrialMetrics("test_trial", 0.0)
            trial.add_sample("speed", 10.0, "m/s", tag1="a")
            trial.add_event("state_transition", source="chase", target="line_up")
            trial.end_time = 10.0
            trial.summary = {"pit_success": 1.0}
            sink.write_trial(trial)
            sink.close()

            # Check samples CSV
            samples_file = list(Path(tmp).glob("*_samples.csv"))[0]
            with open(samples_file) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["name"], "speed")
                self.assertEqual(rows[0]["value"], "10.000000")
                self.assertEqual(rows[0]["unit"], "m/s")
                self.assertEqual(rows[0]["tags_json"], '{"tag1": "a"}')

            # Check events CSV
            events_file = list(Path(tmp).glob("*_events.csv"))[0]
            with open(events_file) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["type"], "state_transition")

            # Check summary JSON
            summary_file = list(Path(tmp).glob("*_summary.json"))[0]
            with open(summary_file) as f:
                data = json.load(f)
                self.assertEqual(data["summary"]["pit_success"], 1.0)

    def test_jsonl_sink_writes_valid_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = JSONLinesSink(Path(tmp))
            trial = TrialMetrics("test_trial", 0.0)
            trial.add_sample("speed", 10.0, "m/s")
            trial.add_event("pit_attempt", attempt=1)
            trial.end_time = 10.0
            trial.summary = {"pit_success": 1.0}
            sink.write_trial(trial)
            sink.close()

            jsonl_file = list(Path(tmp).glob("*.jsonl"))[0]
            with open(jsonl_file) as f:
                lines = f.readlines()
                # Should have: metadata, sample, event, summary
                self.assertEqual(len(lines), 4)
                for line in lines:
                    data = json.loads(line)
                    self.assertIn("type", data)

                # Check sample
                sample_line = json.loads(lines[1])
                self.assertEqual(sample_line["type"], "sample")
                self.assertEqual(sample_line["name"], "speed")
                self.assertEqual(sample_line["value"], 10.0)

                # Check event
                event_line = json.loads(lines[2])
                self.assertEqual(event_line["type"], "pit_attempt")
                self.assertEqual(event_line["attempt"], 1)

                # Check summary
                summary_line = json.loads(lines[3])
                self.assertEqual(summary_line["type"], "summary")
                self.assertEqual(summary_line["summary"]["pit_success"], 1.0)

    def test_compute_trial_summary_correctness(self):
        trial = TrialMetrics("test", 0.0)
        trial.add_event("state_transition", source="chase", target="line_up")
        trial.add_event("state_transition", source="line_up", target="pit")
        trial.add_event("pit_attempt", attempt=1)
        trial.add_event("state_transition", source="pit", target="recover")
        trial.add_event("state_transition", source="recover", target="line_up")
        trial.end_time = 10.0
        # Lead stopped (< 0.5 m/s) -> success
        trial.samples.append(type('S', (), {'name': 'lead_speed_m_s', 'value': 0.1})())
        trial.samples.append(type('S', (), {'name': 'pursuer_speed_m_s', 'value': 0.0})())
        
        summary = compute_trial_summary(trial)
        self.assertEqual(summary["state_transition"], 4)
        self.assertEqual(summary["pit_attempts"], 1)
        self.assertEqual(summary["pit_success"], 1.0)
        self.assertAlmostEqual(summary["recovery_settle_time_s"], 0.0, delta=0.1)

    def test_pit_failure_detection(self):
        trial = TrialMetrics("test", 0.0)
        trial.add_event("state_transition", source="pit", target="recover")
        trial.end_time = 10.0
        # Lead still moving > 0.5 m/s -> failure
        trial.samples.append(type('S', (), {'name': 'lead_speed_m_s', 'value': 5.0})())
        
        summary = compute_trial_summary(trial)
        self.assertEqual(summary["pit_success"], 0.0)

    def test_console_sink_no_error(self):
        sink = ConsoleSink()
        trial = TrialMetrics("test", 0.0)
        trial.end_time = 10.0
        trial.summary = {"pit_success": 1.0}
        sink.write_trial(trial)  # Should not raise
        sink.close()

    def test_metrics_collector_multiple_sinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            collector = MetricsCollector([
                ConsoleSink(),
                CSVSink(Path(tmp)),
                JSONLinesSink(Path(tmp)),
            ])
            trial = collector.start_trial("multi_sink_test")
            collector.sample("speed", 10.0, "m/s")
            collector.event("state_transition", source="chase", target="line_up")
            collector.end_trial({"pit_success": 1.0})
            collector.close()

            # Verify all sinks wrote
            files = list(Path(tmp).glob("*"))
            self.assertGreaterEqual(len(files), 4)  # CSV samples, events, summary + JSONL

    def test_pit_metrics_units(self):
        """Verify standard metric units are defined."""
        self.assertEqual(PitMetrics.unit("pursuer_speed_m_s"), "m/s")
        self.assertEqual(PitMetrics.unit("pursuer_yaw_rate_deg_s"), "deg/s")
        self.assertEqual(PitMetrics.unit("cross_track_error_m"), "m")
        self.assertEqual(PitMetrics.unit("steering_cmd"), "norm")
        self.assertEqual(PitMetrics.unit("pit_attempts"), "count")
        self.assertEqual(PitMetrics.unit("pit_success"), "bool")

    def test_metrics_collector_without_sinks(self):
        """Collector should work with no sinks (just in-memory)."""
        collector = MetricsCollector([])
        trial = collector.start_trial("no_sink_test")
        collector.sample("speed", 10.0, "m/s")
        collector.event("pit_attempt", attempt=1)
        collector.end_trial({"pit_success": 1.0})
        collector.close()
        # Should not raise


if __name__ == "__main__":
    unittest.main()
