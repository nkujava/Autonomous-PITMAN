"""Tests for controller/metrics.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from controller.metrics import (
    MetricsCollector, TrialMetrics, CSVSink, JSONLinesSink, ConsoleSink,
    compute_trial_summary, PitMetrics
)


class MetricsTest(unittest.TestCase):
    def test_trial_metrics_basic(self):
        trial = TrialMetrics("test", 0.0)
        trial.add_sample("speed", 10.0, "m/s")
        trial.add_sample("speed", 12.0, "m/s")
        trial.add_event("state_transition", source="chase", target="line_up")
        trial.end_time = 10.0
        trial.summary = {"avg_speed": 11.0}
        self.assertEqual(len(trial.samples), 2)
        self.assertEqual(len(trial.events), 1)

    def test_compute_trial_summary(self):
        trial = TrialMetrics("test", 0.0)
        trial.add_event("state_transition", source="chase", target="line_up")
        trial.add_event("state_transition", source="line_up", target="pit")
        trial.add_event("state_transition", source="pit", target="recover")
        trial.add_event("pit_attempt", attempt=1)
        trial.end_time = 10.0
        trial.samples.append(type('S', (), {'name': 'lead_speed_m_s', 'value': 0.1})())
        summary = compute_trial_summary(trial)
        self.assertEqual(summary["state_transition"], 3)
        self.assertEqual(summary["pit_attempts"], 1)
        self.assertEqual(summary["pit_success"], 1.0)  # lead speed < 0.5

    def test_csv_sink(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = CSVSink(Path(tmp))
            trial = TrialMetrics("test", 0.0)
            trial.add_sample("speed", 10.0, "m/s")
            trial.add_event("state_transition", source="chase", target="line_up")
            trial.end_time = 10.0
            trial.summary = {"pit_success": 1.0}
            sink.write_trial(trial)
            sink.close()
            # Check files created
            files = list(Path(tmp).glob("*"))
            self.assertGreaterEqual(len(files), 2)

    def test_jsonl_sink(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = JSONLinesSink(Path(tmp))
            trial = TrialMetrics("test", 0.0)
            trial.add_sample("speed", 10.0, "m/s")
            trial.end_time = 10.0
            trial.summary = {"pit_success": 1.0}
            sink.write_trial(trial)
            sink.close()
            files = list(Path(tmp).glob("*.jsonl"))
            self.assertEqual(len(files), 1)

    def test_console_sink(self):
        sink = ConsoleSink()
        trial = TrialMetrics("test", 0.0)
        trial.end_time = 10.0
        trial.summary = {"pit_success": 1.0}
        sink.write_trial(trial)  # Should not raise
        sink.close()

    def test_metrics_collector(self):
        collector = MetricsCollector([ConsoleSink()])
        trial = collector.start_trial("test")
        collector.sample("speed", 10.0, "m/s")
        collector.event("pit_attempt", attempt=1)
        collector.end_trial({"pit_success": 1.0})
        collector.close()


if __name__ == "__main__":
    unittest.main()
