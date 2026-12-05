"""Check per-run artifact isolation and preservation of partial samples."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from controller import Command, VehicleState
from controller.pit_state_machine import State
from controller.pit_trial import _recovery_telemetry_phase
from Scripts.run_telemetry import RunTelemetry
from Scripts.run_trials import ROOT, read_config, run_scenario_script


class RunTelemetryTest(unittest.TestCase):
    def test_only_recovery_and_its_exit_are_recorded(self):
        for state in (State.CHASE, State.LINE_UP, State.PIT, State.STOP):
            self.assertIsNone(_recovery_telemetry_phase(state, None))
        self.assertEqual(_recovery_telemetry_phase(State.RECOVER, None), "recover")
        self.assertEqual(_recovery_telemetry_phase(State.STOP, 10.0), "stop")
        self.assertEqual(_recovery_telemetry_phase(State.LINE_UP, 10.0), "recovery_ended")

    def test_trial_runner_routes_recovery_samples_and_separates_replays(self):
        config = read_config(ROOT / "Configs" / "jv_hw_2_pit.yaml")
        with TemporaryDirectory() as folder:
            with RunTelemetry(Path(folder), "trials", {}) as log:
                beamng = Mock()
                scenario = Mock(vehicles={"lead": Mock(), "pursue": Mock()})

                def fake_recovery(*args, recovery_sample, **kwargs):
                    state = VehicleState(10, 1, 2, 12, 0, 1, 0)
                    recovery_sample(state, Command(), z=3, yaw_rate=0, phase="recover",
                                    lead_position=(4, 5, 6), recovery_elapsed_s=0, recovery_timeout_s=8)
                    recovery_sample(state, None, z=3, yaw_rate=0, phase="recovery_ended")

                with patch("controller.pit_trial.run_pit_trial", side_effect=fake_recovery):
                    for _ in range(2):
                        run_scenario_script(beamng, config, scenario, 1, "test_scenario", log)
            with (log.directory / "samples.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["case"] for row in rows], ["trial-1-run-1"] * 2 + ["trial-1-run-2"] * 2)
            self.assertEqual([row["tick"] for row in rows], ["0", "1", "0", "1"])
            self.assertEqual([row["steering"] for row in rows], ["0.0", "", "0.0", ""])
            self.assertEqual(
                [(row["lead_x_m"], row["lead_y_m"], row["lead_z_m"]) for row in rows],
                [("4", "5", "6"), ("", "", ""), ("4", "5", "6"), ("", "", "")],
            )

    def test_records_transition_only_when_each_stream_changes_phase(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with RunTelemetry(root, "test", {"speed": 12}) as log:
                for time, profile, phase in ((10.0, "baseline", "disturbance"),
                                             (10.05, "baseline", "disturbance"),
                                             (10.1, "baseline", "recovery"),
                                             (20.0, "road_aware", "disturbance")):
                    state = VehicleState(time, 1.0, 2.0, 12.0, 0.0, 1.0, 0.0)
                    log.record(state, Command(steering=0.2), z=3, yaw_rate=0, phase=phase,
                               case="divider", profile=profile)
                log.write_report({"passed": True}, root / "export.json")
                log.checks_passed = True
            directory = log.directory
            with RunTelemetry(root, "test", {}) as next_log:
                self.assertNotEqual(directory, next_log.directory)
            with (directory / "transitions.csv").open(newline="", encoding="utf-8") as file:
                events = list(csv.DictReader(file))
            self.assertEqual([(e["profile"], e["from_phase"], e["to_phase"], e["tick"]) for e in events], [
                ("baseline", "", "disturbance", "0"), ("baseline", "disturbance", "recovery", "2"),
                ("road_aware", "", "disturbance", "0"),
            ])
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["sample_count"], 4)
            self.assertEqual(summary["status"], "completed")
            self.assertTrue(summary["checks_passed"])
            self.assertEqual((directory / "report.json").read_bytes(), (root / "export.json").read_bytes())

    def test_disconnect_leaves_readable_samples_and_failure_summary(self):
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "simulator disconnected"):
                with RunTelemetry(Path(folder), "test", {}) as log:
                    state = VehicleState(5, 1, 2, 12, 0, 1, 0)
                    log.record(state, Command(), z=3, yaw_rate=0, phase="recovery", case="a", profile="mpc",
                               fallback_reason="stale reference")
                    with (log.directory / "samples.csv").open(newline="", encoding="utf-8") as file:
                        self.assertEqual(next(csv.DictReader(file))["fallback_reason"], "stale reference")
                    raise RuntimeError("simulator disconnected")
            summary = json.loads((log.directory / "summary.json").read_text())
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["sample_count"], 1)
            self.assertEqual(summary["error"]["message"], "simulator disconnected")
