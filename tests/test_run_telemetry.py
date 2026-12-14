"""Check per-run artifact isolation and preservation of partial samples."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from controller import Command, PitConfig, VehicleState
from controller.pit_trial import _lineup_road_guard, _road_lane_query, _road_lanes_query
from controller.planner import TrajectorySample
from controller.recovery import RecoveryLane
from Scripts.run_telemetry import RunTelemetry
from Scripts.run_trials import ROOT, read_config, run_scenario_script


class LineupRoadGuardTest(unittest.TestCase):
    def setUp(self):
        self.lane = RecoveryLane(0.0, 0.0, 0.0, 2.5)
        self.config = PitConfig()

    def test_leaves_command_unchanged_inside_road_corridor(self):
        state = VehicleState(0.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0)
        command = Command(steering=0.1, throttle=0.4)

        corrected, guarded = _lineup_road_guard(state, command, self.lane, self.config)

        self.assertFalse(guarded)
        self.assertEqual(corrected, command)

    def test_brakes_and_steers_inward_for_projected_edge_crossing(self):
        state = VehicleState(0.0, 0.0, 1.8, 10.0, 1.0, 1.0, 0.0)
        command = Command(throttle=0.5)

        corrected, guarded = _lineup_road_guard(state, command, self.lane, self.config)

        self.assertTrue(guarded)
        self.assertGreater(corrected.steering, 0.0)
        self.assertEqual(corrected.throttle, 0.0)
        self.assertGreaterEqual(corrected.brake, self.config.recover_brake)

    def test_corrects_when_planned_path_crosses_estimated_edge(self):
        state = VehicleState(0.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0)
        path = (TrajectorySample(0.5, 10.0, 2.6, 0.0, 0.0, 10.0),)

        corrected, guarded = _lineup_road_guard(
            state, Command(throttle=0.5), self.lane, self.config, path,
        )

        self.assertTrue(guarded)
        self.assertLess(corrected.steering, 0.0)
        self.assertEqual(corrected.throttle, 0.0)
        self.assertGreater(corrected.brake, 0.0)
        self.assertLess(corrected.brake, self.config.recover_brake)

    def test_allows_lineup_target_inside_physical_road_corridor(self):
        state = VehicleState(0.0, 0.0, 2.4, 10.0, 0.0, 1.0, 0.0)
        command = Command(steering=0.1, throttle=0.4)

        corrected, guarded = _lineup_road_guard(
            state, command, self.lane, self.config,
        )

        self.assertFalse(guarded)
        self.assertEqual(corrected, command)

    def test_rejects_road_projection_far_from_vehicle(self):
        beamng = Mock()
        beamng.control.queue_lua_command.return_value = "0,0,1,0"

        lane = _road_lane_query(
            beamng, {"pos": (6.1, 0.0, 0.0)}, heading_hint=0.0,
            vehicle_width=2.0,
        )

        self.assertIsNone(lane)

    def test_road_guard_projects_aim_ahead_of_downstream_vehicle(self):
        state = VehicleState(0.0, 50.0, 2.6, 10.0, 0.0, 1.0, 0.0)
        command = Command(throttle=0.5)

        corrected, guarded = _lineup_road_guard(state, command, self.lane, self.config)

        self.assertTrue(guarded)
        self.assertGreater(corrected.steering, 0.0)
        self.assertEqual(corrected.throttle, 0.0)
        self.assertGreaterEqual(corrected.brake, self.config.recover_brake)

    def test_road_guard_ignores_distant_path_samples_beyond_mpc_horizon(self):
        state = VehicleState(0.0, 0.0, 0.0, 35.0, 0.0, 1.0, 0.0)
        command = Command(steering=0.05, throttle=0.5)
        path = tuple(
            TrajectorySample(0.05 * i, 1.75 * i, 0.0 if i <= 20 else 3.0, 0.0, 0.0, 35.0)
            for i in range(1, 30)
        )

        corrected, guarded = _lineup_road_guard(state, command, self.lane, self.config, path)

        self.assertFalse(guarded)
        self.assertEqual(corrected, command)

    def test_road_guard_tapers_steering_limit_at_high_speed(self):
        state = VehicleState(0.0, 0.0, 4.0, 40.0, 0.0, 1.0, 0.0)
        corrected, guarded = _lineup_road_guard(state, Command(throttle=0.5), self.lane, self.config)

        self.assertTrue(guarded)
        self.assertLessEqual(abs(corrected.steering), self.config.max_steering * (15.0 / 40.0) + 1e-9)

    def test_all_scenario_configs_load(self):
        for config_path in sorted((ROOT / "Configs").glob("*.yaml")):
            if config_path.name.startswith("batch_"):
                continue
            with self.subTest(config=config_path.name):
                read_config(config_path)

    def test_batched_road_lanes_query_parses_both_vehicles(self):
        beamng = Mock()
        beamng.control.queue_lua_command.return_value = "1.0,2.0,1.0,0.0|25.0,1.0,1.0,0.0,6.0"
        p_lane, l_lane = _road_lanes_query(
            beamng, {"pos": (1.0, 2.5, 0.0)}, {"pos": (25.0, -0.5, 0.0)},
            pursuer_heading_hint=0.0, lead_heading_hint=0.0, vehicle_width=1.9,
        )
        self.assertIsNotNone(p_lane)
        self.assertIsNotNone(l_lane)
        self.assertAlmostEqual(p_lane.cross_track_error(1.0, 2.5), 0.5)
        self.assertAlmostEqual(p_lane.half_width, 3.5 - 0.95)
        self.assertAlmostEqual(l_lane.cross_track_error(25.0, -0.5), -1.5)
        self.assertAlmostEqual(l_lane.half_width, 6.0 - 0.95)


class RunTelemetryTest(unittest.TestCase):
    def test_trial_runner_routes_full_trial_samples_and_separates_replays(self):
        config = read_config(ROOT / "Configs" / "jv_hw_2_pit.yaml")
        with TemporaryDirectory() as folder:
            with RunTelemetry(Path(folder), "trials", {}) as log:
                beamng = Mock()
                scenario = Mock(vehicles={"lead": Mock(), "pursue": Mock()})

                def fake_trial(*args, trial_sample, **kwargs):
                    state = VehicleState(10, 1, 2, 12, 0, 1, 0)
                    for phase, pit_entry, longitudinal, lateral in (
                        ("chase", False, -20.0, 0.0),
                        ("line_up", False, -4.0, 2.5),
                        ("pit", True, -0.5, 0.2),
                    ):
                        trial_sample(
                            state, Command(), z=3, yaw_rate=0, phase=phase,
                            lead_position=(4, 5, 6), lead_vx_m_s=12, lead_vy_m_s=1,
                            lead_heading_deg=90, lead_forward_speed_m_s=12,
                            relative_longitudinal_m=longitudinal, relative_lateral_m=lateral,
                            lineup_phase="speed matching" if phase == "line_up" else None,
                            pit_entry=pit_entry,
                        )

                with patch("controller.pit_trial.run_pit_trial", side_effect=fake_trial):
                    for _ in range(2):
                        run_scenario_script(beamng, config, scenario, 1, "test_scenario", log)
            with (log.directory / "samples.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(
                [row["case"] for row in rows],
                ["trial-1-run-1"] * 3 + ["trial-1-run-2"] * 3,
            )
            self.assertEqual([row["tick"] for row in rows], ["0", "1", "2", "0", "1", "2"])
            self.assertEqual(
                [row["phase"] for row in rows],
                ["chase", "line_up", "pit", "chase", "line_up", "pit"],
            )
            self.assertEqual(
                [row["pit_entry"] for row in rows],
                ["False", "False", "True", "False", "False", "True"],
            )
            self.assertEqual(
                [(row["lead_x_m"], row["lead_y_m"], row["lead_z_m"]) for row in rows],
                [("4", "5", "6")] * 6,
            )
            self.assertEqual(rows[1]["lineup_phase"], "speed matching")
            self.assertEqual(rows[2]["relative_longitudinal_m"], "-0.5")
            self.assertEqual(rows[2]["relative_lateral_m"], "0.2")
            self.assertEqual(rows[2]["lead_heading_deg"], "90")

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
