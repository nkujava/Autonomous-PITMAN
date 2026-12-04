"""Offline single-car tests for the fixed-waypoint receding-horizon planner."""

import math
import unittest
from unittest.mock import patch

from controller import VehicleState
from controller.planner import (
    HORIZON_STEPS, SAMPLE_PERIOD, PlanResult, PlannerLimits, RecedingHorizonPlanner,
)
from Scripts.plot_planner_test import DISTURBANCE_TIME, SIDEWAYS_OFFSET, run_trial


def vehicle(*, time=0.0, x=0.0, y=0.0, heading=0.0, speed=0.0):
    hx, hy = math.cos(heading), math.sin(heading)
    return VehicleState(time, x, y, speed * hx, speed * hy, hx, hy)


class PlannerTest(unittest.TestCase):
    def setUp(self):
        self.planner = RecedingHorizonPlanner(aim_x=20.0, aim_y=2.0)

    def test_samples_hold_the_control_limits(self):
        state = vehicle(time=3.0, speed=2.0)
        result = self.planner.plan(state)
        self.assertIsNone(result.failure)
        self.assertEqual(len(result.samples), HORIZON_STEPS)
        previous_speed, previous_curvature = state.forward_speed, 0.0
        limits = self.planner.limits
        for step, sample in enumerate(result.samples, 1):
            self.assertAlmostEqual(sample.time, state.time + step * SAMPLE_PERIOD)
            self.assertLessEqual(abs(sample.curvature), limits.max_curvature + 1e-9)
            self.assertLessEqual(abs(sample.curvature - previous_curvature),
                                 limits.max_curvature_rate * SAMPLE_PERIOD + 1e-9)
            self.assertLessEqual(sample.target_speed, limits.max_speed + 1e-9)
            self.assertLessEqual(sample.target_speed - previous_speed,
                                 limits.max_acceleration * SAMPLE_PERIOD + 1e-9)
            self.assertLessEqual(previous_speed - sample.target_speed,
                                 limits.max_deceleration * SAMPLE_PERIOD + 1e-9)
            self.assertLessEqual(sample.target_speed ** 2 * abs(sample.curvature),
                                 limits.max_lateral_acceleration + 1e-9)
            previous_speed, previous_curvature = sample.target_speed, sample.curvature

    def test_replanning_recovers_from_a_measured_offset(self):
        state = vehicle()
        curvature = 0.0
        for cycle in range(80):
            result = self.planner.plan(state, previous_curvature=curvature)
            self.assertIsNone(result.failure)
            if result.arrived:
                break
            # Follow four ticks, then replan. Inject an offset into the measured state.
            point = result.samples[3]
            curvature = point.curvature
            state = vehicle(time=point.time, x=point.x, y=point.y + (0.7 if cycle == 15 else 0.0),
                            heading=point.heading, speed=point.target_speed)
        else:
            self.fail("The synthetic car did not stop within the waypoint tolerance.")
        self.assertLessEqual(math.hypot(state.x - 20.0, state.y - 2.0),
                             self.planner.limits.goal_tolerance)
        self.assertLessEqual(state.forward_speed, self.planner.limits.stop_speed)

    def test_replanning_unwinds_curvature_outside_speed_envelope(self):
        state = vehicle(speed=12.0)
        measured_curvature = 0.10
        planner = RecedingHorizonPlanner(limits=PlannerLimits(
            max_speed=30.0, max_acceleration=1.5, max_deceleration=2.5,
            max_lateral_acceleration=6.0,
        ))
        result = planner.plan(
            state, previous_curvature=measured_curvature, goal=(20.0, 3.0),
            goal_speed=10.0,
        )
        self.assertIsNone(result.failure)
        self.assertTrue(result.samples)
        self.assertLess(abs(result.samples[0].curvature), abs(measured_curvature))
        self.assertLessEqual(
            abs(result.samples[0].curvature - measured_curvature),
            planner.limits.max_curvature_rate * SAMPLE_PERIOD + 1e-9,
        )

    def test_lineup_planner_can_plan_above_mpc_speed_envelope(self):
        planner = RecedingHorizonPlanner(limits=PlannerLimits(
            max_speed=40.0, max_acceleration=1.5, max_deceleration=2.5,
            max_lateral_acceleration=6.0,
        ))
        result = planner.plan(
            vehicle(speed=36.2), goal=(100.0, 0.0), goal_speed=34.8,
        )

        self.assertIsNone(result.failure)
        self.assertTrue(result.samples)
        self.assertTrue(all(sample.target_speed <= 40.0 for sample in result.samples))
        self.assertTrue(any(sample.target_speed > 30.0 for sample in result.samples))

    def test_reports_arrival_and_out_of_scope_states(self):
        self.assertTrue(self.planner.plan(vehicle(x=20.0, y=2.0)).arrived)
        for state in (vehicle(speed=9.0), vehicle(x=21.0, y=2.0), vehicle(x=float("nan"))):
            with self.subTest(state=state):
                result = self.planner.plan(state)
                self.assertIsNotNone(result.failure)
                self.assertEqual(result.samples, ())

    def test_replanning_accepts_a_dynamic_goal(self):
        state = vehicle()
        left_goal = self.planner.plan(state, goal=(20.0, 2.0))
        right_goal = self.planner.plan(state, goal=(20.0, -2.0))
        self.assertIsNone(left_goal.failure)
        self.assertIsNone(right_goal.failure)
        self.assertGreater(left_goal.samples[0].curvature, 0.0)
        self.assertLess(right_goal.samples[0].curvature, 0.0)

        invalid_goal = self.planner.plan(state, goal=(float("nan"), 2.0))
        self.assertEqual(invalid_goal.failure, "invalid waypoint")

    def test_planner_can_be_configured_for_dynamic_goals_only(self):
        planner = RecedingHorizonPlanner(limits=self.planner.limits)
        self.assertEqual(planner.plan(vehicle()).failure, "dynamic waypoint is required")
        result = planner.plan(vehicle(), goal=(20.0, 2.0))
        self.assertIsNone(result.failure)
        self.assertTrue(result.samples)

    def test_dynamic_goal_can_keep_a_nonzero_terminal_speed(self):
        state = vehicle(x=20.0, y=2.0, speed=2.0)
        result = self.planner.plan(state, goal=(20.0, 2.0), goal_speed=2.0)
        self.assertIsNone(result.failure)
        self.assertFalse(result.arrived)
        self.assertTrue(all(sample.target_speed >= 2.0 for sample in result.samples))

        invalid_speed = self.planner.plan(state, goal_speed=self.planner.limits.max_speed + 1.0)
        self.assertEqual(invalid_speed.failure, "invalid goal speed")

    def test_synthetic_plant_arrives_with_and_without_drift(self):
        baseline = run_trial()
        disturbed = run_trial(sideways_offset=SIDEWAYS_OFFSET)
        self.assertIsNone(baseline.disturbance)
        self.assertIsNotNone(disturbed.disturbance)
        before, after = disturbed.disturbance
        self.assertAlmostEqual(after.time, DISTURBANCE_TIME)
        self.assertAlmostEqual(after.y - before.y, SIDEWAYS_OFFSET)
        self.assertTrue(any(state == after for state, _ in disturbed.previews))
        for trial in (baseline, disturbed):
            self.assertTrue(trial.arrived, trial.failure)
            self.assertLessEqual(trial.final_error, self.planner.limits.goal_tolerance)
            self.assertLessEqual(trial.states[-1].speed, self.planner.limits.stop_speed)

    def test_synthetic_trial_retains_the_path_on_failure(self):
        preview = self.planner.plan(vehicle())
        with patch.object(RecedingHorizonPlanner, "plan",
                          side_effect=[preview, PlanResult(failure="infeasible")]):
            trial = run_trial()
        self.assertFalse(trial.arrived)
        self.assertEqual(trial.failure, "infeasible")
        self.assertAlmostEqual(trial.states[-1].time, 0.20)


if __name__ == "__main__":
    unittest.main()
