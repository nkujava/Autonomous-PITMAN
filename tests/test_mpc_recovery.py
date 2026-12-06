"""Offline checks for the MPC recovery controller and its output limits."""

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

from controller import PitConfig, PitStateMachine, State, VehicleState
from controller.mpc_recovery import (
    CONTROL_PERIOD,
    HORIZON,
    MAX_MODEL_SPEED,
    MAX_EXPERIMENTAL_PATH_SPEED,
    MIN_MODEL_SPEED,
    MAX_RECOVERY_THROTTLE,
    MAX_STEERING_STEP,
    MPCMode,
    MPCRecoveryController,
    _prediction_model,
)
from controller.planner import PlannerLimits, RecedingHorizonPlanner, TrajectorySample
from controller.recovery import RecoveryLane, get_recovery_controller


def car(*, speed=8.0, lateral_speed=0.0, y=0.0, heading=0.0):
    hx, hy = math.cos(heading), math.sin(heading)
    return VehicleState(0.0, 0.0, y, speed * hx - lateral_speed * hy,
                        speed * hy + lateral_speed * hx, hx, hy)


class MPCRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.config = PitConfig()
        self.lane = RecoveryLane(0.0, 0.0, 0.0, half_width=1.5)
        self.mpc = get_recovery_controller("mpc", lane=self.lane)(self.config)
        self.lead = car()

    def command(self, state, *, yaw_rate=0.0, lead_slow=False):
        return self.mpc.command(state, self.lead, road_heading=0.0,
                                yaw_rate=yaw_rate, lead_slow=lead_slow)

    def test_recovers_toward_lane_from_outside_soft_bounds(self):
        previous = 0.0
        for _ in range(8):
            command = self.command(car(y=2.0))
            self.assertGreater(command.steering, 0.0)
            self.assertLessEqual(command.steering, self.config.max_steering)
            self.assertLessEqual(abs(command.steering - previous), MAX_STEERING_STEP + 1e-9)
            self.assertEqual(command.throttle, 0.0)
            previous = command.steering

    def test_recovery_steering_settles_and_reengages_if_the_car_drifts(self):
        with patch.object(self.mpc, "_solve", return_value=(0.08, -0.6)):
            for tick in range(5):
                correcting = self.command(replace(car(y=0.12), time=tick * CONTROL_PERIOD))
                self.assertAlmostEqual(correcting.steering, 0.048)
            settled = self.command(replace(car(y=0.12), time=5 * CONTROL_PERIOD))
            self.assertEqual(settled.steering, 0.0)
            self.assertAlmostEqual(settled.brake, correcting.brake)

            small_drift = self.command(replace(car(y=0.18), time=6 * CONTROL_PERIOD))
            self.assertEqual(small_drift.steering, 0.0)
            larger_drift = self.command(replace(car(y=0.24), time=7 * CONTROL_PERIOD))
            self.assertAlmostEqual(larger_drift.steering, 0.06)
            self.assertLessEqual(abs(larger_drift.steering - small_drift.steering), MAX_STEERING_STEP)

    def test_light_throttle_only_when_settled(self):
        self.lead = car(speed=12.0)
        stable = self.command(car())
        self.assertIsNone(self.mpc.last_fallback_reason)
        self.assertGreater(stable.throttle, 0.0)
        self.assertLessEqual(stable.throttle, MAX_RECOVERY_THROTTLE)
        self.assertEqual(stable.brake, 0.0)
        self.assertEqual(self.command(car(), yaw_rate=0.4).throttle, 0.0)
        self.assertEqual(self.command(car(lateral_speed=1.2)).throttle, 0.0)
        slow_lead = self.command(car(), lead_slow=True)
        self.assertEqual(slow_lead.throttle, 0.0)
        self.assertGreater(slow_lead.brake, 0.0)

    def test_outside_model_range_uses_bounded_braking(self):
        self.mpc = MPCRecoveryController(PitConfig(max_brake=0.2))
        self.lead = car(speed=12.0)
        low_speed = self.command(car(speed=2.0))
        self.assertGreater(low_speed.throttle, 0.0)
        self.assertEqual(low_speed.brake, 0.0)
        self.assertIn("low-speed recovery throttle", self.mpc.last_fallback_reason)
        for state in (car(lateral_speed=5.0), car(speed=float("nan"))):
            with self.subTest(state=state):
                command = self.command(state)
                self.assertEqual(command.throttle, 0.0)
                self.assertEqual(command.brake, 0.2)

    def test_failed_or_late_solve_uses_fallback(self):
        with patch.object(self.mpc, "_solve", side_effect=RuntimeError("solver failed")):
            failed = self.command(car())
        self.assertEqual(self.mpc.last_fallback_reason, "no timely solver result")
        with patch("controller.mpc_recovery.perf_counter", side_effect=[0.0, 0.050]):
            late = self.command(car())
        self.assertEqual(failed, late)
        self.assertEqual(late.throttle, 0.0)
        self.assertEqual(late.brake, self.config.recover_brake)
        self.command(car())
        self.assertIsNone(self.mpc.last_fallback_reason)

    def test_reset_reanchors_the_local_reference(self):
        self.mpc = MPCRecoveryController(self.config)
        self.assertAlmostEqual(self.command(car(y=10.0)).steering, 0.0)
        self.assertGreater(self.command(car(y=11.0)).steering, 0.0)
        self.mpc.reset()
        self.assertAlmostEqual(self.command(car(y=11.0)).steering, 0.0)

    def test_state_machine_uses_selected_mpc_in_recovery(self):
        machine = PitStateMachine(recovery_controller="mpc", recovery_lane=self.lane)
        machine._road_heading = 0.0
        machine._go(State.RECOVER, 0.0, "recovery fixture")
        command = machine.update(car(y=-2.0), self.lead)
        self.assertEqual(machine.state, State.RECOVER)
        self.assertLess(command.steering, 0.0)
        self.assertEqual(command.throttle, 0.0)

    def test_path_mode_tracks_offset_and_speed_then_recovery_ignores_path(self):
        path = tuple(TrajectorySample(i * CONTROL_PERIOD, 0.4 * i, 0.6, 0.0, 0.0, 7.0)
                     for i in range(1, HORIZON + 1))
        tracking = self.mpc.command(car(), self.lead, road_heading=0.0, yaw_rate=0.0,
                                    lead_slow=False, mode=MPCMode.PATH_TRACKING, path=path)
        self.assertIsNone(self.mpc.last_fallback_reason)
        self.assertLess(tracking.steering, 0.0)
        self.assertGreater(tracking.brake, 0.0)
        self.mpc.reset()
        recovery = self.mpc.command(car(), self.lead, road_heading=0.0, yaw_rate=0.0,
                                    lead_slow=False, mode=MPCMode.RECOVERY, path=path)
        self.assertAlmostEqual(recovery.steering, 0.0)
        self.assertEqual(recovery.throttle, 0.0)  # Already matching Lead's 8 m/s.

    def test_path_tracking_steering_slew_is_reduced_at_high_speed(self):
        outputs = []
        for speed in (12.0, 28.0):
            mpc = MPCRecoveryController(
                self.config, lane=RecoveryLane(0.0, 0.0, 0.0, half_width=1.5),
            )
            path = tuple(
                TrajectorySample(
                    i * CONTROL_PERIOD, i * CONTROL_PERIOD * speed,
                    0.0, 0.0, 0.0, speed,
                )
                for i in range(1, HORIZON + 1)
            )
            with patch.object(mpc, "_solve", return_value=(0.5, 0.0)) as solve:
                command = mpc.command(
                    car(speed=speed), car(speed=speed), road_heading=0.0,
                    yaw_rate=0.0, lead_slow=False,
                    mode=MPCMode.PATH_TRACKING, path=path,
                )

            expected_step = mpc._path_tracking_steering_step(speed)
            self.assertAlmostEqual(solve.call_args.args[4], expected_step)
            self.assertAlmostEqual(command.steering, expected_step)
            outputs.append(command.steering)

        self.assertLess(outputs[1], outputs[0])

    def test_recovery_steering_slew_remains_unchanged_at_high_speed(self):
        speed = 28.0
        with patch.object(self.mpc, "_solve", return_value=(0.5, 0.0)), \
                patch.object(self.mpc, "_recovery_steering", return_value=0.5):
            command = self.command(car(speed=speed))

        self.assertAlmostEqual(command.steering, MAX_STEERING_STEP)

    def test_path_mode_reanchors_the_reference_to_the_current_pose(self):
        mpc = MPCRecoveryController(
            self.config, lane=RecoveryLane(100.0, 100.0, 0.0, half_width=6.0),
        )
        path = tuple(TrajectorySample(i * CONTROL_PERIOD, 0.4 * i, 0.6, 0.0, 0.0, 8.0)
                     for i in range(1, HORIZON + 1))
        mpc.command(car(), self.lead, road_heading=0.0, yaw_rate=0.0,
                    lead_slow=False, mode=MPCMode.PATH_TRACKING, path=path)
        self.assertIsNone(mpc.last_fallback_reason)

    def test_recovery_tracks_lead_speed_and_path_mode_has_higher_acceleration_cap(self):
        self.lead = car(speed=16.0)
        state = car(speed=8.0)
        with patch.object(self.mpc, "_solve", return_value=(0.0, 0.0)) as solve:
            self.command(state)
        self.assertAlmostEqual(solve.call_args.args[0][4], -8.0)
        self.assertGreater(self.mpc._max_path_accel, self.mpc._max_recovery_accel)

    def test_path_tracking_uses_planner_speed_target_instead_of_lead_speed(self):
        state = car(speed=8.0)
        self.lead = car(speed=8.0)
        path = tuple(
            TrajectorySample(
                i * CONTROL_PERIOD, i * 0.4, 0.0, 0.0, 0.0, 10.0,
            )
            for i in range(1, HORIZON + 1)
        )
        with patch.object(self.mpc, "_solve", return_value=(0.0, 0.0)) as solve:
            self.mpc.command(
                state, self.lead, road_heading=0.0, yaw_rate=0.0, lead_slow=False,
                mode=MPCMode.PATH_TRACKING, path=path,
            )

        # Negative speed error means the planner asks the MPC to close the gap.
        self.assertAlmostEqual(solve.call_args.args[0][4], -2.0)
        self.assertAlmostEqual(solve.call_args.args[3][0, 4], 0.0)

    def test_planner_path_to_lineup_point_is_accepted_in_path_mode(self):
        pursuer = VehicleState(0.0, -10.0, -2.4, 10.0, 0.0, 1.0, 0.0)
        lead = VehicleState(0.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0)
        machine = PitStateMachine(self.config)
        planner = RecedingHorizonPlanner(
            0.0, 0.0,
            limits=PlannerLimits(
                max_speed=MAX_MODEL_SPEED, max_acceleration=0.30, max_deceleration=1.6,
            ),
        )
        plan = planner.plan(
            pursuer, goal=machine.lineup_point(lead), goal_speed=lead.forward_speed,
        )
        self.assertTrue(plan.samples)

        mpc = MPCRecoveryController(
            self.config, lane=RecoveryLane(0.0, 0.0, 0.0, half_width=6.0),
        )
        mpc.command(
            pursuer, lead, road_heading=lead.heading, yaw_rate=0.0, lead_slow=False,
            mode=MPCMode.PATH_TRACKING, path=plan.samples,
        )
        self.assertIsNone(mpc.last_fallback_reason)

    def test_planner_and_both_mpc_modes_accept_60_mph(self):
        speed = 26.8  # 60 mph
        pursuer = VehicleState(0.0, -10.0, -2.4, speed, 0.0, 1.0, 0.0)
        lead = VehicleState(0.0, 0.0, 0.0, speed, 0.0, 1.0, 0.0)
        machine = PitStateMachine(self.config)
        planner = RecedingHorizonPlanner(
            limits=PlannerLimits(
                max_speed=MAX_MODEL_SPEED, max_acceleration=0.30, max_deceleration=1.6,
            ),
        )
        plan = planner.plan(
            pursuer, goal=machine.lineup_point(lead), goal_speed=lead.forward_speed,
        )
        self.assertTrue(plan.samples, plan.failure)
        self.assertGreater(MAX_MODEL_SPEED, 20.0)
        self.assertTrue(all(sample.target_speed <= MAX_MODEL_SPEED for sample in plan.samples))

        mpc = MPCRecoveryController(
            self.config, lane=RecoveryLane(0.0, 0.0, 0.0, half_width=6.0),
        )
        path_command = mpc.command(
            pursuer, lead, road_heading=0.0, yaw_rate=0.0, lead_slow=False,
            mode=MPCMode.PATH_TRACKING, path=plan.samples,
        )
        self.assertIsNone(mpc.last_fallback_reason)
        self.assertTrue(math.isfinite(path_command.steering))

        mpc.reset()
        recovery_command = mpc.command(
            pursuer, lead, road_heading=0.0, yaw_rate=0.0, lead_slow=False,
            mode=MPCMode.RECOVERY,
        )
        self.assertIsNone(mpc.last_fallback_reason)
        self.assertTrue(math.isfinite(recovery_command.steering))
        self.assertEqual(mpc._model_speed, 26.0)

    def test_experimental_path_speed_extension_does_not_extend_recovery(self):
        speed = 42.0
        mpc = MPCRecoveryController(
            self.config, lane=self.lane, path_tracking_max_speed=44.0,
        )
        path = tuple(
            TrajectorySample(
                i * CONTROL_PERIOD, i * CONTROL_PERIOD * speed,
                0.0, 0.0, 0.0, speed,
            )
            for i in range(1, HORIZON + 1)
        )
        with patch.object(mpc, "_solve", return_value=(0.02, 0.0)):
            path_command = mpc.command(
                car(speed=speed), car(speed=speed), road_heading=0.0,
                yaw_rate=0.0, lead_slow=False,
                mode=MPCMode.PATH_TRACKING, path=path,
            )

        self.assertIsNone(mpc.last_fallback_reason)
        self.assertEqual(mpc._model_speed, 42.0)
        self.assertGreater(path_command.steering, 0.0)

        recovery_command = mpc.command(
            car(speed=speed), car(speed=speed), road_heading=0.0, yaw_rate=0.0,
            lead_slow=False, mode=MPCMode.RECOVERY,
        )
        self.assertIn(f"expected {MIN_MODEL_SPEED:.2f}-{MAX_MODEL_SPEED:.2f} m/s",
                      mpc.last_fallback_reason)
        self.assertEqual(recovery_command.throttle, 0.0)
        self.assertGreater(recovery_command.brake, 0.0)
        self.assertLessEqual(mpc._path_tracking_max_speed, MAX_EXPERIMENTAL_PATH_SPEED)

    def test_prediction_model_uses_high_speed_vehicle_fit(self):
        a, b = _prediction_model(24.0)

        self.assertAlmostEqual(a[2, 2], 0.8141)
        self.assertAlmostEqual(a[2, 3], -0.6796)
        self.assertAlmostEqual(a[3, 3], 0.9618)
        self.assertAlmostEqual(b[3, 0], -0.3118)

    def test_speed_above_extended_model_envelope_reports_exact_bound(self):
        speed = MAX_MODEL_SPEED + 0.1
        command = self.command(car(speed=speed))

        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        self.assertIn(f"expected {MIN_MODEL_SPEED:.2f}-{MAX_MODEL_SPEED:.2f} m/s",
                      self.mpc.last_fallback_reason)

    def test_path_mode_brakes_for_stale_reference(self):
        stale = tuple(TrajectorySample(1.0 + i * CONTROL_PERIOD, i, 0.0, 0.0, 0.0, 8.0)
                      for i in range(1, HORIZON + 1))
        command = self.mpc.command(car(), self.lead, road_heading=0.0, yaw_rate=0.0,
                                   lead_slow=False, mode=MPCMode.PATH_TRACKING, path=stale)
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        self.assertEqual(self.mpc.last_fallback_reason, "missing, stale, or infeasible path reference")

    def test_path_mode_allows_throttle_during_moderate_cornering_yaw_rate(self):
        path = tuple(
            TrajectorySample(i * CONTROL_PERIOD, i * 0.6, 0.0, 0.0, 0.0, 16.0)
            for i in range(1, HORIZON + 1)
        )
        command = self.mpc.command(
            car(speed=12.0), car(speed=16.0), road_heading=0.0,
            yaw_rate=math.radians(12.0), lead_slow=False,
            mode=MPCMode.PATH_TRACKING, path=path,
        )
        self.assertIsNone(self.mpc.last_fallback_reason)
        self.assertGreater(command.throttle, 0.0)

    def test_model_violation_below_min_speed_still_brakes(self):
        command = self.command(car(speed=2.0), yaw_rate=math.radians(75.0))
        self.assertEqual(command.throttle, 0.0)
        self.assertEqual(command.brake, self.config.recover_brake)
        self.assertIn("outside the MPC model envelope", self.mpc.last_fallback_reason)

    def test_near_zero_speed_does_not_spike_sideslip_envelope(self):
        command = self.command(car(speed=0.01, lateral_speed=-0.02))
        self.assertIn("below MPC model speed range", self.mpc.last_fallback_reason)
        self.assertGreater(command.throttle, 0.0)

    def test_etk800_model_uses_six_state_lag_and_extended_recovery_speed(self):
        speed = 40.0
        mpc = MPCRecoveryController(
            self.config, lane=self.lane,
            path_tracking_max_speed=45.0,
            recovery_max_speed=45.0,
            vehicle_model="etk800",
        )
        command = mpc.command(
            car(speed=speed, y=-2.0), car(speed=speed),
            road_heading=0.0, yaw_rate=0.0, lead_slow=False, mode=MPCMode.RECOVERY,
        )
        self.assertIsNone(mpc.last_fallback_reason)
        self.assertEqual(mpc._prediction_states, 6)
        self.assertEqual(mpc._model_speed, 40.0)
        self.assertLess(command.steering, 0.0)
        self.assertLessEqual(abs(command.steering), MAX_STEERING_STEP * (MAX_MODEL_SPEED / speed) + 1e-9)

    def test_high_speed_mpc_increases_steering_damping_weights(self):
        low = MPCRecoveryController(self.config, lane=self.lane)
        high = MPCRecoveryController(
            self.config, lane=self.lane, path_tracking_max_speed=45.0, recovery_max_speed=45.0,
        )
        high._update_model_speed(36.0, 45.0)
        self.assertGreater(abs(high._previous_cost[0, 0]), abs(low._previous_cost[0, 0]))

    def test_path_tracking_commands_strong_throttle_to_catch_accelerating_lead(self):
        pursuer = VehicleState(0.0, -13.0, -2.5, 38.0, 0.0, 1.0, 0.0)
        lead = VehicleState(0.0, 0.0, 0.0, 41.0, 0.0, 1.0, 0.0)
        planner = RecedingHorizonPlanner(
            limits=PlannerLimits(
                max_speed=46.0,
                max_acceleration=3.0,
                max_deceleration=2.5,
                max_lateral_acceleration=6.0,
            ),
        )
        plan = planner.plan(pursuer, goal=(50.0, -2.5), goal_speed=43.0)
        self.assertTrue(plan.samples)
        mpc = MPCRecoveryController(
            self.config, lane=RecoveryLane(0.0, 0.0, 0.0, half_width=3.5),
            path_tracking_max_speed=45.0, vehicle_model="etk800",
        )
        command = mpc.command(
            pursuer, lead, road_heading=0.0, yaw_rate=0.0,
            lead_slow=False, mode=MPCMode.PATH_TRACKING, path=plan.samples,
        )
        self.assertIsNone(mpc.last_fallback_reason)
        self.assertGreater(command.throttle, 0.70)

    def test_default_vehicle_model_right_side_commands_strong_throttle(self):
        pursuer = VehicleState(0.0, -10.0, 2.5, 25.0, 0.0, 1.0, 0.0)
        lead = VehicleState(0.0, 0.0, 0.0, 28.0, 0.0, 1.0, 0.0)
        planner = RecedingHorizonPlanner(
            limits=PlannerLimits(
                max_speed=MAX_MODEL_SPEED,
                max_acceleration=3.0,
                max_deceleration=2.5,
                max_lateral_acceleration=6.0,
            ),
        )
        plan = planner.plan(pursuer, goal=(40.0, 2.5), goal_speed=29.5)
        self.assertTrue(plan.samples)
        mpc = MPCRecoveryController(
            self.config, lane=RecoveryLane(0.0, 0.0, 0.0, half_width=3.5),
            vehicle_model=None,
        )
        command = mpc.command(
            pursuer, lead, road_heading=0.0, yaw_rate=0.0,
            lead_slow=False, mode=MPCMode.PATH_TRACKING, path=plan.samples,
        )
        self.assertEqual(mpc._prediction_states, 5)
        self.assertIsNone(mpc.last_fallback_reason)
        self.assertGreater(command.throttle, 0.70)

    def test_high_speed_etk800_path_tracking_tracks_gentle_highway_curve(self):
        speed = 38.0
        curvature = 0.0025  # ~400 m highway curve radius (~3.6 m/s^2 lateral accel)
        pursuer = VehicleState(0.0, 0.0, 0.0, speed, 0.0, 1.0, 0.0)
        lead = VehicleState(0.0, 12.0, 2.5, speed, 0.0, 1.0, 0.0)
        path = []
        x = y = heading = 0.0
        for i in range(1, HORIZON + 1):
            heading += curvature * speed * CONTROL_PERIOD
            x += speed * math.cos(heading) * CONTROL_PERIOD
            y += speed * math.sin(heading) * CONTROL_PERIOD
            path.append(
                TrajectorySample(i * CONTROL_PERIOD, x, y, heading, curvature, speed)
            )
        mpc = MPCRecoveryController(
            self.config, lane=RecoveryLane(0.0, 0.0, 0.0, half_width=3.5),
            path_tracking_max_speed=45.0, vehicle_model="etk800",
        )
        command = mpc.command(
            pursuer, lead, road_heading=0.0, yaw_rate=curvature * speed,
            lead_slow=False, mode=MPCMode.PATH_TRACKING, path=tuple(path),
        )
        self.assertIsNone(mpc.last_fallback_reason)
        self.assertLess(command.steering, 0.0)
        self.assertLessEqual(abs(command.steering), MAX_STEERING_STEP + 1e-9)


if __name__ == "__main__":
    unittest.main()
