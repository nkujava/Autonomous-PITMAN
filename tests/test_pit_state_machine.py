"""Offline tests for controller.PitStateMachine (no simulator needed).

Run from the repository root:  py -V:3.12 -m unittest discover tests
"""

import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from controller import PitConfig, PitStateMachine, State, VehicleState  # noqa: E402
from controller.recovery import RecoveryLane  # noqa: E402

SPEED = 10.0  # m/s, both cars heading +y


def car(t, x, y, heading=math.pi / 2, speed=SPEED):
    hx, hy = math.cos(heading), math.sin(heading)
    return VehicleState(t, x, y, hx * speed, hy * speed, hx, hy)


def lead_at(t, heading=math.pi / 2, speed=SPEED):
    return car(t, 0.0, SPEED * t, heading, speed)


def run_until(machine, pursuer_fn, lead_fn, t_end, dt=0.05, t0=0.0):
    t = t0
    while t <= t_end + 1e-9:
        machine.update(pursuer_fn(t), lead_fn(t))
        t += dt
    return t


class LeadFrameTest(unittest.TestCase):
    def test_right_side_is_positive_lateral(self):
        m = PitStateMachine()
        longitudinal, lateral = m.lead_frame(car(0, 2.4, -3.5), lead_at(0))
        self.assertAlmostEqual(longitudinal, -3.5)
        self.assertAlmostEqual(lateral, 2.4)

    def test_lineup_point_tracks_lead_pose_and_configured_side(self):
        config = PitConfig(side=-1, lineup_behind=4.0, lineup_lateral=2.0)
        m = PitStateMachine(config)
        lead = car(0, 10.0, 20.0, heading=0.0)
        aim_x, aim_y = m.lineup_point(lead)
        self.assertAlmostEqual(aim_x, 6.0)
        self.assertAlmostEqual(aim_y, 22.0)
        self.assertAlmostEqual(m.lineup_distance(car(0, aim_x, aim_y), lead), 0.0)

        moved_lead = car(1, 10.0, 20.0, heading=math.pi / 2)
        moved_x, moved_y = m.lineup_point(moved_lead)
        self.assertAlmostEqual(moved_x, 8.0)
        self.assertAlmostEqual(moved_y, 16.0)

    def test_left_side_pit_steers_toward_left_flank(self):
        machine = PitStateMachine(PitConfig(side=-1))
        machine._go(State.PIT, 0.0, "left-side PIT fixture")
        machine._road_heading = math.pi / 2
        pursuer = car(0.05, 0.0, -4.0)
        lead = lead_at(0.05)

        command = machine.update(pursuer, lead)

        self.assertLess(command.steering, 0.0)

    def test_line_up_steers_toward_configured_side(self):
        m = PitStateMachine()  # side = +1 (right)
        m._go(State.LINE_UP, 0.0, "steering fixture")
        m._lineup_staging = False
        cmd = m.update(car(0, 0.0, -6.0), lead_at(0))  # ~3.5 m from line-up point
        self.assertIs(m.state, State.LINE_UP)
        self.assertGreater(cmd.steering, 0.0)  # positive = right
        self.assertGreater(cmd.throttle, 0.0)  # behind the line-up point -> speed up

    def test_line_up_aim_stays_behind_lead_when_pursuer_is_far_back(self):
        lead = lead_at(0.0)
        pursuer = car(0.0, 0.0, -20.0)
        commands = []
        for lookahead in (30.0, 60.0):
            machine = PitStateMachine(PitConfig(lookahead=lookahead))
            machine._go(State.LINE_UP, 0.0, "safe approach fixture")
            commands.append(machine.update(pursuer, lead))

        self.assertAlmostEqual(commands[0].steering, commands[1].steering)

    def test_lineup_target_speed_includes_bounded_closing_speed(self):
        machine = PitStateMachine(PitConfig(lineup_behind=4.0, gap_gain=2.0))
        lead = lead_at(0.0)

        far_behind = car(0.0, 0.0, -14.0)
        aligned = car(0.0, 0.0, -4.0)
        ahead = car(0.0, 0.0, 2.0)

        self.assertAlmostEqual(machine.lineup_target_speed(far_behind, lead), 17.0)
        self.assertAlmostEqual(machine.lineup_target_speed(aligned, lead), 2.0)
        self.assertAlmostEqual(machine.lineup_target_speed(ahead, lead), 2.0)

    def test_closing_speed_tapers_until_the_exact_lineup_point(self):
        c = PitConfig(lineup_behind=4.0, lineup_lateral=2.4)
        machine = PitStateMachine(c)
        machine._go(State.LINE_UP, 0.0, "terminal match fixture")
        machine._lineup_staging = False
        lead = lead_at(0.0, speed=12.0)

        near_but_behind = car(0.0, c.lineup_lateral, -7.0, speed=12.0)
        at_point = car(0.0, c.lineup_lateral, -4.0, speed=12.0)
        far = car(0.0, c.lineup_lateral, -10.0, speed=12.0)

        self.assertGreater(machine.lineup_target_speed(near_but_behind, lead), 12.0)
        self.assertAlmostEqual(machine.lineup_target_speed(at_point, lead), 12.0)
        self.assertGreater(machine.lineup_target_speed(far, lead), 12.0)

    def test_final_planner_goal_predicts_the_moving_lineup_point(self):
        c = PitConfig(side=-1, lineup_behind=4.0, lineup_lateral=2.4)
        machine = PitStateMachine(c)
        lead = lead_at(0.0)
        machine._go(State.LINE_UP, 0.0, "terminal fixture")
        machine._lineup_staging = False

        pursuer = car(0.0, -2.4, -7.0)
        goal_x, goal_y = machine.lineup_planner_goal(
            pursuer, lead, min_lookahead=8.0,
        )
        goal = car(0.0, goal_x, goal_y)
        longitudinal, lateral = machine.lead_frame(goal, lead)

        self.assertAlmostEqual(
            longitudinal,
            -c.lineup_behind + lead.forward_speed * c.lineup_target_prediction_time,
        )
        self.assertAlmostEqual(lateral, c.side * c.lineup_lateral)

    def test_line_up_speed_control_uses_narrow_deadband(self):
        config = PitConfig(speed_tolerance=1.0, lineup_speed_deadband=0.25)
        lead = lead_at(0.0)

        within_window = PitStateMachine(config)
        within_window._go(State.LINE_UP, 0.0, "speed-window fixture")
        within_window._lineup_staging = False
        command = within_window.update(
            car(0.0, config.lineup_lateral, -config.lineup_behind, speed=SPEED + 0.5),
            lead,
        )
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)

        above_window = PitStateMachine(config)
        above_window._go(State.LINE_UP, 0.0, "speed-window fixture")
        above_window._lineup_staging = False
        command = above_window.update(
            car(0.0, config.lineup_lateral, -config.lineup_behind, speed=SPEED + 2.0),
            lead,
        )
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)

        below_window = PitStateMachine(config)
        below_window._go(State.LINE_UP, 0.0, "speed-window fixture")
        below_window._lineup_staging = False
        command = below_window.update(
            car(0.0, config.lineup_lateral, -config.lineup_behind, speed=SPEED - 2.0),
            lead,
        )
        self.assertGreater(command.throttle, 0.0)
        self.assertEqual(command.brake, 0.0)

    def test_pit_entry_waits_until_pursuer_is_adjacent_not_merely_nearby(self):
        c = PitConfig()
        machine = PitStateMachine(c)
        machine._go(State.LINE_UP, 0.0, "strict position fixture")
        machine._lineup_staging = False

        for t in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
            lead_speed = SPEED + 2.0 * t
            lead_position = SPEED * t + t * t
            lead = car(t, 0.0, lead_position, speed=lead_speed)
            pursuer = car(
                t,
                c.lineup_lateral,
                lead_position - c.lineup_behind - 1.0,
                speed=lead_speed - 0.5,
            )
            command = machine.update(pursuer, lead)

        self.assertIs(machine.state, State.LINE_UP)
        self.assertEqual(machine.pit_attempts, 0)
        self.assertGreater(command.throttle, 0.0)

    def test_pit_entry_waits_if_current_or_predicted_road_offset_is_outside(self):
        machine = PitStateMachine()
        machine._go(State.LINE_UP, 0.0, "road corridor fixture")
        machine._lineup_staging = False
        lane = RecoveryLane(0.0, 0.0, math.pi / 2, half_width=2.0)

        for t in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
            pursuer = car(
                t, machine.config.lineup_lateral,
                SPEED * t - machine.config.lineup_behind,
            )
            machine.update(pursuer, lead_at(t), road_lane=lane)

        self.assertIs(machine.state, State.LINE_UP)
        self.assertEqual(machine.pit_attempts, 0)

    def test_lineup_lookahead_grows_with_speed_and_softens_staging_turn(self):
        config = PitConfig(side=1, lineup_lookahead_time=0.75)
        machine = PitStateMachine(config)
        lead = lead_at(0.0)
        slow = car(0.0, 0.0, -23.0, speed=8.0)
        fast = car(0.0, 0.0, -23.0, speed=36.0)

        self.assertAlmostEqual(machine.lineup_lookahead(slow), config.lookahead)
        self.assertAlmostEqual(machine.lineup_lookahead(fast), 27.0)

        stage_longitudinal = (
            -config.lineup_behind - config.contact_longitudinal
            - config.lineup_staging_clearance
        )
        fixed_lookahead_steer = machine._track_offset_line(
            fast, lead, config.lineup_lateral, config.lookahead, config.max_steering,
            max_longitudinal=stage_longitudinal,
        )
        speed_scaled_steer = machine._track_offset_line(
            fast, lead, config.lineup_lateral, machine.lineup_lookahead(fast),
            config.max_steering, max_longitudinal=stage_longitudinal,
        )
        self.assertLess(abs(speed_scaled_steer), abs(fixed_lookahead_steer))


class VehicleGeometryTest(unittest.TestCase):
    def test_compact_lead_and_fullsize_pursuer(self):
        c = PitConfig.for_vehicles(4.3, 1.8, 5.3, 2.0)  # FCV lead, Grand Marshal pursuer
        self.assertAlmostEqual(c.lineup_behind, 0.3 * 4.3 + 2.65)
        self.assertAlmostEqual(c.lineup_lateral, 1.9 + 0.3)
        self.assertGreater(c.lineup_lateral, c.contact_lateral)  # no contact while lining up
        self.assertLess(c.pit_lateral, c.contact_lateral)        # PIT target forces contact

    def test_overrides_win(self):
        self.assertEqual(PitConfig.for_vehicles(4, 2, 5, 2, side=-1).side, -1)


class TransitionTest(unittest.TestCase):
    def aligned(self, t):
        c = self.machine.config
        return car(t, c.lineup_lateral, SPEED * t - c.lineup_behind)

    def setUp(self):
        self.machine = PitStateMachine()

    def run_while(self, state, pursuer_fn, lead_fn, t0, t_max):
        """Step while the machine is in ``state``; return the next time."""
        t = t0
        while self.machine.state is state and t < t_max:
            self.machine.update(pursuer_fn(t), lead_fn(t))
            t += 0.05
        return t

    def enter_pit(self):
        self.machine._go(State.LINE_UP, 0.0, "test begins at final line-up")
        self.machine._lineup_staging = False
        t = 0.0
        while self.machine.state is not State.PIT and t < 2.0:
            self.machine.update(self.aligned(t), lead_at(t))
            t += 0.05
        self.assertIs(self.machine.state, State.PIT)
        return t

    def enter_recover(self):
        """PIT, then Pursuer starts yawing left at 40 deg/s -> predicted loss of control."""
        t0 = self.enter_pit()
        spinning = lambda t: car(t, 1.5, SPEED * t - 3.0,  # noqa: E731
                                 heading=math.pi / 2 + math.radians(40) * (t - t0))
        t = self.run_while(State.PIT, spinning, lead_at, t0, t0 + 0.5)
        self.assertIs(self.machine.state, State.RECOVER)
        self.assertIn("predicted loss of control", self.machine.transitions[-1].reason)
        self.assertIn("after contact", self.machine.transitions[-1].reason)
        return t

    def test_pit_keeps_pushing_through_contact(self):
        t0 = self.enter_pit()
        contact = lambda t: car(t, 1.5, SPEED * t - 3.0)  # noqa: E731
        first = self.machine.update(contact(t0), lead_at(t0))
        run_until(self.machine, contact, lead_at, t0 + 1.5, t0=t0 + 0.05)
        later = self.machine.update(contact(t0 + 1.55), lead_at(t0 + 1.55))
        self.assertIs(self.machine.state, State.PIT)  # stable -> no exit on contact
        self.assertTrue(self.machine.contact_made)
        self.assertGreater(later.throttle, first.throttle)  # throttle ramps up
        self.assertEqual(later.brake, 0.0)

    def test_predictor_extrapolates_before_limit_is_reached(self):
        # Yaw rate is still below the pit_max_yaw_rate limit but rising fast
        # (250 deg/s^2), so it trips before the heading limit does.
        t0 = self.enter_pit()
        rate = lambda t: math.radians(250) * (t - t0)  # noqa: E731
        heading = lambda t: math.pi / 2 + 0.5 * math.radians(250) * (t - t0) ** 2  # noqa: E731
        ramp = lambda t: car(t, 1.5, SPEED * t - 3.0, heading=heading(t))  # noqa: E731
        t = t0
        while self.machine.state is State.PIT:
            self.machine.update(ramp(t), lead_at(t))
            t += 0.05
        self.assertIn("yaw rate", self.machine.transitions[-1].reason)
        self.assertLess(rate(t - 0.05), self.machine.config.pit_max_yaw_rate)

    def test_pit_defers_moderate_yaw_abort_until_contact_grace_expires(self):
        c = PitConfig(pit_contact_grace_time=0.6)
        machine = PitStateMachine(c)
        machine._road_heading = math.pi / 2
        machine._go(State.PIT, 0.0, "contact-grace fixture")
        lane = c.contact_lateral + 0.2
        pursuer = lambda t: car(t, lane, SPEED * t - c.lineup_behind)  # noqa: E731
        with patch.object(machine, "loss_of_control_warnings",
                          return_value=["yaw rate -86 deg/s"]), \
                patch.object(machine._stability, "predict",
                             return_value=(math.radians(86), 0.0, 0.0)):
            early = machine.update(pursuer(0.2), lead_at(0.2))
            self.assertIs(machine.state, State.PIT)
            self.assertGreater(early.throttle, 0.0)

            machine.update(pursuer(0.65), lead_at(0.65))

        self.assertIs(machine.state, State.RECOVER)
        self.assertIn("no contact", machine.transitions[-1].reason)

    def test_pit_does_not_defer_sideslip_warning_without_contact(self):
        c = PitConfig(pit_contact_grace_time=0.6)
        machine = PitStateMachine(c)
        machine._road_heading = math.pi / 2
        machine._go(State.PIT, 0.0, "slip-safety fixture")
        pursuer = car(0.05, c.contact_lateral + 0.2, SPEED * 0.05 - c.lineup_behind)
        with patch.object(machine, "loss_of_control_warnings",
                          return_value=["sideslip +13 deg"]), \
                patch.object(machine._stability, "predict",
                             return_value=(0.0, math.radians(13), 0.0)):
            machine.update(pursuer, lead_at(0.05))

        self.assertIs(machine.state, State.RECOVER)
        self.assertIn("sideslip", machine.transitions[-1].reason)

    def test_pit_does_not_defer_extreme_yaw_without_contact(self):
        c = PitConfig(pit_contact_grace_time=0.6)
        machine = PitStateMachine(c)
        machine._road_heading = math.pi / 2
        machine._go(State.PIT, 0.0, "hard-yaw fixture")
        pursuer = car(0.05, c.contact_lateral + 0.2, SPEED * 0.05 - c.lineup_behind)
        with patch.object(machine, "loss_of_control_warnings",
                          return_value=["yaw rate -130 deg/s"]), \
                patch.object(machine._stability, "predict",
                             return_value=(math.radians(130), 0.0, 0.0)):
            machine.update(pursuer, lead_at(0.05))

        self.assertIs(machine.state, State.RECOVER)
        self.assertIn("no contact", machine.transitions[-1].reason)

    def test_lead_spin_ends_pit(self):
        t0 = self.enter_pit()
        spun = lambda t: lead_at(t, heading=math.pi)  # noqa: E731
        run_until(self.machine, self.aligned, spun, t0 + 0.2, t0=t0)
        self.assertIs(self.machine.state, State.RECOVER)
        self.assertIn("Lead spun out", self.machine.transitions[-1].reason)

    def test_far_away_uses_chase_ai(self):
        far = lambda t: car(t, 0.0, SPEED * t - 20.0)  # noqa: E731
        run_until(self.machine, far, lead_at, 2.0)
        self.assertIs(self.machine.state, State.CHASE)
        self.assertTrue(self.machine.update(far(2.05), lead_at(2.05)).ai_chase)

    def test_chase_hands_over_within_chase_distance(self):
        self.machine = PitStateMachine(PitConfig(chase_distance=20.0))
        c = self.machine.config
        near = lambda t: car(t, c.lineup_lateral, SPEED * t - 20.0)  # noqa: E731
        cmd = self.machine.update(near(0), lead_at(0))
        self.assertIs(self.machine.state, State.LINE_UP)
        self.assertFalse(cmd.ai_chase)
        self.assertEqual(self.machine.transitions[-1].source, State.CHASE)

    def test_chase_handoff_waits_for_speed_and_safe_rear_position(self):
        config = PitConfig(chase_distance=20.0, chase_handoff_min_speed=6.0)
        stationary = PitStateMachine(config)
        c = stationary.config
        near_but_stopped = car(0.0, 0.0, -20.0, speed=0.0)
        self.assertTrue(stationary.update(near_but_stopped, lead_at(0.0)).ai_chase)
        self.assertIs(stationary.state, State.CHASE)

        too_far_forward = PitStateMachine(config)
        forward_of_stage = car(0.0, c.lineup_lateral, -c.lineup_behind - 1.0)
        self.assertTrue(too_far_forward.update(forward_of_stage, lead_at(0.0)).ai_chase)
        self.assertIs(too_far_forward.state, State.CHASE)

    def test_lineup_staging_point_is_behind_vehicle_footprints(self):
        machine = PitStateMachine(PitConfig(side=-1))
        lead = lead_at(0.0)
        stage_x, stage_y = machine.lineup_staging_point(lead)
        stage = car(0.0, stage_x, stage_y)
        longitudinal, lateral = machine.lead_frame(stage, lead)

        self.assertLessEqual(
            longitudinal,
            -machine.config.lineup_behind - machine.config.contact_longitudinal
            - machine.config.lineup_staging_clearance,
        )
        self.assertGreater(machine.config.side * lateral, machine.config.contact_lateral)

    def test_planner_waypoint_stays_forward_after_passing_staging_point(self):
        config = PitConfig(side=-1)
        machine = PitStateMachine(config)
        lead = lead_at(0.0)
        stage_longitudinal = (
            -config.lineup_behind - config.contact_longitudinal
            - config.lineup_staging_clearance
        )
        pursuer_longitudinal = stage_longitudinal + 2.0
        pursuer = car(
            0.0, config.side * config.lineup_lateral, pursuer_longitudinal,
        )

        goal_x, goal_y = machine.lineup_planner_goal(
            pursuer, lead, min_lookahead=8.0,
        )
        dx, dy = goal_x - pursuer.x, goal_y - pursuer.y
        forward_projection = dx * pursuer.hx + dy * pursuer.hy

        self.assertGreaterEqual(forward_projection, 8.0 - 1e-9)
        goal_state = car(0.0, goal_x, goal_y)
        _, goal_lateral = machine.lead_frame(goal_state, lead)
        self.assertAlmostEqual(goal_lateral, config.side * config.lineup_lateral)

    def test_staging_phase_requires_reaching_the_back_right_point(self):
        config = PitConfig(side=1)
        machine = PitStateMachine(config)
        lead = lead_at(0.0)
        target_longitudinal = (
            -config.lineup_behind - config.contact_longitudinal
            - config.lineup_staging_clearance
        )

        self.assertEqual(machine.lineup_phase, "rear-side staging")
        self.assertFalse(machine._lineup_stage_reached(
            -config.lineup_behind + config.longitudinal_tolerance + 0.1,
            config.lineup_lateral,
        ))
        self.assertFalse(machine._lineup_stage_reached(
            target_longitudinal, config.contact_lateral,
        ))
        self.assertTrue(machine._lineup_stage_reached(
            target_longitudinal, config.lineup_lateral,
        ))

        pursuer = car(0.0, config.lineup_lateral, SPEED * 0.0 + target_longitudinal)
        machine._go(State.LINE_UP, 0.0, "staging fixture")
        machine.update(pursuer, lead)
        self.assertEqual(machine.lineup_phase, "speed matching")

    def test_staging_completes_when_safe_lateral_offset_is_held_past_stage_point(self):
        config = PitConfig(side=1)
        machine = PitStateMachine(config)
        stage_longitudinal = (
            -config.lineup_behind - config.contact_longitudinal
            - config.lineup_staging_clearance
        )

        self.assertTrue(machine._lineup_stage_reached(
            stage_longitudinal + config.longitudinal_tolerance,
            config.lineup_lateral,
        ))
        self.assertTrue(machine._lineup_stage_reached(
            -config.lineup_behind, config.lineup_lateral,
        ))
        self.assertFalse(machine._lineup_stage_reached(
            -config.lineup_behind + config.longitudinal_tolerance + 0.1,
            config.lineup_lateral,
        ))

    def test_staging_fallback_does_not_turn_back_toward_a_passed_waypoint(self):
        config = PitConfig(side=1)
        machine = PitStateMachine(config)
        lead = lead_at(0.0)
        longitudinal = (
            -config.lineup_behind - config.contact_longitudinal
            - config.lineup_staging_clearance + 1.0
        )
        pursuer = car(0.0, config.lineup_lateral, longitudinal)
        steering = machine._track_offset_line(
            pursuer, lead, config.lineup_lateral, config.lookahead,
            config.max_steering, max_longitudinal=longitudinal - 1.0,
        )
        self.assertAlmostEqual(steering, 0.0)

    def test_pit_entry_waits_for_speed_match_after_staging(self):
        c = PitConfig(side=1, lineup_gap=0.5, entry_hold_time=0.2)
        machine = PitStateMachine(c)
        machine._go(State.LINE_UP, 0.0, "speed-match fixture")
        machine._lineup_staging = False
        faster_pursuer = lambda t: car(  # noqa: E731
            t, c.lineup_lateral, SPEED * t - c.lineup_behind, speed=SPEED + 3.0,
        )
        for t in (0.0, 0.05, 0.10, 0.15, 0.20):
            machine.update(faster_pursuer(t), lead_at(t))
        self.assertIs(machine.state, State.LINE_UP)
        self.assertEqual(machine.pit_attempts, 0)

        for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
            machine.update(car(t, c.lineup_lateral, SPEED * t - c.lineup_behind),
                           lead_at(t))
        self.assertIs(machine.state, State.PIT)
        self.assertEqual(machine.pit_attempts, 1)

    def test_pit_timeout_starts_when_line_up_transitions_to_pit(self):
        config = PitConfig(pit_timeout=1.0, entry_hold_time=0.2)
        machine = PitStateMachine(config)
        machine._go(State.LINE_UP, 0.0, "long line-up fixture")
        machine._lineup_staging = False

        for t in (2.0, 2.05, 2.10, 2.15, 2.20, 2.25):
            pursuer = car(
                t, config.lineup_lateral, SPEED * t - config.lineup_behind,
            )
            command = machine.update(pursuer, lead_at(t))
            if machine.state is State.PIT:
                break

        self.assertIs(machine.state, State.PIT)
        self.assertEqual(machine.transitions[-1].target, State.PIT)
        self.assertGreater(command.throttle, 0.0)
        self.assertLess(command.throttle, config.pit_max_throttle)

    def test_line_up_enters_pit_inside_speed_and_moving_waypoint_tolerances(self):
        c = PitConfig(
            speed_tolerance=1.5, longitudinal_tolerance=1.0,
            lateral_tolerance=0.9, entry_hold_time=0.2,
        )
        machine = PitStateMachine(c)
        machine._go(State.LINE_UP, 0.0, "tolerance-window fixture")
        machine._lineup_staging = False

        for t in (0.0, 0.05, 0.10, 0.15, 0.20):
            lead = lead_at(t)
            pursuer = car(
                t, c.lineup_lateral + 0.2,
                SPEED * t - c.lineup_behind + 0.5,
                speed=SPEED + 0.5,
            )
            machine.update(pursuer, lead)

        self.assertIs(machine.state, State.PIT)
        self.assertEqual(machine.pit_attempts, 1)

    def test_line_up_returns_to_chase_only_past_hysteresis(self):
        c = self.machine.config
        behind = lambda gap: (lambda t: car(t, c.lineup_lateral,  # noqa: E731
                                            SPEED * t - c.lineup_behind - gap))
        self.machine._go(State.LINE_UP, 0.0, "hysteresis fixture")
        self.machine._lineup_staging = False
        self.machine.update(behind(0.0)(0), lead_at(0))
        self.assertIs(self.machine.state, State.LINE_UP)
        self.machine.update(behind(c.chase_distance + 1.0)(0.05), lead_at(0.05))
        self.assertIs(self.machine.state, State.LINE_UP)  # inside the hysteresis band
        far = behind(c.chase_distance + c.chase_hysteresis + 1.0)
        t = 0.1
        while t < 0.1 + c.chase_reenter_hold - 0.05:
            self.machine.update(far(t), lead_at(t))
            self.assertIs(self.machine.state, State.LINE_UP)  # far, but not for long enough
            t += 0.05
        cmd = self.machine.update(far(t + 0.05), lead_at(t + 0.05))
        self.assertIs(self.machine.state, State.CHASE)
        self.assertTrue(cmd.ai_chase)

    def test_line_up_staging_does_not_return_to_chase_before_stage_is_reached(self):
        c = self.machine.config
        self.machine._go(State.LINE_UP, 0.0, "staging re-entry fixture")
        self.assertTrue(self.machine._lineup_staging)

        for t in (0.0, 0.5, 1.0, 1.5, 2.0):
            pursuer = car(t, c.side * c.lineup_lateral, SPEED * t - 50.0)
            command = self.machine.update(pursuer, lead_at(t))
            self.assertIs(self.machine.state, State.LINE_UP)
            self.assertFalse(command.ai_chase)

    def test_sustained_line_up_slip_transitions_to_recover(self):
        config = PitConfig(lineup_slip_hold_time=0.15)
        machine = PitStateMachine(config)
        machine._go(State.LINE_UP, 0.0, "line-up slip fixture")

        def pursuer(t, lateral_speed=0.0):
            return VehicleState(
                t, config.lineup_lateral, SPEED * t - config.lineup_behind,
                -lateral_speed, SPEED, 0.0, 1.0,
            )

        machine.update(pursuer(0.0, 3.0), lead_at(0.0, speed=15.0))
        machine.update(pursuer(0.05), lead_at(0.05, speed=15.0))
        machine.update(pursuer(0.10), lead_at(0.10, speed=15.0))
        machine.update(pursuer(0.15), lead_at(0.15, speed=15.0))
        machine.update(pursuer(0.20), lead_at(0.20, speed=15.0))
        # A brief slip can keep the predictor elevated for a moment, but its hold timer resets.
        self.assertIs(machine.state, State.LINE_UP)
        machine.update(pursuer(0.25, 3.0), lead_at(0.25, speed=15.0))
        machine.update(pursuer(0.30, 3.0), lead_at(0.30, speed=15.0))
        self.assertIs(machine.state, State.LINE_UP)
        machine.update(pursuer(0.35, 3.0), lead_at(0.35, speed=15.0))
        self.assertIs(machine.state, State.LINE_UP)
        machine.update(pursuer(0.40, 3.0), lead_at(0.40, speed=15.0))
        self.assertIs(machine.state, State.RECOVER)
        self.assertIn("line-up loss of control", machine.transitions[-1].reason)

    def test_planner_lateral_rejection_uses_bounded_stabilization_and_recovers(self):
        config = PitConfig(lineup_stabilization_hold_time=0.15)
        machine = PitStateMachine(config)
        machine._go(State.LINE_UP, 0.0, "lateral stabilization fixture")
        machine._lineup_staging = False

        def pursuer(t, lateral_speed):
            return VehicleState(
                t, config.lineup_lateral, SPEED * t - config.lineup_behind,
                -lateral_speed, SPEED, 0.0, 1.0,
            )

        command = machine.update(
            pursuer(0.0, 1.2), lead_at(0.0), lineup_lateral_speed_limit=1.0,
        )
        self.assertIs(machine.state, State.LINE_UP)
        self.assertTrue(machine.lineup_stabilizing)
        self.assertTrue(machine.lineup_stabilization_commanded)
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        self.assertAlmostEqual(command.steering, 0.08 * 1.2)
        self.assertLessEqual(command.brake, config.lineup_stabilization_max_brake)
        self.assertLessEqual(abs(command.steering), config.lineup_stabilization_max_steering)
        start_reason = machine.transitions[-1].reason
        self.assertIn("temporary stability-only", start_reason)
        self.assertIn("lateral_speed=+1.20", start_reason)
        self.assertIn("recoverable_threshold=1.00", start_reason)
        self.assertIn("throttle 0.00", start_reason)

        for t in (0.05, 0.10, 0.20):
            command = machine.update(
                pursuer(t, 0.7), lead_at(t), lineup_lateral_speed_limit=1.0,
            )
            self.assertEqual(command.throttle, 0.0)
        self.assertIs(machine.state, State.LINE_UP)
        self.assertFalse(machine.lineup_stabilizing)
        self.assertIn("response complete", machine.transitions[-1].reason)
        self.assertIn("resume LINE_UP", machine.transitions[-1].reason)

    def test_lateral_stabilization_coasts_without_throttle_at_low_speed(self):
        config = PitConfig()
        machine = PitStateMachine(config)
        machine._go(State.LINE_UP, 0.0, "low-speed lateral stabilization fixture")
        pursuer = VehicleState(
            0.0, config.lineup_lateral, -config.lineup_behind,
            -0.4, 1.0, 0.0, 1.0,
        )

        command = machine.update(
            pursuer, lead_at(0.0, speed=1.0), lineup_lateral_speed_limit=0.25,
        )

        self.assertTrue(machine.lineup_stabilization_commanded)
        self.assertEqual(command.throttle, 0.0)
        self.assertEqual(command.brake, 0.0)

    def test_planner_lateral_rejection_aborts_at_hard_safety_limit(self):
        config = PitConfig(lineup_stabilization_hard_lateral_speed=5.0)
        machine = PitStateMachine(config)
        machine._go(State.LINE_UP, 0.0, "hard lateral limit fixture")
        pursuer = VehicleState(
            0.0, config.lineup_lateral, -config.lineup_behind,
            -7.6, 40.0, 0.0, 1.0,
        )

        machine.update(pursuer, lead_at(0.0), lineup_lateral_speed_limit=6.0)

        self.assertIs(machine.state, State.RECOVER)
        reason = machine.transitions[-1].reason
        self.assertIn("hard limit exceeded", reason)
        self.assertIn("lateral_speed=+7.60", reason)
        self.assertIn("hard_threshold=7.50", reason)
        self.assertIn("response=RECOVER", reason)
        self.assertFalse(machine.lineup_stabilization_commanded)

    def test_lateral_threshold_chatter_does_not_toggle_stabilization(self):
        config = PitConfig(lineup_stabilization_hold_time=0.15)
        machine = PitStateMachine(config)
        machine._go(State.LINE_UP, 0.0, "threshold chatter fixture")
        machine._lineup_staging = False

        def update(t, lateral_speed):
            pursuer = VehicleState(
                t, config.lineup_lateral, SPEED * t - config.lineup_behind,
                -lateral_speed, SPEED, 0.0, 1.0,
            )
            return machine.update(
                pursuer, lead_at(t), lineup_lateral_speed_limit=1.0,
            )

        for t, lateral_speed in (
            (0.00, 1.05), (0.05, 0.95), (0.10, 1.02),
            (0.15, 0.97), (0.20, 1.01),
        ):
            command = update(t, lateral_speed)
            self.assertEqual(command.throttle, 0.0)
            self.assertTrue(machine.lineup_stabilizing)
            self.assertTrue(machine.lineup_stabilization_commanded)
            self.assertIs(machine.state, State.LINE_UP)
        self.assertEqual(
            sum("temporary stability-only" in transition.reason
                for transition in machine.transitions),
            1,
        )
        self.assertFalse(any("response complete" in transition.reason
                            for transition in machine.transitions))

    def test_lateral_stabilization_timeout_transitions_to_recover(self):
        config = PitConfig(lineup_stabilization_timeout=0.2)
        machine = PitStateMachine(config)
        machine._go(State.LINE_UP, 0.0, "lateral timeout fixture")

        def update(t):
            pursuer = VehicleState(
                t, config.lineup_lateral, SPEED * t - config.lineup_behind,
                -1.2, SPEED, 0.0, 1.0,
            )
            machine.update(pursuer, lead_at(t), lineup_lateral_speed_limit=1.0)

        update(0.0)
        update(0.1)
        update(0.2)
        self.assertIs(machine.state, State.RECOVER)
        self.assertIn("stabilization failed", machine.transitions[-1].reason)
        self.assertIn("recoverable_threshold=1.00", machine.transitions[-1].reason)
        self.assertIn("response=RECOVER", machine.transitions[-1].reason)

    def test_alignment_must_hold_before_pit(self):
        self.machine._go(State.LINE_UP, 0.0, "alignment fixture")
        self.machine._lineup_staging = False
        hold = self.machine.config.entry_hold_time
        t = run_until(self.machine, self.aligned, lead_at, 0.5 * hold)
        self.assertIs(self.machine.state, State.LINE_UP)  # held < entry_hold_time
        run_until(self.machine, self.aligned, lead_at, hold + 0.1, t0=t)
        self.assertIs(self.machine.state, State.PIT)

    def test_pit_entry_rejects_lateral_footprint_overlap(self):
        self.machine._go(State.LINE_UP, 0.0, "clearance fixture")
        self.machine._lineup_staging = False
        c = self.machine.config
        unsafe = lambda t: car(  # noqa: E731
            t, c.contact_lateral - 0.1, SPEED * t - c.lineup_behind,
        )
        run_until(self.machine, unsafe, lead_at, 1.0)

        self.assertIs(self.machine.state, State.LINE_UP)
        self.assertEqual(self.machine.pit_attempts, 0)

    def test_pit_timeout_goes_to_recover(self):
        t0 = self.enter_pit()
        limit = t0 + self.machine.config.pit_timeout + 0.5
        self.run_while(State.PIT, self.aligned, lead_at, t0, limit)
        self.assertIs(self.machine.state, State.RECOVER)
        self.assertIn("PIT timeout", self.machine.transitions[-1].reason)

    def test_recover_to_line_up_when_lead_still_driving(self):
        t0 = self.enter_recover()
        self.run_while(State.RECOVER, self.aligned, lead_at, t0, t0 + 10.0)
        self.assertEqual(self.machine.transitions[-1].target, State.LINE_UP)
        self.assertIn("Lead still driving", self.machine.transitions[-1].reason)

    def test_unstable_recovery_timeout_stops_instead_of_resuming_line_up(self):
        t0 = self.enter_recover()
        c = self.machine.config
        unstable = lambda t: car(  # noqa: E731
            t, c.lineup_lateral, SPEED * t - c.lineup_behind,
            heading=math.pi / 2 + math.radians(25),
        )
        t = t0
        while t < t0 + c.recover_timeout + 0.1 and self.machine.state is State.RECOVER:
            command = self.machine.update(unstable(t), lead_at(t))
            t += 0.05

        self.assertIs(self.machine.state, State.STOP)
        self.assertEqual(self.machine.transitions[-1].target, State.STOP)
        self.assertIn("controlled stop", self.machine.transitions[-1].reason)
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)

    def test_no_chase_during_cooldown_after_collision(self):
        c = self.machine.config
        t0 = self.enter_recover()   # includes contact with Lead during the PIT
        self.run_while(State.RECOVER, self.aligned, lead_at, t0, t0 + 10.0)
        self.assertIs(self.machine.state, State.LINE_UP)
        self.machine._lineup_staging = False  # recovery tests the post-staging retry
        pit_end = self.machine.last_collision_time
        self.assertIsNotNone(pit_end)
        far = lambda t: car(t, c.lineup_lateral,  # noqa: E731
                            SPEED * t - c.lineup_behind - c.chase_distance
                            - c.chase_hysteresis - c.contact_longitudinal
                            - c.lineup_staging_clearance - 5)
        t = self.machine.transitions[-1].time + 0.05
        while t < pit_end + c.chase_cooldown - 0.1:
            cmd = self.machine.update(far(t), lead_at(t))
            self.assertIs(self.machine.state, State.LINE_UP)   # far, but still cooling down
            self.assertFalse(cmd.ai_chase)
            t += 0.05
        while t < pit_end + c.chase_cooldown + c.chase_reenter_hold + 0.1:
            cmd = self.machine.update(far(t), lead_at(t))
            t += 0.05
        self.assertIs(self.machine.state, State.CHASE)          # cooldown over
        self.assertTrue(cmd.ai_chase)

    def test_no_collision_means_no_cooldown(self):
        c = self.machine.config
        behind = lambda t: car(t, c.lineup_lateral,  # noqa: E731
                               SPEED * t - c.lineup_behind - c.chase_distance - c.chase_hysteresis - 5)
        self.machine._go(State.LINE_UP, 0.0, "no-collision fixture")
        self.machine._lineup_staging = False
        self.machine.update(self.aligned(0), lead_at(0))           # LINE_UP, no contact
        t = 0.05
        while self.machine.state is State.LINE_UP and t < 3.0:
            self.machine.update(behind(t), lead_at(t))
            t += 0.05
        self.assertIsNone(self.machine.last_collision_time)
        self.assertIs(self.machine.state, State.CHASE)              # only the 1 s hold applied
        self.assertLess(t, c.chase_reenter_hold + 0.2)

    def test_spun_but_moving_lead_is_not_pitted(self):
        t0 = self.enter_recover()
        spun = lambda t: lead_at(t, heading=math.pi, speed=8.0)  # noqa: E731  (~18 mph)
        self.run_while(State.RECOVER, self.aligned, spun, t0, t0 + 10.0)
        self.assertEqual(self.machine.transitions[-1].target, State.LINE_UP)
        self.assertFalse(self.machine.done)

    def test_recover_holds_and_never_accelerates_while_lead_slow(self):
        c = self.machine.config
        t0 = self.enter_recover()
        crawling = lambda t: lead_at(t, speed=2.0)  # noqa: E731  (~4.5 mph, not stopped)
        t = t0
        while t < t0 + c.recover_timeout + 2.0:      # well past the normal timeout
            cmd = self.machine.update(self.aligned(t), crawling(t))
            self.assertIs(self.machine.state, State.RECOVER)
            self.assertEqual(cmd.throttle, 0.0)
            self.assertGreater(cmd.brake, 0.0)
            t += 0.05

    def test_recover_resumes_once_lead_speeds_up(self):
        c = self.machine.config
        t0 = self.enter_recover()
        t = t0
        for _ in range(40):                          # 2 s with Lead slow
            self.machine.update(self.aligned(t), lead_at(t, speed=2.0)); t += 0.05
        self.assertIs(self.machine.state, State.RECOVER)
        between = (c.recover_lead_slow_speed + c.recover_lead_resume_speed) / 2
        for _ in range(20):                          # inside the hysteresis band: still waiting
            self.machine.update(self.aligned(t), lead_at(t, speed=between)); t += 0.05
        self.assertIs(self.machine.state, State.RECOVER)
        self.machine.update(self.aligned(t), lead_at(t, speed=c.recover_lead_resume_speed + 1))
        self.assertIs(self.machine.state, State.LINE_UP)

    def test_recover_matches_faster_lead_with_capped_throttle(self):
        c = self.machine.config
        t0 = self.enter_recover()
        slow_pursuer = lambda t: car(t, c.lineup_lateral, SPEED * t - c.lineup_behind, speed=5.0)  # noqa: E731
        cmd = None
        for i in range(10):                          # before RECOVER can settle
            t = t0 + 0.05 * i
            cmd = self.machine.update(slow_pursuer(t), lead_at(t))   # Lead at 10 m/s
        self.assertIs(self.machine.state, State.RECOVER)
        self.assertGreater(cmd.throttle, 0.0)
        self.assertLessEqual(cmd.throttle, c.recover_max_throttle)

    def test_recover_to_stop_when_lead_stopped(self):
        t0 = self.enter_recover()
        stopped = lambda t: lead_at(t, heading=math.pi, speed=0.0)  # noqa: E731
        run_until(self.machine, self.aligned, stopped, t0 + 2.0, t0=t0)
        self.assertIs(self.machine.state, State.STOP)
        self.assertIn("Lead stopped", self.machine.transitions[-1].reason)

    def test_lead_stopping_after_attempt_ends_from_line_up(self):
        t0 = self.enter_recover()
        self.run_while(State.RECOVER, self.aligned, lead_at, t0, t0 + 10.0)
        self.assertIs(self.machine.state, State.LINE_UP)
        t1 = self.machine.transitions[-1].time + 0.05
        stopped = lambda t: lead_at(t, speed=0.0)  # noqa: E731
        run_until(self.machine, self.aligned, stopped, t1 + 1.0, t0=t1)
        self.assertIs(self.machine.state, State.STOP)

    def test_stationary_lead_before_any_attempt_is_not_pitted(self):
        stopped = lambda t: lead_at(t, speed=0.0)  # noqa: E731
        self.machine._go(State.LINE_UP, 0.0, "stationary lead fixture")
        self.machine._lineup_staging = False
        run_until(self.machine, self.aligned, stopped, 3.0)
        self.assertEqual(self.machine.pit_attempts, 0)
        self.assertIs(self.machine.state, State.LINE_UP)  # min_lead_speed blocks PIT, no STOP

    def test_stop_parks_when_slow(self):
        t0 = self.enter_recover()
        spun = lambda t: lead_at(t, heading=math.pi, speed=0.0)  # noqa: E731
        run_until(self.machine, self.aligned, spun, t0 + 2.0, t0=t0)
        cmd = self.machine.update(car(t0 + 3, 2.4, 0.0, speed=0.1), spun(t0 + 3))
        self.assertEqual((cmd.brake, cmd.parkingbrake), (1.0, 1.0))

    def test_stop_waits_when_sliding_sideways_with_zero_forward_speed(self):
        t0 = self.enter_recover()
        spun = lambda t: lead_at(t, heading=math.pi, speed=0.0)  # noqa: E731
        run_until(self.machine, self.aligned, spun, t0 + 2.0, t0=t0)
        sideways = VehicleState(t0 + 3, 2.4, 0.0, -2.0, 0.0, 0.0, 1.0)
        cmd = self.machine.update(sideways, spun(t0 + 3))
        self.assertEqual((cmd.brake, cmd.parkingbrake), (1.0, 0.0))

    def test_lineup_stabilization_still_escalates_on_sustained_high_yaw_rate(self):
        config = PitConfig(lineup_slip_hold_time=0.10, lineup_stabilization_timeout=1.0)
        machine = PitStateMachine(config)
        machine._go(State.LINE_UP, 0.0, "stabilization escalation fixture")
        yaw = math.radians(80.0)
        for i in range(4):
            t = 0.05 * i
            pursuer = VehicleState(
                t, config.lineup_lateral, SPEED * t - config.lineup_behind,
                -1.2, SPEED, math.cos(math.pi / 2 + yaw * t), math.sin(math.pi / 2 + yaw * t),
            )
            machine.update(pursuer, lead_at(t), lineup_lateral_speed_limit=1.0)
        self.assertIs(machine.state, State.RECOVER)
        self.assertIn("line-up loss of control", machine.transitions[-1].reason)

    def test_stability_predictor_wraps_heading_error_across_pi(self):
        predictor = self.machine._stability
        predictor.update(0.0, 0.0, 0.0, math.radians(179.0))
        predictor.update(0.05, 0.0, 0.0, math.radians(-179.0))
        self.assertLess(abs(predictor.rates[2]), math.radians(50.0))

    def test_auto_side_selects_open_flank_from_lead_road_position(self):
        lane = RecoveryLane(0.0, 0.0, math.pi / 2, half_width=2.8)
        for lead_x, expected_side in ((-1.5, 1), (1.5, -1)):
            with self.subTest(lead_x=lead_x, expected_side=expected_side):
                config = PitConfig(
                    side=-expected_side, side_mode="auto", chase_distance=15.0, entry_hold_time=0.1,
                )
                machine = PitStateMachine(config)
                # Enter CHASE then LINE_UP with Lead offset to one side of the road.
                lead = car(0.0, lead_x, 30.0)
                staging_offset = (
                    config.lineup_behind + config.contact_longitudinal + config.lineup_staging_clearance
                )
                pursuer = car(0.0, lead_x + expected_side * config.lineup_lateral, 30.0 - staging_offset)
                machine.update(pursuer, lead, road_lane=lane)
                self.assertEqual(machine.active_side, expected_side)
                self.assertIs(machine.state, State.LINE_UP)
                # Observe Lead briefly in staging, then hold aligned on the open flank into PIT.
                for i in range(1, 12):
                    t = 0.05 * i
                    machine.update(
                        car(t, lead_x + expected_side * config.lineup_lateral,
                            30.0 + SPEED * t - staging_offset + 0.5),
                        car(t, lead_x, 30.0 + SPEED * t),
                        road_lane=lane,
                    )
                for i in range(12, 22):
                    t = 0.05 * i
                    l = car(t, lead_x, 30.0 + SPEED * t)
                    p = car(
                        t,
                        lead_x + expected_side * config.lineup_lateral,
                        30.0 + SPEED * t - config.lineup_behind,
                    )
                    machine.update(p, l, road_lane=lane)
                self.assertIs(machine.state, State.PIT)
                self.assertEqual(machine.active_side, expected_side)

    def test_auto_side_waits_in_staging_while_weaving_then_commits_without_flip_flopping(self):
        lane = RecoveryLane(0.0, 0.0, math.pi / 2, half_width=3.0)
        config = PitConfig(
            side=-1, side_mode="auto", chase_distance=25.0,
            side_decision_window=1.0, side_weave_threshold=0.8,
            side_weave_wait_timeout=1.2, side_commit_hold=2.5,
        )
        machine = PitStateMachine(config)
        machine._go(State.LINE_UP, 0.0, "test weave entry")
        # Lead snakes sinusoidally +/-1.1 m across the centerline with period 1.2 s.
        def weaving_lead(t):
            x = 1.1 * math.sin(2 * math.pi * t / 1.2)
            vx = 1.1 * (2 * math.pi / 1.2) * math.cos(2 * math.pi * t / 1.2)
            heading = math.atan2(SPEED, vx)
            return VehicleState(t, x, SPEED * t, vx, SPEED, math.cos(heading), math.sin(heading))

        # Before weave wait timeout elapses, even if pursuer is at staging geometry, stay in staging.
        for i in range(1, 20):
            t = 0.05 * i
            l = weaving_lead(t)
            p = car(t, l.x + machine.active_side * config.lineup_lateral,
                    SPEED * t - config.lineup_behind - config.contact_longitudinal - 0.5)
            machine.update(p, l, road_lane=lane)
        self.assertTrue(machine.lead_weaving)
        self.assertEqual(machine.lineup_phase, "rear-side staging")

        # Goal should stay road-aligned (x close to lead.x + side*lat) rather than chasing lead.vx*t_pred.
        goal_x, _ = machine.lineup_planner_goal(
            car(0.95, 0.0, 0.0), weaving_lead(0.95),
        )
        lead_now = weaving_lead(0.95)
        self.assertAlmostEqual(goal_x, lead_now.x + machine.active_side * config.lineup_lateral, delta=0.15)

        # Past side_weave_wait_timeout, machine commits to one side and refuses to flip-flop during hold.
        for i in range(20, 45):
            t = 0.05 * i
            l = weaving_lead(t)
            p = car(t, l.x + machine.active_side * config.lineup_lateral,
                    SPEED * t - config.lineup_behind - config.contact_longitudinal - 0.5)
            machine.update(p, l, road_lane=lane)
        sides_after_commit = []
        for i in range(45, 80):
            t = 0.05 * i
            l = weaving_lead(t)
            p = car(t, machine.active_side * config.lineup_lateral, SPEED * t - config.lineup_behind)
            machine.update(p, l, road_lane=lane)
            sides_after_commit.append(machine.active_side)
        self.assertEqual(len(set(sides_after_commit)), 1)
        self.assertIsNotNone(machine._side_commit_until)

    def test_auto_side_rearms_staging_before_switching_when_committed_flank_blocked(self):
        lane = RecoveryLane(0.0, 0.0, math.pi / 2, half_width=2.8)
        config = PitConfig(
            side=1, side_mode="auto", side_blocked_hold=0.3, side_commit_hold=3.0,
        )
        machine = PitStateMachine(config)
        machine._go(State.LINE_UP, 0.0, "test blocked switch")
        # Observe centered Lead through the initial staging window, then clear staging on +1.
        for i in range(12):
            t = 0.05 * i
            p = car(t, config.lineup_lateral,
                    SPEED * t - config.lineup_behind - config.contact_longitudinal - 0.5)
            machine.update(p, car(t, 0.0, SPEED * t), road_lane=lane)
        self.assertEqual(machine.active_side, 1)
        self.assertEqual(machine.lineup_phase, "speed matching")

        # Now Lead drifts far toward the right road edge (x = +1.5 m -> right flank at +3.9 > 2.8).
        for i in range(12, 26):
            t = 0.05 * i
            l = car(t, 1.5, SPEED * t)
            p = car(t, 1.5 + config.lineup_lateral, SPEED * t - config.lineup_behind)
            machine.update(p, l, road_lane=lane)
        self.assertEqual(machine.active_side, -1)
        self.assertEqual(machine.lineup_phase, "rear-side staging")


if __name__ == "__main__":
    unittest.main()
