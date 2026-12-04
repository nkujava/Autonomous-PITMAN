"""Check the right-lane handoff and verified road limits without BeamNG."""

import math
import unittest

from controller import PitConfig, VehicleState
from controller.lane_geometry import LanePublisher, RoadStrip
from controller.mpc_recovery import HORIZON, MPCRecoveryController
from controller.recovery import RecoveryLane
from controller.road_recovery import RoadCorridor, RoadRecovery, VehicleFootprint


class RoadRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.road = RoadStrip("test", [
            {"left": (x, 4, 0), "middle": (x, 0, 0), "right": (x, -4, 0)}
            for x in (0, 40, 80)
        ])
        self.config = PitConfig()
        self.footprint = VehicleFootprint(1.0, 2.3)
        self.guidance = RoadRecovery(self.config, self.footprint)
        self.publisher = LanePublisher(self.road, verified_start=10, verified_end=65, vehicle_width=2)

    def sample(self, t, *, x=25.0, y=1.5, yaw=0.0, direction=1):
        state = VehicleState(t, x, y, direction * 11, 0, direction, 0)
        self.publisher.publish(state, z=0)
        return state, self.guidance.reference(state, yaw, self.publisher.latest)

    def test_left_lane_uses_full_width_until_stable_and_then_targets_right(self):
        _, reference = self.sample(0, yaw=math.radians(16))
        self.assertEqual(reference.phase, "stabilize")
        self.assertLess(reference.bounds[0][0], -2)
        self.assertGreater(reference.bounds[0][1], 2)
        self.assertFalse(reference.path)
        self.assertEqual(self.sample(0.1)[1].phase, "stabilize")
        state, reference = self.sample(0.6)
        self.assertEqual(reference.phase, "return_right")
        self.assertEqual(len(reference.path), HORIZON)
        self.assertLess(reference.path[-1].y, state.y)
        self.assertTrue(all(point.target_speed > 0 for point in reference.path))
        corridor = RoadCorridor.from_observation(self.publisher.latest, state.time, self.footprint)
        self.assertTrue(all(corridor.contains(point) for point in reference.path))

        controller = MPCRecoveryController(self.config, lane=RecoveryLane(25, 1.5, 0, 3), smooth_recovery=True)
        controller.command(state, state, road_heading=0, yaw_rate=0, lead_slow=False,
                           lane=reference.lane, path=reference.path, road_bounds=reference.bounds)
        self.assertTrue(controller.last_used_recovery_path)
        self.assertIsNone(controller.last_fallback_reason)
        self.assertEqual(self.sample(0.7, yaw=math.radians(20))[1].phase, "stabilize")

    def test_right_lane_is_relative_to_travel_direction(self):
        self.sample(0, x=40, y=-2, direction=-1)
        _, reference = self.sample(0.5, x=40, y=-2, direction=-1)
        self.assertEqual(reference.phase, "return_right")
        self.assertGreater(reference.path[-1].y, -2)

    def test_outer_edge_is_soft_and_prompts_an_inward_correction(self):
        state, reference = self.sample(0, y=3.2)
        self.assertLess(reference.edge_clearance, 0)
        controller = MPCRecoveryController(self.config, lane=RecoveryLane(25, 3.2, 0, 3), smooth_recovery=True)
        command = controller.command(state, state, road_heading=0, yaw_rate=0, lead_slow=False,
                                     lane=reference.lane, road_bounds=reference.bounds)
        self.assertIsNone(controller.last_fallback_reason)
        self.assertGreater(command.steering, 0.0)
        self.assertEqual(command.throttle, 0.0)

    def test_already_centered_geometry_truncation_and_stale_feed(self):
        self.sample(0, y=-2)
        _, centered = self.sample(0.5, y=-2)
        self.assertEqual(centered.phase, "right_lane")
        self.assertFalse(centered.path)
        _, short = self.sample(0.6, x=59)
        self.assertEqual(short.phase, "stabilize")
        self.assertTrue(short.plan_failure)
        self.assertTrue(math.isfinite(short.bounds[0][1]))
        self.assertEqual(short.bounds[-1], (-math.inf, math.inf))
        state = VehicleState(0.8, 59, -2, 11, 0, 1, 0)
        self.assertEqual(self.guidance.reference(state, 0, self.publisher.latest).phase, "geometry_unavailable")


if __name__ == "__main__":
    unittest.main()
