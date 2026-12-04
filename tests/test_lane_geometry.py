"""Check lane observation behavior without starting BeamNG."""

import unittest

from controller import VehicleState
from controller.lane_geometry import LanePublisher, RoadStrip


class LaneGeometryTest(unittest.TestCase):
    def setUp(self):
        self.road = RoadStrip("road", [
            {"left": (x, 4, 0), "middle": (x, 0, 0), "right": (x, -4, 0)}
            for x in (0, 40, 80)
        ])
        self.publisher = self.make_publisher()

    def make_publisher(self):
        return LanePublisher(self.road, verified_start=10, verified_end=65, vehicle_width=2)

    def publish(self, time, x=32, y=2, hx=1, z=0):
        return self.publisher.publish(VehicleState(time, x, y, 0, 0, hx, 0), z=z)

    def test_publishes_at_10_hz_with_a_30_meter_preview(self):
        first = self.publish(0)
        self.assertEqual(first.status, "left")
        self.assertEqual(first.road_offset_m, 2)
        self.assertEqual(first.lane_offset_m, 0)
        self.assertEqual(first.preview_length_m, 30)
        self.assertEqual(len(first.divider), 31)
        self.assertEqual(first.lane_center[-1], (62, 2, 0))
        self.assertIsNone(self.publish(0.05))
        self.assertIs(self.publisher.latest, first)
        self.assertEqual(self.publish(0.10).time, 0.10)

    def test_retains_road_direction_through_a_spin_and_resets_with_simulation_time(self):
        first = self.publish(0.5)
        after_spin = self.publish(0.6, hx=-1)
        self.assertEqual(after_spin.status, "left")
        self.assertEqual(after_spin.road_heading_rad, first.road_heading_rad)
        self.assertEqual(after_spin.divider, first.divider)

        after_reset = self.publish(0.0, hx=-1)
        self.assertEqual(after_reset.status, "right")
        self.assertEqual(after_reset.lane_id, first.lane_id)
        self.assertEqual(after_reset.road_offset_m, -2)
        self.assertEqual(after_reset.preview_length_m, 22)
        self.assertEqual(after_reset.divider[-1], (10, 0, 0))
        self.assertEqual(after_reset.road_left[0], (32, -4, 0))

    def test_classifies_divider_and_road_edge_and_truncates_coverage(self):
        divider = self.publish(0, x=55, y=0.5)
        self.assertEqual(divider.status, "straddling")
        self.assertIsNone(divider.lane_id)
        self.assertEqual(divider.lane_center, ())
        self.assertEqual(divider.preview_length_m, 10)
        self.assertEqual(divider.divider[-1], (65, 0, 0))

        off_road = self.publish(0.1, x=55, y=4.5)
        self.assertEqual(off_road.status, "off_road")
        self.assertIsNone(off_road.lane_id)
        self.assertEqual(off_road.road_right[-1], (65, -4, 0))

        for observation in (self.publish(0.2, x=66), self.publish(0.3, z=8)):
            self.assertEqual(observation.status, "unknown")
            self.assertEqual(observation.preview_length_m, 0)
            self.assertEqual(observation.divider, ())


if __name__ == "__main__":
    unittest.main()
