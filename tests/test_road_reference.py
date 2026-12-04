"""Tests for converting BeamNG closest-road results into recovery lanes."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from controller.pit_trial import _road_lane_from_response  # noqa: E402


class RoadReferenceTest(unittest.TestCase):
    def test_orients_segment_with_traffic_and_accounts_for_vehicle_width(self):
        lane = _road_lane_from_response(
            "12.5,-4.0,0.0,-20.0",
            heading_hint=math.pi / 2,
            vehicle_width=2.0,
        )

        self.assertIsNotNone(lane)
        self.assertAlmostEqual(lane.x, 12.5)
        self.assertAlmostEqual(lane.y, -4.0)
        self.assertAlmostEqual(lane.heading, math.pi / 2)
        self.assertAlmostEqual(lane.half_width, 2.5)

    def test_rejects_missing_or_degenerate_road_segments(self):
        self.assertIsNone(_road_lane_from_response(
            "", heading_hint=0.0, vehicle_width=2.0,
        ))
        self.assertIsNone(_road_lane_from_response(
            "1,2,0,0", heading_hint=0.0, vehicle_width=2.0,
        ))


if __name__ == "__main__":
    unittest.main()
