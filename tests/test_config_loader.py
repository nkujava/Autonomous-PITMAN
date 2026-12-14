"""Tests for controller/configs/ parameter files."""

import math
import sys
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from controller import PitConfig  # noqa: E402
from controller.config_loader import CONFIG_DIR, load_pit_overrides  # noqa: E402


class ConfigFileTest(unittest.TestCase):
    def test_default_matches_code_defaults(self):
        loaded = PitConfig(**load_pit_overrides("default"))
        default = PitConfig()
        self.assertEqual(loaded.lineup_controller, "mpc")
        for f in fields(PitConfig):
            if f.name == "lineup_controller":
                continue
            loaded_value = getattr(loaded, f.name)
            default_value = getattr(default, f.name)
            if isinstance(default_value, str):
                self.assertEqual(loaded_value, default_value, msg=f.name)
            else:
                self.assertAlmostEqual(loaded_value, default_value, msg=f.name)

    def test_angles_are_degrees_in_file(self):
        self.assertAlmostEqual(load_pit_overrides("default")["pit_max_yaw_rate"],
                               math.radians(80))
        self.assertAlmostEqual(load_pit_overrides("default")["lineup_max_yaw_rate"],
                               math.radians(65))
        self.assertAlmostEqual(load_pit_overrides("default")["lineup_max_slip"],
                               math.radians(12))

    def test_left_side_variant_uses_early_path_tracking_handoff(self):
        overrides = load_pit_overrides("left_side")
        self.assertEqual(overrides["side"], -1)
        self.assertEqual(overrides["chase_distance"], 20.0)
        self.assertEqual(overrides["chase_reenter_hold"], 1.5)
        config = PitConfig.for_vehicles(4.3, 1.8, 5.3, 2.0, **overrides)
        self.assertEqual(config.side, -1)
        self.assertEqual(config.chase_distance, 20.0)
        self.assertEqual(config.chase_speed_margin, PitConfig().chase_speed_margin)
        self.assertEqual(config.max_closing_speed, PitConfig().max_closing_speed)
        self.assertAlmostEqual(config.lineup_lateral, 1.9 + config.lineup_gap)
        self.assertAlmostEqual(config.pit_lateral, 1.9 - config.pit_depth)

    def test_right_side_variant_uses_small_dynamic_speed_margin(self):
        overrides = load_pit_overrides("right_side")
        config = PitConfig.for_vehicles(4.3, 1.8, 5.3, 2.0, **overrides)

        self.assertEqual(config.side, 1)
        self.assertEqual(config.chase_speed_margin, 2.0)
        self.assertEqual(config.max_closing_speed, 2.0)

    def test_auto_side_variant_enables_dynamic_side_selection(self):
        overrides = load_pit_overrides("auto_side")
        config = PitConfig.for_vehicles(4.3, 1.8, 5.3, 2.0, **overrides)

        self.assertEqual(config.side_mode, "auto")
        self.assertEqual(config.chase_distance, 20.0)
        self.assertEqual(config.side, -1)

    def test_every_config_file_loads(self):
        for path in CONFIG_DIR.glob("*.yaml"):
            PitConfig.for_vehicles(4.3, 1.8, 5.3, 2.0, **load_pit_overrides(path))

    def test_unknown_key_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "typo.yaml"
            path.write_text("pit_max_yawrate: 30\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pit_max_yawrate"):
                load_pit_overrides(path)

    def test_missing_config_lists_available(self):
        with self.assertRaisesRegex(FileNotFoundError, "default"):
            load_pit_overrides("does_not_exist")

    def test_geometry_knobs_drive_derived_values(self):
        c = PitConfig.for_vehicles(4.3, 1.8, 5.3, 2.0, pit_depth=1.0, lineup_gap=0.5)
        self.assertAlmostEqual(c.pit_lateral, 1.9 - 1.0)
        self.assertAlmostEqual(c.lineup_lateral, 1.9 + 0.5)


if __name__ == "__main__":
    unittest.main()
