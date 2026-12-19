import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_all_yaml_files_parse(self):
        config_paths = sorted((ROOT / "configs").rglob("*.yaml"))
        self.assertTrue(config_paths)
        for path in config_paths:
            with self.subTest(path=path.relative_to(ROOT)):
                config = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertIsInstance(config, dict)

    def test_main_config_uses_foreground_only_bias(self):
        path = ROOT / "configs/kitti/fgm_depth_192x640.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertEqual(config["mask_suppress_cross"], False)
        self.assertEqual(config["mask_bias"], 0.5)
        self.assertEqual(config["num_heads"], 8)
        self.assertEqual(config["num_kv_heads"], 2)


if __name__ == "__main__":
    unittest.main()
