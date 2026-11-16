import ast
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def configuration():
    # Execute only configuration assignments, without importing ML or contacting hardware.
    module = ast.parse((ROOT / "robo2.py").read_text())
    names = {"ESP32_IP", "ESP32_CAPTURE_URL", "ESP32_SERVO_URL", "YOLO_WEIGHTS"}
    body = [node for node in module.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)]
    scope = {"os": os, "Path": Path, "__file__": str(ROOT / "robo2.py")}
    exec(compile(ast.Module(body=body, type_ignores=[]), "controller-config", "exec"), scope)
    return scope


class ConfigTests(unittest.TestCase):
    def test_bundled_weights_resolve_from_another_directory(self):
        previous = Path.cwd()
        with patch.dict(os.environ, {}, clear=True), tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                self.assertTrue(configuration()["YOLO_WEIGHTS"].is_file())
            finally:
                os.chdir(previous)

    def test_environment_overrides(self):
        with patch.dict(os.environ, {"ESP32_IP": "192.0.2.1", "ESP32_CAPTURE_URL": "http://192.0.2.2/capture", "YOLO_WEIGHTS": "custom.pt"}):
            values = configuration()
        self.assertEqual(values["YOLO_WEIGHTS"], Path("custom.pt"))
        self.assertEqual(values["ESP32_SERVO_URL"], "http://192.0.2.1/servo")
        self.assertEqual(values["ESP32_CAPTURE_URL"], "http://192.0.2.2/capture")


if __name__ == "__main__":
    unittest.main()
