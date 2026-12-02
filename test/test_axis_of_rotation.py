from src.process import CalibrationAxisOfRotation

from .base import TestCases

HAND_CONFIG_PATH = "src/process/config/cfg.yaml"


class TestAxisOfRotation(TestCases):
    def setup_method(self):
        self.calibration_aor = CalibrationAxisOfRotation(
            hands_cfg_path=HAND_CONFIG_PATH
        )

    def _axis_of_rotation_check(self):
        pass

    def run(self):
        pass

    def test_run(self):
        self.run()
