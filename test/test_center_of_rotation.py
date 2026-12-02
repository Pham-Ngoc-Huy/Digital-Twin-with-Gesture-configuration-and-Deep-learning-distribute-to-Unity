from src.process import CalibrationCenterOfRotation

from .base import TestCases

HAND_CONFIG_PATH = "src/process/config/cfg.yaml"


class TestCenterOfRotation(TestCases):
    def setup_method(self):
        self.calibration_cor = CalibrationCenterOfRotation(
            hands_cfg_path=HAND_CONFIG_PATH
        )

    def _center_of_rotation_check(self, cor_state):
        expected_frames = {"proximal", "intermediate", "distal"}

        total_joints = 0  # noqa: F841
        valid_joints = 0  # noqa: F841

        for finger_name, finger_result in cor_state.items():
            assert set(finger_result.keys()) == expected_frames, (
                f"{finger_name}: unexpected frame keys {finger_result.keys()}"
            )
        pass

    def run(self):
        pass

    def test_run(self):
        self.run()
