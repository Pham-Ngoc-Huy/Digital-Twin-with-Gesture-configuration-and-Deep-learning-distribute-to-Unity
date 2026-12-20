from typing import Tuple

import numpy as np

from .anthropometric import AnthropometricModel
from .axis_of_rotation import CalibrationAxisOfRotation
from .base import AnatomicalCalibration
from .center_of_rotation import CalibrationCenterOfRotation


class CalibrationPipeline(AnatomicalCalibration):
    def __init__(self, hands_cfg_path: str | None = None):
        super().__init__(hands_cfg_path=hands_cfg_path)

        self.calibration_cor = CalibrationCenterOfRotation(
            hands_cfg_path=hands_cfg_path
        )

        self.calibration_aor = CalibrationAxisOfRotation(hands_cfg_path=hands_cfg_path)

        self.anthropometric_models = AnthropometricModel(hands_cfg_path=hands_cfg_path)

        self.next_calibration_anthropometric_attempt = self.hands_cfg[
            "calibration"
        ].get("next_calibration_anthropometric_attempt", 100)

        self.max_calibration_anthropometric_attempt = self.hands_cfg["calibration"].get(
            "max_calibration_anthropometric_attempt", 300
        )

    def process(
        self,
        local_state: dict,
        d_ref: np.ndarray,
    ) -> Tuple:
        calibration_cor_state = None

        if self.calibration_cor.is_configured:
            calibration_cor_state = {
                finger: self.calibration_cor.process(
                    finger=finger,
                    finger_data=finger_data,
                    d_ref=d_ref,
                )
                for finger, finger_data in local_state.items()
                if finger != "wrist"
            }

        calibration_aor_state = None

        if self.calibration_aor.is_configured and calibration_cor_state is not None:
            calibration_aor_state = self.calibration_aor.process(
                cor_dict=calibration_cor_state, hand_dict=local_state
            )

        return calibration_cor_state, calibration_aor_state

    def process_anthropometric(self, calibration_data: list) -> dict:
        return self.anthropometric_models.process(calibration_data=calibration_data)
