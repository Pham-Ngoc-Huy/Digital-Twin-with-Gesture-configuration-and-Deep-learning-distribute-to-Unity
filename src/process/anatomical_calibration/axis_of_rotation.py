from typing import Dict, Optional

import numpy as np

from src.utils import Normalize

from .base import AnatomicalCalibration


class CalibrationAxisOfRotation(AnatomicalCalibration):
    """
    this function is using for calibrated all the inputs landmarks
    following right axis-of-rotation
    """

    def __init__(
        self,
        hands_cfg_path: str | None = None,
    ):
        super().__init__(hands_cfg_path=hands_cfg_path)

        self.fingers_name = self.hands_cfg.get("fingers_name", {})
        self.frames_mapping = self.hands_cfg.get("frames_mapping", {})
        self.thumb_frame_mapping = self.hands_cfg.get("thumb_frame_mapping", {})
        self.calibration_config = self.hands_cfg.get("calibration", {})
        self.epsilon = self.calibration_config.get("epsilon")

    # output
    # frame_mapping = {
    #     "proximal": "mcp",
    #     "intermediate": "pip",
    #     "distal": "dip",
    # }

    def _get_frame_mapping(self, finger: str) -> Dict[str, str]:
        return self.thumb_frame_mapping if finger == "thumb" else self.frames_mapping

    @property
    def is_configured(self) -> bool:
        """
        Check: (available or not)
            + epsilon
        """

        if not isinstance(self.epsilon, (int, float)):
            return False

        return True

    def _validate_center_of_rotation(
        self,
        cor_dict: Dict,
        finger_name: str,
        frame_name: str,
    ):
        """
        This is use for checking Center Of Rotation (CoR):
        whether both `origin` and `offset_vector` is:
        - Not None
        - Shape must be (3,)
        - All the elements must `finite` (not `Inf` | `NaN` | `null`) value
        """
        dict_cfg = cor_dict[finger_name][frame_name]

        origin = dict_cfg["origin"]
        offset_vector = dict_cfg["offset_vector"]
        is_valid = dict_cfg["is_valid"]

        if (
            not is_valid
            or origin is None
            or offset_vector is None
            or np.asarray(origin).shape != (3,)
            or np.asarray(offset_vector).shape != (3,)
            or not np.all(np.isfinite(origin))
            or not np.all(np.isfinite(offset_vector))
        ):
            return False

        return True

    def _validate_local_frame(self, hand_dict: Dict, finger_name: str, frame_name: str):
        # validate input value of landmarks
        local_frames = hand_dict[finger_name]["local_frames"][frame_name]

        is_valid = local_frames["is_valid"]
        x_axis = local_frames["x_axis"]
        y_axis = local_frames["y_axis"]
        z_axis = local_frames["z_axis"]

        if not is_valid or x_axis is None or y_axis is None or z_axis is None:
            return False

        # validate is `shape` (3,0)
        if (
            np.asarray(x_axis).shape != (3,)
            or np.asarray(y_axis).shape != (3,)
            or np.asarray(z_axis).shape != (3,)
        ):
            return False

        # validate is `finite` value
        if (
            not np.all(np.isfinite(x_axis))
            or not np.all(np.isfinite(y_axis))
            or not np.all(np.isfinite(z_axis))
        ):
            return False

        # validate ||value|| of landmarks
        x_mag = np.linalg.norm(x_axis)
        y_mag = np.linalg.norm(y_axis)
        z_mag = np.linalg.norm(z_axis)
        if not (
            np.isclose(x_mag, 1.0, atol=self.epsilon)
            and np.isclose(y_mag, 1.0, atol=self.epsilon)
            and np.isclose(z_mag, 1.0, atol=self.epsilon)
        ):
            return False

        # validate the orthogonality
        if not (
            np.isclose(np.dot(x_axis, y_axis), 0.0, atol=self.epsilon)
            and np.isclose(np.dot(y_axis, z_axis), 0.0, atol=self.epsilon)
            and np.isclose(np.dot(z_axis, x_axis), 0.0, atol=self.epsilon)
        ):
            return False
        return True

    def _compute_axis(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        lambda_values: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        this is calculated `Axis Of Rotation`
        formulation:
            A (lambda) = p + lambda*u
        where:
            p depend R^3: origin of axis - center of rotation
            u depend R^3: direction - local X-axis
            Lambda depend R: scalar following each axis
        """
        if (
            direction.shape != (3,)
            or not np.all(np.isfinite(direction))
            or np.linalg.norm(direction) <= self.epsilon
        ):
            return {
                "axis_points": None,
                "origin": None,
                "direction": None,
                "lambda_values": None,
                "is_valid": False,
            }

        if lambda_values is None:
            lambda_values = np.array([-1.0, 0.0, 1.0])

        origin = np.asarray(a=origin)

        direction_unit = Normalize(v=direction).process()

        axis_points = np.array([origin + lam * direction_unit for lam in lambda_values])

        return {
            "axis_points": axis_points,
            "origin": origin,
            "direction": direction_unit,
            "lambda_values": lambda_values,
            "is_valid": True,
        }

    def process(self, cor_dict: Dict, hand_dict: Dict) -> Dict:
        aor_results = {}

        for finger_name in self.fingers_name:
            aor_results[finger_name] = {}

            frame_mapping = self._get_frame_mapping(finger=finger_name)

            for frame_name, joint_name in frame_mapping.items():
                is_cor = self._validate_center_of_rotation(
                    cor_dict=cor_dict, finger_name=finger_name, frame_name=frame_name
                )

                is_local_frames = self._validate_local_frame(
                    hand_dict=hand_dict, finger_name=finger_name, frame_name=frame_name
                )

                is_2dof_joint = (
                    (joint_name == "cmc")
                    if finger_name == "thumb"
                    else (joint_name == "mcp")
                )

                if not is_cor or not is_local_frames:
                    invalid_axis = {
                        "axis_points": None,
                        "origin": None,
                        "direction": None,
                        "lambda_values": None,
                        "is_valid": False,
                    }
                    if is_2dof_joint:
                        aor_results[finger_name][joint_name] = {
                            "flexion_extension": invalid_axis.copy(),
                            "abduction_adduction": invalid_axis.copy(),
                        }
                    else:
                        aor_results[finger_name][joint_name] = {
                            "flexion_extension": invalid_axis,
                        }

                    continue

                origin = cor_dict[finger_name][frame_name]["origin"]

                local_frame = hand_dict[finger_name]["local_frames"][frame_name]

                fe_axis = self._compute_axis(
                    origin=origin, direction=local_frame["x_axis"]
                )

                if is_2dof_joint:
                    aa_axis = self._compute_axis(
                        origin=origin, direction=local_frame["y_axis"]
                    )

                    aor_results[finger_name][joint_name] = {
                        "flexion_extension": fe_axis,
                        "abduction_adduction": aa_axis,
                    }
                else:
                    aor_results[finger_name][joint_name] = {
                        "flexion_extension": fe_axis
                    }

        return aor_results
