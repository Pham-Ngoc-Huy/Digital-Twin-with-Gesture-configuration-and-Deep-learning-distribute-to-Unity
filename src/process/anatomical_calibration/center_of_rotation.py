from typing import Dict, Tuple

import numpy as np

from .base import AnatomicalCalibration


class CalibrationCenterOfRotation(AnatomicalCalibration):
    """
    this function is using for calibrated all the inputs landmarks
    following right center-of-rotation
    """

    def __init__(
        self,
        hands_cfg_path: str | None = None,
    ):
        super().__init__(hands_cfg_path=hands_cfg_path)

        self.frames_mapping = self.hands_cfg.get("frames_mapping", {})
        self.thumb_frame_mapping = self.hands_cfg.get("thumb_frame_mapping", {})
        self.calibration_config = self.hands_cfg.get("calibration", {})
        self.epsilon = self.calibration_config.get("epsilon")
        self.joint_thickness = self.calibration_config.get("joint_thickness", {})
        self.cmc_cor_offset_ratio = self.calibration_config.get(
            "cmc_cor_offset_ratio", {}
        )

    def _get_frame_mapping(self, finger: str) -> Dict[str, str]:
        return self.thumb_frame_mapping if finger == "thumb" else self.frames_mapping

    @property
    def is_configured(self) -> bool:
        """
        Check: (available or not)
            + epsilon
            + every required joint-thickness
        """

        if not isinstance(self.epsilon, (int, float)) or self.joint_thickness is None:
            return False

        fingers_joint_thickness = self.calibration_config["joint_thickness"]

        for finger in fingers_joint_thickness:
            joints = self.joint_thickness.get(finger)

            if joints is None:
                return False

            if any(
                not isinstance(joints.get(joint), (int, float)) or joints.get(joint) < 0
                for joint in fingers_joint_thickness[finger]
            ):
                return False

        return True

    def _get_landmark_and_thickness(
        self, finger_data: Dict, finger: str, frame_name: str
    ) -> Tuple:
        frame_mapping = self._get_frame_mapping(finger=finger)

        if frame_name not in frame_mapping:
            raise ValueError(f"Unknown frame: {frame_name}")

        joint_name = frame_mapping[frame_name]

        landmark = finger_data["points"][joint_name]

        thickness = self.joint_thickness[finger][joint_name]

        return landmark, thickness

    def _compute_anatomical_offset(
        self,
        landmark: np.ndarray,
        local_rotation: np.ndarray | None,
        joint_thickness: float | None,
        d_ref: np.ndarray,
    ):
        if joint_thickness == 0.0:
            return {
                "origin": landmark.copy(),
                "offset_vector": np.zeros(3, dtype=np.float64),
                "sign": 1.0,
                "is_valid": True,
            }

        if local_rotation is None:
            return {
                "origin": None,
                "offset_vector": None,
                "sign": None,
                "is_valid": False,
            }

        x_axis_local = local_rotation[:, 0]
        y_axis_local = local_rotation[:, 1]

        # Determine palmar/dorsal sign from the unflexed reference direction
        # (z_root x x_axis_local) so sign stays invariant across 0-180 deg flexion.
        z_root = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        y_unflexed = np.cross(z_root, x_axis_local)
        if np.linalg.norm(y_unflexed) > self.epsilon:
            s = np.dot(a=y_unflexed, b=d_ref)
        else:
            s = np.dot(a=y_axis_local, b=d_ref)

        if s > self.epsilon:
            sign = 1.0
        elif s < -self.epsilon:
            sign = -1.0
        else:
            return {
                "origin": None,
                "offset_vector": None,
                "sign": None,
                "is_valid": False,
            }

        offset_vector = sign * (joint_thickness / 2.0) * y_axis_local

        anatomical_origin = landmark + offset_vector

        return {
            "origin": anatomical_origin,
            "offset_vector": offset_vector,
            "sign": sign,
            "is_valid": True,
        }

    def process(
        self,
        finger: str,
        finger_data: Dict,
        d_ref: np.ndarray,
    ):
        frames = self._get_frame_mapping(finger=finger)

        # check if there is not enough configured
        # return the result about `None`

        if not self.is_configured:
            return {
                frame_name: {
                    "origin": None,
                    "offset_vector": None,
                    "sign": None,
                    "is_valid": False,
                    "reason": "calibration_not_configured",
                }
                for frame_name in frames
            }

        finger_result = {}

        for frame_name in frames:
            landmark, thickness = self._get_landmark_and_thickness(
                finger_data=finger_data,
                finger=finger,
                frame_name=frame_name,
            )

            local_frame = finger_data["local_frames"][frame_name]

            if thickness > 0.0 and not local_frame["is_valid"]:
                finger_result[frame_name] = {
                    "origin": None,
                    "offset_vector": None,
                    "sign": None,
                    "is_valid": False,
                }
                continue

            local_rotation = local_frame["rotation_matrix"]

            res = self._compute_anatomical_offset(
                landmark=landmark,
                local_rotation=local_rotation,
                joint_thickness=thickness,
                d_ref=d_ref,
            )

            if (
                finger == "thumb"
                and frame_name == "metacarpal"
                and res["is_valid"]
                and self.cmc_cor_offset_ratio > 0.0
            ):
                vec_meta = finger_data["points"]["mcp"] - finger_data["points"]["cmc"]
                axial_offset = self.cmc_cor_offset_ratio * vec_meta
                res["origin"] = res["origin"] + axial_offset
                res["offset_vector"] = res["offset_vector"] + axial_offset

            finger_result[frame_name] = res

        return finger_result
