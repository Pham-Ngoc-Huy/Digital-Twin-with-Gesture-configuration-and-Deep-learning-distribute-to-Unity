from typing import Dict

import numpy as np

from utils import EuclideanDistance

from .base import AnatomicalCalibration


class AnthropometricModel(AnatomicalCalibration):
    """
    Methodology:
    - 4 fingers: index | middle | ring | pinky
    - 3 segments/finger
    - proximal: MCP CoR -> PIP CoR
    - intermediate: PIP CoR -> DIP CoR
    - distal: DIP CoR -> TIP Landmark
    - Fixed length parameters
    - Mode làm representative estimator
    - Methodology dựa trên Cerveri | adaption được phân biệt rõ
    """

    def __init__(
        self,
        hands_cfg_path: str | None = None,
    ):
        super().__init__(hands_cfg_path=hands_cfg_path)
        self.frames_mapping = self.hands_cfg.get("frames_mapping", {})
        self.fingers_name = self.hands_cfg.get("fingers_name")

        self.min_valid_fingers = self.hands_cfg.get("min_valid_fingers")

        self.min_segment_length = self.hands_cfg.get("min_segment_length", 1e-6)
        self.cluster_1d = self.hands_cfg.get("cluster_1d", {})

        self.no_frames = self.cluster_1d.get("no_frames", 100)
        self.cluster_tolerance = self.cluster_1d.get("cluster_tolerance", 0.01)

    def _is_valid_vector(self, vector: np.ndarray) -> bool:
        if vector is None:
            return False

        try:
            vector = np.asarray(vector, dtype=np.float64)
        except (TypeError, ValueError):
            return False

        return vector.shape == (3,) and np.all(np.isfinite(vector))

    def _is_valid_cor(self, cor_dict: Dict, finger_name: str) -> bool:
        try:
            proximal = cor_dict[finger_name]["proximal"]["origin"]
            intermediate = cor_dict[finger_name]["intermediate"]["origin"]
            distal = cor_dict[finger_name]["distal"]["origin"]

            return all(
                [
                    self._is_valid_vector(proximal),
                    self._is_valid_vector(intermediate),
                    self._is_valid_vector(distal),
                ]
            )
        except (KeyError, TypeError):
            return False

    def _is_valid_tip(self, hand_dict: Dict, finger_name: str) -> bool:
        try:
            tip = hand_dict[finger_name]["points"]["tip"]
            return self._is_valid_vector(tip)

        except (TypeError, ValueError):
            return False

    def _is_valid_length(self, length: float) -> bool:
        return np.isfinite(length) and length > self.min_segment_length

    def _measured_frame(self, cor_dict: Dict, hand_dict: Dict) -> Dict:
        """
        Measure 12 segment lengths from a signle pose.
        """
        measurements = {}

        valid_fingers = []
        rejected_fingers = []

        for finger_name in self.fingers_name:
            cor_valid = self._is_valid_cor(cor_dict, finger_name)
            tip_valid = self._is_valid_tip(hand_dict, finger_name)

            if not cor_valid or not tip_valid:
                rejected_fingers.append(finger_name)
                continue

            mcp_cor = cor_dict[finger_name]["proximal"]["origin"]
            pip_cor = cor_dict[finger_name]["intermediate"]["origin"]
            dip_cor = cor_dict[finger_name]["distal"]["origin"]

            tip = hand_dict[finger_name]["points"]["tip"]

            proximal_length_segment = EuclideanDistance(
                point_a=mcp_cor, point_b=pip_cor
            ).process()

            intermediate_length_segment = EuclideanDistance(
                point_a=pip_cor, point_b=dip_cor
            ).process()

            distal_length_segment = EuclideanDistance(
                point_a=dip_cor, point_b=tip
            ).process()

            segment_lengths = {
                "proximal": proximal_length_segment,
                "intermediate": intermediate_length_segment,
                "distal": distal_length_segment,
            }

            length_valid = all(
                self._is_valid_length(length) for length in segment_lengths.values()
            )

            if not length_valid:
                rejected_fingers.append(finger_name)
                continue

            valid_fingers.append(finger_name)

            measurements[finger_name] = {
                **segment_lengths,
            }

        if len(valid_fingers) < self.min_valid_fingers:
            return {
                "is_valid": False,
                "measurements": {},
                "rejected_fingers": rejected_fingers,
                "reason": "insufficient valid fingers",
            }

        return {
            "is_valid": True,
            "measurements": measurements,
            "rejected_fingers": rejected_fingers,
            "reason": None,
        }

    def _estimate(self, measurements: dict, finger_name: str, segment_name: str):
        """
        Aggregate repeated measurements to estimate fixed segment lengths
        """
        measureable_values = measurements[finger_name][segment_name]

        n_samples = len(measureable_values)

        # validate measurements
        if n_samples < self.no_frames:
            return {
                "is_valid": False,
                "estimated_lengths": {},
                "reason": f"insufficient frames: {n_samples} < {self.no_frames}",
            }

        for value in measureable_values:
            if not self._is_valid_length(value):
                return {
                    "is_valid": False,
                    "estimated_lengths": {},
                    "reason": f"invalid length value: {value}",
                }

        sorted_values = sorted(measureable_values)

        cluster_no = 1
        result = {}

        first_value = sorted_values[0]
        result[cluster_no] = [first_value]

        for i in range(1, len(sorted_values)):
            current_value = sorted_values[i]

            if current_value - first_value <= self.cluster_tolerance:
                result[cluster_no].append(current_value)
            else:
                cluster_no += 1
                result[cluster_no] = [current_value]
                first_value = current_value

        # find dominant cluster
        dominant_cluster = max(result, key=lambda k: len(result[k]))

        # check ambiguity

        # calculate support ratio

        # estimate meadian

        pass

    def _calibrate(self, calibration_data):
        """
        Run measurement and estimation accross calibration poses
        """
        pass

    def process(self, calibration_data):
        pass
