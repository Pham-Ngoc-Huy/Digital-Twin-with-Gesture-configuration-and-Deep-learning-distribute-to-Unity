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

        self.calibration_cfg = self.hands_cfg["calibration"]
        self.min_valid_fingers = self.calibration_cfg.get("min_valid_fingers")

        self.min_segment_length = self.calibration_cfg.get("min_segment_length", 1e-6)
        self.min_support_ratio = self.calibration_cfg.get("min_support_ratio", 0.5)

        self.cluster_1d = self.calibration_cfg.get("cluster_1d", {})
        self.no_frames = self.cluster_1d.get("no_frames", 100)
        self.cluster_tolerance = self.cluster_1d.get("cluster_tolerance", 0.01)

        self.is_calibrated = False
        self.anthropometric_parameters = None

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
        try:
            length = float(length)
        except (TypeError, ValueError):
            return False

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

    def _estimate(
        self, measurements: dict, finger_name: str, segment_name: str
    ) -> dict:
        """
        Aggregate repeated measurements to estimate fixed segment lengths
        requirement:
            - make sure that the number of frames is sufficient
            For example:
                each segment length is measured across 100 frames, and the estimated length is the median of the measurements.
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

        # check ambiguity
        cluster_sizes = [len(cluster) for cluster in result.values()]

        dominant_clusters = [
            cluster for cluster in result.values() if len(cluster) == max(cluster_sizes)
        ]

        if len(dominant_clusters) > 1:
            return {
                "is_valid": False,
                "estimated_lengths": {},
                "reason": "ambiguous clustering",
            }

        dominant_cluster = dominant_clusters[0]

        # calculate support ratio
        data_support_ratio = len(dominant_cluster) / n_samples

        if data_support_ratio < self.min_support_ratio:
            return {
                "is_valid": False,
                "estimated_lengths": {},
                "reason": f"insufficient support ratio: {data_support_ratio:.2f} < {self.min_support_ratio:.2f}",
            }

        # estimate median
        estimated_length = np.median(dominant_cluster)

        return {
            "is_valid": True,
            "estimated_lengths": {
                "length": estimated_length,
                "support_ratio": data_support_ratio,
            },
            "reason": None,
        }

    def _calibrate(self, frame_output: dict, measurements: dict) -> dict:
        """
        Run measurement and estimation accross calibration poses
        """

        cor_dict = frame_output["calibration_cor"]
        hand_dict = frame_output["local"]

        frame_measurement = self._measured_frame(
            cor_dict=cor_dict,
            hand_dict=hand_dict,
        )

        if not frame_measurement["is_valid"]:
            return measurements

        frame_measurements = frame_measurement["measurements"]

        for finger_name, segments in frame_measurements.items():
            for segment_name, length in segments.items():
                measurements[finger_name][segment_name].append(length)

        return measurements

    def process(self, calibration_data: list) -> dict:
        if self.is_calibrated:
            return {
                "is_calibrated": self.is_calibrated,
                "anthropometric_parameters": self.anthropometric_parameters,
                "reason": None,
            }

        measurements = {
            finger: {
                "proximal": [],
                "intermediate": [],
                "distal": [],
            }
            for finger in self.fingers_name
        }

        # calibrated before calculating
        for frame_output in calibration_data:
            measurements = self._calibrate(
                frame_output=frame_output,
                measurements=measurements,
            )

        # estimated-parameters -> length segmentation [after 100 frames]
        estimated_parameters = {}

        for finger_name, segments in measurements.items():
            estimated_parameters[finger_name] = {}
            for segment_name in segments:
                estimation_result = self._estimate(
                    measurements=measurements,
                    finger_name=finger_name,
                    segment_name=segment_name,
                )

                if not estimation_result["is_valid"]:
                    return {
                        "is_calibrated": False,
                        "anthropometric_parameters": None,
                        "reason": (
                            f"Estimation failed for "
                            f"{finger_name}/{segment_name}: "
                            f"{estimation_result['reason']}"
                        ),
                    }

                estimated_parameters[finger_name][segment_name] = estimation_result[
                    "estimated_lengths"
                ]["length"]

            len_inter = estimated_parameters[finger_name]["intermediate"]
            len_dist = estimated_parameters[finger_name]["distal"]

            if len_inter > 0 and len_dist > 0.85 * len_inter:
                estimated_parameters[finger_name]["distal"] = 0.8 * len_inter

        self.is_calibrated = True
        self.anthropometric_parameters = estimated_parameters
        return {
            "is_calibrated": self.is_calibrated,
            "anthropometric_parameters": self.anthropometric_parameters,
            "reason": None,
        }
