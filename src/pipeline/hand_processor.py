import numpy as np

from src.process import CalibrationPipeline, VirtualLocalFrame, VirtualRootFrame

# Local frames are expressed in root-frame coordinates, where +Z is the
# longitudinal direction of the hand (wrist -> middle MCP).
ROOT_Z_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def landmarks_to_array(world_landmarks) -> np.ndarray:
    """Convert MediaPipe landmarks (or a (21, 3) array) into a float array."""
    points = np.asarray(
        [
            [landmark.x, landmark.y, landmark.z] if hasattr(landmark, "x") else landmark
            for landmark in world_landmarks
        ],
        dtype=np.float64,
    )

    if points.shape != (21, 3):
        raise ValueError(f"Expected 21 landmarks of shape (21, 3), got {points.shape}")

    if not np.isfinite(points).all():
        raise ValueError("Landmarks contain NaN or Inf values")

    return points


class HandProcessor:
    """Root frame -> virtual local frames -> calibration."""

    def __init__(self, hands_cfg_path: str):
        self.root_frame = VirtualRootFrame(hands_cfg_path=hands_cfg_path)
        self.local_frame = VirtualLocalFrame(hands_cfg_path=hands_cfg_path)
        self.calibration = CalibrationPipeline(hands_cfg_path=hands_cfg_path)

    def process(self, world_landmarks):
        if world_landmarks is None or len(world_landmarks) == 0:
            return None

        root_state = self.root_frame.process(world_landmarks=world_landmarks)
        if root_state is None:
            return None

        local_state = self.local_frame.process(
            world_points=landmarks_to_array(world_landmarks),
            root_state=root_state,
        )

        calibration_cor_state, calibration_aor_state = self.calibration.process(
            local_state=local_state, d_ref=ROOT_Z_AXIS
        )

        return {
            "root": root_state,
            "local": local_state,
            "calibration_cor": calibration_cor_state,
            "calibration_aor": calibration_aor_state,
            "calibration_anthropometric": None,
        }
