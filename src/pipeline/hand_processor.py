import numpy as np

from src.process import (
    AnglesComputation,
    CalibrationPipeline,
    ForwardKinematics,
    FunctionalConstraints,
    GeometricalConstraints,
    OcclusionRecovery,
    VirtualLocalFrame,
    VirtualRootFrame,
)
from src.utils import HandAngleAEKF, HandUDPSender
from src.visualizer import HandVisualizer3D

# Local frames are expressed in root-frame coordinates,
# where +Z is the longitudinal direction of the hand (wrist -> middle MCP).
# ROOT_Z_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float64)

ROOT_PALMAR_AXIS = np.array([0.0, -1.0, 0.0], dtype=np.float64)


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
        self.angles_computation = AnglesComputation(hands_cfg_path=hands_cfg_path)
        self.geo_constraints = GeometricalConstraints(hands_cfg_path=hands_cfg_path)
        self.func_constraints = FunctionalConstraints(hands_cfg_path=hands_cfg_path)
        self.occlusion_recovery = OcclusionRecovery(
            hands_cfg_path=hands_cfg_path,
            geo_constraints=self.geo_constraints,
            func_constraints=self.func_constraints,
        )
        self.forward_kinematics = ForwardKinematics(hands_cfg_path=hands_cfg_path)

        self.visualizer_3d = HandVisualizer3D(
            hands_cfg_path=hands_cfg_path, update_every_n_frames=2
        )

        self.angle_aekf = HandAngleAEKF(hands_cfg_path=hands_cfg_path)
        self.udp_sender = HandUDPSender(hands_cfg_path=hands_cfg_path)

    def process(self, world_landmarks, anthropometric_params: dict | None = None):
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
            local_state=local_state, d_ref=ROOT_PALMAR_AXIS
        )

        rec_local, rec_cor, recovery_report = self.occlusion_recovery.process(
            local_state=local_state,
            cor_state=calibration_cor_state,
            anthropometric_params=anthropometric_params,
        )

        raw_angles = self.angles_computation.process(
            root_origin=root_state,
            hand_dict=rec_local,
            cor=rec_cor,
            aor=calibration_aor_state,
        )

        final_angles = self.func_constraints.apply_rom_and_fir(angles_dict=raw_angles)
        final_angles = self.angle_aekf.process(angles_dict=final_angles)

        # udp_sender -> sends final_angles
        self.udp_sender.process(final_angles=final_angles)

        fk_validation = self.forward_kinematics.process(
            angles_dict=final_angles,
            root_state=root_state,
            local_state=rec_local,
            cor_state=rec_cor,
            anthropometric_params=anthropometric_params,
        )
        state = {
            "root": root_state,
            "local": local_state,
            "calibration_cor": calibration_cor_state,
            "calibration_aor": calibration_aor_state,
            "occlusion_recovery": recovery_report,
            "angles_computation": final_angles,
            "forward_kinematics": fk_validation,
            "calibration_anthropometric": None,
        }

        self.visualizer_3d.update(state)
        return state
