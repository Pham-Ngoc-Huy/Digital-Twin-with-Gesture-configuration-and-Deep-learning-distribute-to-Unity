import numpy as np

from src.utils import CfgParse, CrossProduct, Normalize

from ..base import Kinematics


class GeometricalConstraints(Kinematics):
    """
    Cerveri constraints:
    - Kiểm tra tính bất biến chiều dài đốt xương so với AnthropometricModel.
    - Lưu trữ và khôi phục khung tọa độ cực mu bàn tay (Palm - Figure 5b).
    - Dựng điểm 3D từ tọa độ cực cục bộ (rho, theta) trên mặt phẳng gập ngón tay (Figure 5c, 5d).
    """

    def __init__(self, hands_cfg_path: str):
        super().__init__(hands_cfg_path=hands_cfg_path)
        self.hands_cfg = CfgParse(path=self.hands_cfg_path).process()
        self.fingers_name = self.hands_cfg["fingers_name"]

        geo_cfg = (self.hands_cfg.get("constraints") or {}).get(
            "geometrical_constraints"
        ) or {}
        self.enabled = geo_cfg.get("enabled", True)

        self.length_threshold = float(geo_cfg.get("length_deviation_threshold", 0.01))

        self.calibrated_palm_mcp: dict[str, np.ndarray] | None = None

    def calibrated_palm(self, calibration_data: list):
        mcp_samples = {f: [] for f in self.fingers_name}

        for frame in calibration_data:
            cor = frame.get("calibration_cor") or {}
            for f in self.fingers_name:
                prox = (cor.get(f) or {}).get("proximal") or {}

                if prox.get("is_valid") and prox.get("origin") is not None:
                    mcp_samples[f].append(np.asarray(prox["origin"], dtype=np.float64))

        if all(len(mcp_samples[f]) for f in self.fingers_name):
            self.calibrated_palm_mcp = {
                f: np.median(np.vstack(mcp_samples[f]), axis=0)
                for f in self.fingers_name
            }

    def is_segment_valid(
        self, p_a: np.ndarray | None, p_b: np.ndarray | None, ref_len: float
    ) -> bool:
        if p_a is None or p_b is None:
            return False

        return abs(float(np.linalg.norm(p_b - p_a)) - ref_len) <= self.length_threshold

    def recover_palm_mcp(
        self, finger: str, mcp_pt: np.ndarray | None
    ) -> tuple[np.ndarray | None, bool]:
        if self.calibrated_palm_mcp is None or finger not in self.calibrated_palm_mcp:
            return mcp_pt, False

        mcp_ref = self.calibrated_palm_mcp[finger]
        if mcp_pt is None or (np.linalg.norm(mcp_pt - mcp_ref) > self.length_threshold):
            return mcp_ref.copy(), True
        return mcp_pt, False

    # @staticmethod
    def project_polar_3d(
        self,
        origin: np.ndarray,
        dir_vec: np.ndarray,
        normal: np.ndarray,
        rho: float,
        theta_deg: float,
    ) -> np.ndarray:
        u = np.asarray(Normalize(v=dir_vec).process(), dtype=np.float64)
        n = np.asarray(Normalize(v=normal).process(), dtype=np.float64)
        cross_nu = np.asarray(CrossProduct(v1=n, v2=u).process(), dtype=np.float64)

        theta_rad = np.deg2rad(theta_deg)
        rot_dir = u * np.cos(theta_rad) + cross_nu * np.sin(theta_rad)
        rot_dir = np.asarray(Normalize(v=rot_dir).process(), dtype=np.float64)

        return np.asarray(origin, dtype=np.float64) + float(rho) * rot_dir

    def process(self):
        pass
