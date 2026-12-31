import numpy as np

from ..base import Kinematics


class ForwardKinematics(Kinematics):
    """
    Cerveri -- Forward Kinematics Validator:
    Recreate 3D Coordinators of PIP, DIP, TIP from MCP CoR, angles (FE, AA)
    and constant frame length-segments (AnthropometricModel).
    """

    def __init__(self, hands_cfg_path: str):
        super().__init__(hands_cfg_path=hands_cfg_path)
        self.fingers_name = self.hands_cfg["fingers_name"]
        self.frame_mapping = self.hands_cfg["frames_mapping"]
        self.thumb_frame_mapping = self.hands_cfg.get("thumb_frame_mapping", {})
        self.joint_to_frame = {
            joint: frame for frame, joint in self.frame_mapping.items()
        }
        self.thumb_joint_to_frame = {
            joint: frame for frame, joint in self.thumb_frame_mapping.items()
        }
        self.thumb_pronation_deg = float(
            self.hands_cfg.get("angles_computation", {}).get(
                "thumb_pronation_deg", 45.0
            )
        )

    @staticmethod
    def _rot_x(theta_rad: float) -> np.ndarray:
        c, s = np.cos(theta_rad), np.sin(theta_rad)
        return np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, c, -s],
                [0.0, s, c],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _rot_y(theta_rad: float) -> np.ndarray:
        c, s = np.cos(theta_rad), np.sin(theta_rad)
        return np.array(
            [
                [c, 0.0, s],
                [0.0, 1.0, 0.0],
                [-s, 0.0, c],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _rot_z(theta_rad: float) -> np.ndarray:
        c, s = np.cos(theta_rad), np.sin(theta_rad)
        return np.array(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def _get_ground_truth_points(
        self,
        finger_name: str,
        local_state: dict,
        cor_state: dict,
        joint_names: tuple[str, str, str],
        joint_to_frame: dict[str, str],
    ) -> dict | None:
        finger_cor = (cor_state or {}).get(finger_name) or {}
        finger_pts = ((local_state or {}).get(finger_name) or {}).get("points") or {}

        pts = {}
        for joint in joint_names:
            frame_name = joint_to_frame.get(joint)
            cor_f = finger_cor.get(frame_name) if frame_name else None
            if cor_f and cor_f.get("is_valid") and cor_f.get("origin") is not None:
                pts[joint] = np.asarray(cor_f["origin"], dtype=np.float64)
            elif finger_pts.get(joint) is not None:
                pts[joint] = np.asarray(finger_pts[joint], dtype=np.float64)
            else:
                return None

        if finger_pts.get("tip") is None:
            return None
        pts["tip"] = np.asarray(finger_pts["tip"], dtype=np.float64)
        return pts

    def process(
        self,
        angles_dict: dict | None,
        root_state: dict | None,
        local_state: dict | None,
        cor_state: dict | None,
        anthropometric_params: dict | None,
    ) -> dict | None:
        if (
            not angles_dict
            or not root_state
            or not local_state
            or not anthropometric_params
        ):
            return None

        wrist_raw = local_state.get("wrist")
        if isinstance(wrist_raw, dict):
            wrist_raw = (wrist_raw.get("points") or {}).get("wrist")
        if wrist_raw is None:
            return None
        wrist_pt = np.asarray(wrist_raw, dtype=np.float64)

        lateral_x_ref = self.get_lateral_palm_axis(hand_dict=local_state, cor=cor_state)
        if lateral_x_ref is None:
            return None

        R_thumb_base = self.build_thumb_base_frame(
            hand_dict=local_state,
            cor=cor_state,
        )

        fk_results = {}
        z_unit = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        for finger_name in self.fingers_name:
            is_thumb = finger_name == "thumb"
            if is_thumb:
                j1, j2, j3 = ("cmc", "mcp", "ip")
                s1, s2, s3 = ("metacarpal", "proximal", "distal")
                j2f = self.thumb_joint_to_frame
            else:
                j1, j2, j3 = ("mcp", "pip", "dip")
                s1, s2, s3 = ("proximal", "intermediate", "distal")
                j2f = self.joint_to_frame

            f_angles = angles_dict.get(finger_name)
            f_lengths = anthropometric_params.get(finger_name)
            gt_pts = self._get_ground_truth_points(
                finger_name=finger_name,
                local_state=local_state,
                cor_state=cor_state,
                joint_names=(j1, j2, j3),
                joint_to_frame=j2f,
            )

            if not f_angles or not f_lengths or gt_pts is None:
                fk_results[finger_name] = None
                continue

            j1_ang = f_angles.get(j1) or {}
            j2_ang = f_angles.get(j2) or {}
            j3_ang = f_angles.get(j3) or {}

            if not (
                j1_ang.get("is_valid")
                and j2_ang.get("is_valid")
                and j3_ang.get("is_valid")
            ):
                fk_results[finger_name] = None
                continue

            if is_thumb:
                R_base = R_thumb_base
            else:
                # Dùng chung chính xác hàm dựng R_palm từ Kinematics base class
                R_base = self.build_metacarpal_frame(
                    wrist_pt=wrist_pt,
                    mcp_pt=gt_pts[j1],
                    lateral_x_ref=lateral_x_ref,
                )
            if R_base is None:
                fk_results[finger_name] = None
                continue

            theta_j1_fe = np.deg2rad(j1_ang["flexion_extension"])
            theta_j1_aa = np.deg2rad(j1_ang["abduction_adduction"])
            theta_j2_fe = np.deg2rad(j2_ang["flexion_extension"])
            theta_j3_fe = np.deg2rad(j3_ang["flexion_extension"])

            L_seg1 = float(f_lengths[s1])
            L_seg2 = float(f_lengths[s2])
            L_seg3 = float(f_lengths[s3])

            # Chuỗi biến đổi đồng nhất Cerveri Eq. (5)
            R_01 = R_base @ self._rot_x(theta_j1_fe) @ self._rot_y(theta_j1_aa)
            if is_thumb:
                R_pron = self._rot_z(np.deg2rad(self.thumb_pronation_deg))
                R_02 = R_01 @ R_pron @ self._rot_x(theta_j2_fe)
            else:
                R_02 = R_01 @ self._rot_x(theta_j2_fe)
            R_03 = R_02 @ self._rot_x(theta_j3_fe)

            p_j1 = gt_pts[j1]
            p_j2 = p_j1 + R_01 @ (z_unit * L_seg1)
            p_j3 = p_j2 + R_02 @ (z_unit * L_seg2)
            p_tip = p_j3 + R_03 @ (z_unit * L_seg3)

            j2_err_mm = float(np.linalg.norm(p_j2 - gt_pts[j2]) * 1000.0)
            j3_err_mm = float(np.linalg.norm(p_j3 - gt_pts[j3]) * 1000.0)
            tip_err_mm = float(np.linalg.norm(p_tip - gt_pts["tip"]) * 1000.0)
            rmse_mm = float(
                np.sqrt((j2_err_mm**2 + j3_err_mm**2 + tip_err_mm**2) / 3.0)
            )

            fk_results[finger_name] = {
                "points_fk": {
                    j1: p_j1,
                    j2: p_j2,
                    j3: p_j3,
                    "tip": p_tip,
                },
                "errors_mm": {
                    j2: j2_err_mm,
                    j3: j3_err_mm,
                    "tip": tip_err_mm,
                    "rmse": rmse_mm,
                },
                "is_valid": True,
            }

        return fk_results
