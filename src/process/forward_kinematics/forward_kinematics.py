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
        self.joint_to_frame = {
            joint: frame for frame, joint in self.frame_mapping.items()
        }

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

    def _get_ground_truth_points(
        self,
        finger_name: str,
        local_state: dict,
        cor_state: dict,
    ) -> dict | None:
        finger_cor = (cor_state or {}).get(finger_name) or {}
        finger_pts = ((local_state or {}).get(finger_name) or {}).get("points") or {}

        pts = {}
        for joint in ["mcp", "pip", "dip"]:
            frame_name = self.joint_to_frame.get(joint)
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

        wrist_raw = root_state.get("origin")
        if wrist_raw is None:
            return None
        wrist_pt = np.asarray(wrist_raw, dtype=np.float64)

        lateral_x_ref = self.get_lateral_palm_axis(hand_dict=local_state, cor=cor_state)
        if lateral_x_ref is None:
            return None

        fk_results = {}
        z_unit = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        for finger_name in self.fingers_name:
            f_angles = angles_dict.get(finger_name)
            f_lengths = anthropometric_params.get(finger_name)
            gt_pts = self._get_ground_truth_points(
                finger_name=finger_name,
                local_state=local_state,
                cor_state=cor_state,
            )

            if not f_angles or not f_lengths or gt_pts is None:
                fk_results[finger_name] = None
                continue

            mcp_ang = f_angles.get("mcp") or {}
            pip_ang = f_angles.get("pip") or {}
            dip_ang = f_angles.get("dip") or {}

            if not (
                mcp_ang.get("is_valid")
                and pip_ang.get("is_valid")
                and dip_ang.get("is_valid")
            ):
                fk_results[finger_name] = None
                continue

            # Dùng chung chính xác hàm dựng R_palm từ Kinematics base class
            R_palm = self.build_metacarpal_frame(
                wrist_pt=wrist_pt,
                mcp_pt=gt_pts["mcp"],
                lateral_x_ref=lateral_x_ref,
            )
            if R_palm is None:
                fk_results[finger_name] = None
                continue

            theta_mcp_fe = np.deg2rad(mcp_ang["flexion_extension"])
            theta_mcp_aa = np.deg2rad(mcp_ang["abduction_adduction"])
            theta_pip_fe = np.deg2rad(pip_ang["flexion_extension"])
            theta_dip_fe = np.deg2rad(dip_ang["flexion_extension"])

            L_prox = float(f_lengths["proximal"])
            L_inter = float(f_lengths["intermediate"])
            L_dist = float(f_lengths["distal"])

            # Chuỗi biến đổi đồng nhất Cerveri Eq. (5)
            R_01 = R_palm @ self._rot_x(theta_mcp_fe) @ self._rot_y(theta_mcp_aa)
            R_02 = R_01 @ self._rot_x(theta_pip_fe)
            R_03 = R_02 @ self._rot_x(theta_dip_fe)

            p_mcp = gt_pts["mcp"]
            p_pip = p_mcp + R_01 @ (z_unit * L_prox)
            p_dip = p_pip + R_02 @ (z_unit * L_inter)
            p_tip = p_dip + R_03 @ (z_unit * L_dist)

            pip_err_mm = float(np.linalg.norm(p_pip - gt_pts["pip"]) * 1000.0)
            dip_err_mm = float(np.linalg.norm(p_dip - gt_pts["dip"]) * 1000.0)
            tip_err_mm = float(np.linalg.norm(p_tip - gt_pts["tip"]) * 1000.0)
            rmse_mm = float(
                np.sqrt((pip_err_mm**2 + dip_err_mm**2 + tip_err_mm**2) / 3.0)
            )

            fk_results[finger_name] = {
                "points_fk": {
                    "mcp": p_mcp,
                    "pip": p_pip,
                    "dip": p_dip,
                    "tip": p_tip,
                },
                "errors_mm": {
                    "pip": pip_err_mm,
                    "dip": dip_err_mm,
                    "tip": tip_err_mm,
                    "rmse": rmse_mm,
                },
                "is_valid": True,
            }

        return fk_results
