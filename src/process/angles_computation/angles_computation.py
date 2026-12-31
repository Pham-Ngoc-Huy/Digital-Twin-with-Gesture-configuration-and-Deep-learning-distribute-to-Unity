import numpy as np

from src.utils import CrossProduct, Normalize

from ..base import Kinematics


class AnglesComputation(Kinematics):
    def __init__(self, hands_cfg_path: str):
        super().__init__(hands_cfg_path=hands_cfg_path)
        self.dimension = self.hands_cfg["angles_computation"]["dimension"]

        self.fe_joints_dimension = self.dimension["flexion_extension"]
        self.aa_joints_dimension = self.dimension["abduction_adduction"]
        self.thumb_pronation_deg = float(
            self.hands_cfg["angles_computation"].get("thumb_pronation_deg", 45.0)
        )

        self.fingers_name = self.hands_cfg["fingers_name"]
        self.frame_mapping = self.hands_cfg["frames_mapping"]
        self.thumb_frame_mapping = self.hands_cfg.get("thumb_frame_mapping", {})

        self.joint_to_frame = {
            joint: frame for frame, joint in self.frame_mapping.items()
        }
        self.thumb_joint_to_frame = {
            joint: frame for frame, joint in self.thumb_frame_mapping.items()
        }

    def _compute_euler_angles(
        self,
        R_parent: np.ndarray,
        R_child: np.ndarray,
    ) -> tuple[float, float]:
        """
        Euler Decomposition Intrinsic XY: R_rel = R_parent.T @ R_child
        Return (theta_fe_deg, theta_aa_deg).
        """
        R_rel = R_parent.T @ R_child

        theta_aa = np.arctan2(
            R_rel[0, 2],
            np.sqrt(R_rel[0, 0] ** 2 + R_rel[0, 1] ** 2),
        )
        theta_fe = np.arctan2(-R_rel[1, 2], R_rel[2, 2])

        return float(np.degrees(theta_fe)), float(np.degrees(theta_aa))

    def _compute_hinge_angle(
        self,
        v_parent: np.ndarray,
        v_child: np.ndarray,
        axis_dir: np.ndarray,
    ) -> float | None:
        try:
            a = np.asarray(Normalize(v=axis_dir).process(), dtype=np.float64)
            vp_proj = v_parent - np.dot(v_parent, a) * a
            vc_proj = v_child - np.dot(v_child, a) * a

            vp_norm = np.asarray(Normalize(v=vp_proj).process(), dtype=np.float64)
            vc_norm = np.asarray(Normalize(v=vc_proj).process(), dtype=np.float64)

            cross = np.asarray(
                CrossProduct(v1=vp_norm, v2=vc_norm).process(), dtype=np.float64
            )
            sin_theta = np.dot(cross, a)
            cos_theta = np.dot(vp_norm, vc_norm)

            return float(np.degrees(np.arctan2(sin_theta, cos_theta)))
        except Exception:
            return None

    def process(
        self,
        root_origin: dict,
        hand_dict: dict,
        cor: dict,
        aor: dict,
    ) -> dict | None:
        if root_origin is None or hand_dict is None or cor is None or aor is None:
            return None

        wrist_raw = hand_dict.get("wrist")
        if isinstance(wrist_raw, dict):
            wrist_raw = (wrist_raw.get("points") or {}).get("wrist")
        if wrist_raw is None:
            return None
        wrist_pt = np.asarray(wrist_raw, dtype=np.float64)

        lateral_x_ref = self.get_lateral_palm_axis(hand_dict=hand_dict, cor=cor)
        if lateral_x_ref is None:
            return None

        # Precompute thumb base frame once (Wu et al., 2005 — 2nd Metacarpal proxy)
        R_thumb_base = self.build_thumb_base_frame(hand_dict=hand_dict, cor=cor)

        result = {}

        for finger_name in self.fingers_name:
            if (
                finger_name not in cor
                or finger_name not in hand_dict
                or finger_name not in aor
            ):
                result[finger_name] = None
                continue

            is_thumb = finger_name == "thumb"
            joint_list = ["cmc", "mcp", "ip"] if is_thumb else self.fe_joints_dimension
            aa_joints = ["cmc"] if is_thumb else self.aa_joints_dimension
            j2f = self.thumb_joint_to_frame if is_thumb else self.joint_to_frame

            finger_cor = cor.get(finger_name) or {}
            finger_hand = hand_dict.get(finger_name) or {}
            finger_points = finger_hand.get("points") or {}

            tip = finger_points.get("tip")
            if tip is None:
                result[finger_name] = None
                continue

            # Chuỗi 5 điểm giải phẫu:
            # - 4 ngón dài: wrist(0), mcp(1), pip(2), dip(3), tip(4)
            # - Thumb:      wrist(0), cmc(1), mcp(2), ip(3),  tip(4)
            pts = [wrist_pt]
            for joint in joint_list:
                frame_name = j2f.get(joint)
                cor_frame = finger_cor.get(frame_name) if frame_name else None
                if (
                    cor_frame
                    and cor_frame.get("is_valid")
                    and cor_frame.get("origin") is not None
                ):
                    pts.append(np.asarray(cor_frame["origin"], dtype=np.float64))
                elif finger_points.get(joint) is not None:
                    pts.append(np.asarray(finger_points[joint], dtype=np.float64))
                else:
                    pts.append(None)
            pts.append(np.asarray(tip, dtype=np.float64))

            if any(p is None for p in pts):
                result[finger_name] = None
                continue

            if is_thumb:
                R_parent = R_thumb_base
                R_child = (
                    self.build_zero_roll_proximal_frame(
                        mcp_pt=pts[1],  # cmc
                        pip_pt=pts[2],  # mcp
                        R_palm=R_parent,
                    )
                    if R_parent is not None
                    else None
                )
            else:
                R_parent = self.build_metacarpal_frame(
                    wrist_pt=pts[0],
                    mcp_pt=pts[1],
                    lateral_x_ref=lateral_x_ref,
                )
                R_child = (
                    self.build_zero_roll_proximal_frame(
                        mcp_pt=pts[1],
                        pip_pt=pts[2],
                        R_palm=R_parent,
                    )
                    if R_parent is not None
                    else None
                )

            if R_parent is None or R_child is None:
                result[finger_name] = None
                continue

            if is_thumb:
                pron_rad = np.deg2rad(self.thumb_pronation_deg)
                hinge_axis = (
                    np.cos(pron_rad) * R_child[:, 0] + np.sin(pron_rad) * R_child[:, 1]
                )
            else:
                hinge_axis = R_child[:, 0]

            result[finger_name] = {}

            for joint_idx, joint in enumerate(joint_list, start=1):
                if joint in aa_joints:
                    fe_angle, aa_angle = self._compute_euler_angles(
                        R_parent=R_parent,
                        R_child=R_child,
                    )
                    result[finger_name][joint] = {
                        "flexion_extension": fe_angle,
                        "abduction_adduction": aa_angle,
                        "is_valid": True,
                    }
                else:
                    fe_angle = self._compute_hinge_angle(
                        v_parent=pts[joint_idx] - pts[joint_idx - 1],
                        v_child=pts[joint_idx + 1] - pts[joint_idx],
                        axis_dir=hinge_axis,
                    )
                    if fe_angle is None:
                        result[finger_name][joint] = None
                    else:
                        result[finger_name][joint] = {
                            "flexion_extension": fe_angle,
                            "is_valid": True,
                        }

        return result
