import numpy as np

from src.utils import CfgParse, CrossProduct, Normalize

from ..base import Kinematics


class AnglesComputation(Kinematics):
    def __init__(self, hands_cfg_path: str):
        super().__init__(hands_cfg_path=hands_cfg_path)
        self.hands_cfg = CfgParse(path=self.hands_cfg_path).process()
        self.dimension = self.hands_cfg["angles_computation"]["dimension"]

        self.fe_joints_dimension = self.dimension["flexion_extension"]
        self.aa_joints_dimension = self.dimension["abduction_adduction"]

        self.fingers_name = self.hands_cfg["fingers_name"]
        self.frame_mapping = self.hands_cfg["frames_mapping"]
        # frame_name -> joint_name, so invert to joint_name -> frame_name
        self.joint_to_frame = {
            joint: frame for frame, joint in self.frame_mapping.items()
        }

    def _get_palm_normal_reference(
        self,
        wrist_pt: np.ndarray,
        hand_dict: dict,
        cor: dict,
    ) -> np.ndarray | None:
        """
        Tính vector pháp tuyến tham chiếu của lòng bàn tay từ khung xương bàn tay
        (Wrist -> Index MCP và Wrist -> Pinky MCP) để cố định mặt phẳng lòng bàn tay.
        """
        try:
            mcp_frame_name = self.joint_to_frame.get("mcp")
            mcp_points = {}

            for fname in ["index", "pinky"]:
                f_cor = (
                    (cor.get(fname) or {}).get(mcp_frame_name)
                    if mcp_frame_name
                    else None
                )
                if f_cor and f_cor.get("is_valid") and f_cor.get("origin") is not None:
                    mcp_points[fname] = np.asarray(f_cor["origin"], dtype=np.float64)
                else:
                    f_pts = (hand_dict.get(fname) or {}).get("points") or {}
                    if f_pts.get("mcp") is not None:
                        mcp_points[fname] = np.asarray(f_pts["mcp"], dtype=np.float64)

            if "index" not in mcp_points or "pinky" not in mcp_points:
                return None

            v_index = mcp_points["index"] - wrist_pt
            v_pinky = mcp_points["pinky"] - wrist_pt

            palm_normal = np.asarray(
                CrossProduct(v1=v_index, v2=v_pinky).process(), dtype=np.float64
            )
            palm_normal = np.asarray(
                Normalize(v=palm_normal).process(), dtype=np.float64
            )

            # Đồng bộ dấu với y_axis của proximal (đâm từ mu vào lòng bàn tay)
            ref_prox = ((hand_dict.get("index") or {}).get("local_frames") or {}).get(
                mcp_frame_name
            )
            if ref_prox and ref_prox.get("y_axis") is not None:
                ref_y = np.asarray(ref_prox["y_axis"], dtype=np.float64)
                if np.dot(palm_normal, ref_y) < 0:
                    palm_normal = -palm_normal

            return palm_normal
        except Exception:
            return None

    def _build_palm_rotation(
        self,
        wrist_pt: np.ndarray,
        mcp_pt: np.ndarray,
        palm_normal_ref: np.ndarray,
    ) -> np.ndarray | None:
        """
        Dựng hệ trục tọa độ trực giao 3x3 cho lòng bàn tay (R_palm) của từng ngón:
        - Z: hướng dọc xương bàn tay (Wrist -> MCP)
        - Y: pháp tuyến lòng bàn tay (vuông góc với Z)
        - X: Y x Z (trục Flexion/Extension, chuẩn bàn tay phải)
        """
        try:
            z_palm = np.asarray(
                Normalize(v=mcp_pt - wrist_pt).process(), dtype=np.float64
            )
            y_proj = palm_normal_ref - np.dot(palm_normal_ref, z_palm) * z_palm
            y_palm = np.asarray(Normalize(v=y_proj).process(), dtype=np.float64)
            x_palm = np.asarray(
                Normalize(v=CrossProduct(v1=y_palm, v2=z_palm).process()).process(),
                dtype=np.float64,
            )
            return np.column_stack([x_palm, y_palm, z_palm])
        except Exception:
            return None

    def _build_proximal_rotation(
        self,
        mcp_pt: np.ndarray,
        pip_pt: np.ndarray,
        R_palm: np.ndarray,
    ) -> np.ndarray | None:
        """
        Dựng ma trận xoay R_prox trực tiếp từ hướng đốt gần (MCP -> PIP) và trục X của R_palm.
        Đảm bảo khi ngón tay duỗi thẳng (z_prox // z_palm), góc Euler (FE, AA) = (0, 0) tuyệt đối.
        """
        try:
            z_prox = np.asarray(
                Normalize(v=pip_pt - mcp_pt).process(), dtype=np.float64
            )
            x_palm = R_palm[:, 0]
            x_proj = x_palm - np.dot(x_palm, z_prox) * z_prox
            x_prox = np.asarray(Normalize(v=x_proj).process(), dtype=np.float64)
            y_prox = np.asarray(
                Normalize(v=CrossProduct(v1=z_prox, v2=x_prox).process()).process(),
                dtype=np.float64,
            )
            return np.column_stack([x_prox, y_prox, z_prox])
        except Exception:
            return None

    def _compute_euler_angles(
        self,
        R_parent: np.ndarray,
        R_child: np.ndarray,
    ) -> tuple:
        """
        Euler decomposition: R_rel = R_parent.T @ R_child
        following intrinsic XY (Flexion/Extension around X -> Abduction/Adduction around Y').
        Return (theta_fe_deg, theta_aa_deg)
        """
        R_rel = R_parent.T @ R_child

        theta_aa = np.arctan2(
            R_rel[0, 2],
            np.sqrt(R_rel[0, 0] ** 2 + R_rel[0, 1] ** 2),
        )
        theta_fe = np.arctan2(-R_rel[1, 2], R_rel[2, 2])

        return float(np.degrees(theta_fe)), float(np.degrees(theta_aa))

    def _compute_joint_angles(
        self,
        v_parent: np.ndarray,
        v_child: np.ndarray,
        axis_dir: np.ndarray,
        degrees: bool = True,
    ) -> float | None:
        try:
            a = np.asarray(Normalize(v=axis_dir).process(), dtype=np.float64)
            v_parent = np.asarray(v_parent, dtype=np.float64)
            v_child = np.asarray(v_child, dtype=np.float64)

            vp_proj = v_parent - np.dot(v_parent, a) * a
            vc_proj = v_child - np.dot(v_child, a) * a

            vp_norm = np.asarray(Normalize(v=vp_proj).process(), dtype=np.float64)
            vc_norm = np.asarray(Normalize(v=vc_proj).process(), dtype=np.float64)

            cross = np.asarray(
                CrossProduct(v1=vp_norm, v2=vc_norm).process(), dtype=np.float64
            )
            sin_theta = np.dot(cross, a)
            cos_theta = np.dot(vp_norm, vc_norm)

            angle = np.arctan2(sin_theta, cos_theta)
            return float(np.degrees(angle)) if degrees else float(angle)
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

        wrist_raw = root_origin.get("origin")
        if wrist_raw is None:
            return None
        wrist_pt = np.asarray(wrist_raw, dtype=np.float64)

        palm_normal_ref = self._get_palm_normal_reference(
            wrist_pt=wrist_pt,
            hand_dict=hand_dict,
            cor=cor,
        )

        result = {}

        for finger_name in self.fingers_name:
            result[finger_name] = {}

            if (
                finger_name not in cor
                or finger_name not in hand_dict
                or finger_name not in aor
            ):
                result[finger_name] = None
                continue

            finger_cor = cor.get(finger_name) or {}
            finger_hand = hand_dict.get(finger_name) or {}
            finger_aor = aor.get(finger_name) or {}

            finger_points = finger_hand.get("points") or {}
            tip = finger_points.get("tip")
            if tip is None:
                result[finger_name] = None
                continue

            # Chuỗi 5 điểm giải phẫu: wrist(0), mcp(1), pip(2), dip(3), tip(4)
            pts = [wrist_pt]
            for joint in self.fe_joints_dimension:
                frame_name = self.joint_to_frame.get(joint)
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

            # 1. Dựng R_palm (Wrist -> MCP) và R_prox (MCP -> PIP) đồng bộ trục thuận tay phải
            R_palm = (
                self._build_palm_rotation(
                    wrist_pt=pts[0],
                    mcp_pt=pts[1],
                    palm_normal_ref=palm_normal_ref,
                )
                if palm_normal_ref is not None
                else None
            )
            R_prox = (
                self._build_proximal_rotation(
                    mcp_pt=pts[1],
                    pip_pt=pts[2],
                    R_palm=R_palm,
                )
                if R_palm is not None
                else None
            )

            for joint_idx, joint in enumerate(self.fe_joints_dimension, start=1):
                # Khớp 2-DoF (MCP): Euler Decomposition (Intrinsic XY)
                if joint in self.aa_joints_dimension:
                    if R_palm is not None and R_prox is not None:
                        fe_angle, aa_angle = self._compute_euler_angles(
                            R_parent=R_palm,
                            R_child=R_prox,
                        )
                        result[finger_name][joint] = {
                            "flexion_extension": fe_angle,
                            "abduction_adduction": aa_angle,
                            "is_valid": True,
                        }
                    else:
                        result[finger_name][joint] = None
                    continue

                # Các khớp 1-DoF (PIP, DIP): Chiếu lên trục X thuận tay phải của R_prox
                # (khớp 100% với phép xoay _rot_x trong ForwardKinematics)
                joint_aor = finger_aor.get(joint) or {}
                fe_axis = joint_aor.get("flexion_extension") or {}

                if R_prox is not None:
                    axis_dir = R_prox[:, 0]
                elif fe_axis.get("is_valid") and fe_axis.get("direction") is not None:
                    axis_dir = fe_axis["direction"]
                else:
                    result[finger_name][joint] = None
                    continue

                v_parent = pts[joint_idx] - pts[joint_idx - 1]
                v_child = pts[joint_idx + 1] - pts[joint_idx]

                fe_angle = self._compute_joint_angles(
                    v_parent=v_parent,
                    v_child=v_child,
                    axis_dir=axis_dir,
                )

                if fe_angle is None:
                    result[finger_name][joint] = None
                    continue

                result[finger_name][joint] = {
                    "flexion_extension": fe_angle,
                    "is_valid": True,
                }

        return result
