from abc import ABC, abstractmethod

import numpy as np

from src.utils import CfgParse, CrossProduct, Normalize

DEFAULT_HANDS_CFG_PATH = "src/process/config/cfg.yaml"


class Kinematics(ABC):
    def __init__(self, hands_cfg_path: str | None = None):
        self.hands_cfg_path = hands_cfg_path or DEFAULT_HANDS_CFG_PATH
        self.hands_cfg = (
            CfgParse(path=self.hands_cfg_path).process() if self.hands_cfg_path else {}
        )

    @abstractmethod
    def process(self, *args, **kwargs):
        pass

    def get_lateral_palm_axis(
        self,
        hand_dict: dict,
        cor: dict | None = None,
    ) -> np.ndarray | None:
        try:
            frame_mapping = self.hands_cfg.get("frames_mapping", {})
            mcp_frame = next(
                (f for f, j in frame_mapping.items() if j == "mcp"),
                "proximal",
            )
            mcp_pts = {}
            for fname in ["index", "pinky"]:
                f_cor = ((cor or {}).get(fname) or {}).get(mcp_frame) or {}
                if f_cor.get("is_valid") and f_cor.get("origin") is not None:
                    mcp_pts[fname] = np.asarray(f_cor["origin"], dtype=np.float64)
                else:
                    f_pts = ((hand_dict or {}).get(fname) or {}).get("points") or {}
                    if f_pts.get("mcp") is not None:
                        mcp_pts[fname] = np.asarray(f_pts["mcp"], dtype=np.float64)

            if "index" not in mcp_pts or "pinky" not in mcp_pts:
                return None

            # pinky - index -> since 'we' use 'right-hand'
            return np.asarray(
                Normalize(v=mcp_pts["pinky"] - mcp_pts["index"]).process(),
                dtype=np.float64,
            )
        except Exception:
            return None

    def _build_frame_from_z_and_x(
        self,
        z_vec: np.ndarray,
        x_ref: np.ndarray,
    ) -> np.ndarray | None:
        """
        Structure rotation matrix of right-hand 3x3 from z-axis
        and reference vector X
        """
        try:
            z_axis = np.asarray(Normalize(v=z_vec).process(), dtype=np.float64)
            x_proj = x_ref - np.dot(x_ref, z_axis) * z_axis
            x_axis = np.asarray(Normalize(v=x_proj).process(), dtype=np.float64)
            y_axis = np.asarray(
                Normalize(v=CrossProduct(v1=z_axis, v2=x_axis).process()).process(),
                dtype=np.float64,
            )
            return np.column_stack([x_axis, y_axis, z_axis])
        except Exception:
            return None

    def build_metacarpal_frame(
        self,
        wrist_pt: np.ndarray,
        mcp_pt: np.ndarray,
        lateral_x_ref: np.ndarray,
    ) -> np.ndarray | None:
        return self._build_frame_from_z_and_x(
            z_vec=mcp_pt - wrist_pt,
            x_ref=lateral_x_ref,
        )

    def build_zero_roll_proximal_frame(
        self,
        mcp_pt: np.ndarray,
        pip_pt: np.ndarray,
        R_palm: np.ndarray,
    ) -> np.ndarray | None:
        return self._build_frame_from_z_and_x(
            z_vec=pip_pt - mcp_pt,
            x_ref=R_palm[:, 0],
        )

    def build_thumb_base_frame(
        self, hand_dict: dict, cor: dict | None = None
    ) -> np.ndarray | None:
        """
        Build the reference base frame for the thumb CMC joint following ISB
        recommendations (Wu et al., 2005):
        when dedicated trapezial markers are unavailable,
        the 2nd metacarpal (Index) coordinate system serves as the
        proximal reference frame.
        """
        try:
            # 1. Lấy tâm khớp MCP của ngón trỏ (ưu tiên từ CoR, fallback về landmark)
            idx_cor = ((cor or {}).get("index") or {}).get("proximal") or {}

            if idx_cor.get("is_valid") and idx_cor.get("origin") is not None:
                index_mcp_pt = np.asarray(idx_cor["origin"], dtype=np.float64)
            else:
                index_mcp_pt = np.asarray(
                    hand_dict["index"]["points"]["mcp"], dtype=np.float64
                )

            # 2. Lấy tọa độ gốc cổ tay (Landmark 0)
            wrist_val = hand_dict.get("wrist")
            if isinstance(wrist_val, dict):
                wrist_pt = np.asarray(wrist_val["points"]["wrist"], dtype=np.float64)
            else:
                wrist_pt = np.asarray(wrist_val, dtype=np.float64)

            # 3. Trục ngang bàn tay (Index MCP -> Pinky MCP)
            u_lateral_axis = self.get_lateral_palm_axis(
                hand_dict=hand_dict,
                cor=cor,
            )
            if u_lateral_axis is None:
                return None

            # 4. Dựng hệ trục xương bàn thứ 2 (2nd Metacarpal Frame)
            return self.build_metacarpal_frame(
                wrist_pt=wrist_pt,
                mcp_pt=index_mcp_pt,
                lateral_x_ref=u_lateral_axis,
            )
        except Exception:
            return None
