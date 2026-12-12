import numpy as np

from src.utils import CfgParse, CrossProduct, Normalize

from ..base import Kinematics


class ForwardKinematics(Kinematics):
    """
    Tái tạo chuỗi khớp 3D (MCP -> PIP -> DIP -> TIP) bằng Forward Kinematics
    từ góc khớp đã qua FunctionalConstraints và chiều dài đốt xương bất biến (AnthropometricModel),
    đồng thời tính sai số tái chiếu Delta_r (mm) theo Eq. (5) (Cerveri et al., 2007).
    """

    def __init__(self, hands_cfg_path: str):
        super().__init__(hands_cfg_path=hands_cfg_path)
        self.hands_cfg = CfgParse(path=self.hands_cfg_path).process()
        self.fingers_name = self.hands_cfg["fingers_name"]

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

    def _build_palm_rotation(
        self,
        wrist_pt: np.ndarray,
        mcp_pt: np.ndarray,
        idx_mcp: np.ndarray,
        pnk_mcp: np.ndarray,
        ref_y: np.ndarray | None = None,
    ) -> np.ndarray | None:
        try:
            palm_normal = Normalize(
                v=CrossProduct(v1=idx_mcp - wrist_pt, v2=pnk_mcp - wrist_pt).process()
            ).process()
            if ref_y is not None and np.dot(palm_normal, ref_y) < 0:
                palm_normal = -palm_normal

            z_palm = Normalize(v=mcp_pt - wrist_pt).process()
            y_proj = palm_normal - np.dot(palm_normal, z_palm) * z_palm
            y_palm = Normalize(v=y_proj).process()
            x_palm = Normalize(v=CrossProduct(v1=y_palm, v2=z_palm).process()).process()
            return np.column_stack([x_palm, y_palm, z_palm])
        except Exception:
            return None

    def process(
        self,
        root_state: dict,
        local_state: dict,
        cor_state: dict,
        angles_dict: dict | None,
        anthropometric_params: dict | None,
    ) -> dict | None:
        """
        Trả về dictionary chứa tọa độ tái tạo (`points_fk`) và sai số tái chiếu (`errors_mm`) cho từng ngón.
        """
        if any(
            x is None
            for x in [
                root_state,
                local_state,
                cor_state,
                angles_dict,
                anthropometric_params,
            ]
        ):
            return None

        wrist_pt = np.asarray(root_state["origin"], dtype=np.float64)

        def _get_pt(fname: str, frame_key: str, pt_key: str) -> np.ndarray | None:
            f_cor = (cor_state.get(fname) or {}).get(frame_key) or {}
            if f_cor.get("is_valid") and f_cor.get("origin") is not None:
                return np.asarray(f_cor["origin"], dtype=np.float64)
            pts = (local_state.get(fname) or {}).get("points") or {}
            return (
                np.asarray(pts[pt_key], dtype=np.float64)
                if pts.get(pt_key) is not None
                else None
            )

        idx_mcp = _get_pt("index", "proximal", "mcp")
        pnk_mcp = _get_pt("pinky", "proximal", "mcp")
        if idx_mcp is None or pnk_mcp is None:
            return None

        ref_prox = ((local_state.get("index") or {}).get("local_frames") or {}).get(
            "proximal"
        )
        ref_y = (
            np.asarray(ref_prox["y_axis"], dtype=np.float64)
            if (ref_prox and ref_prox.get("y_axis") is not None)
            else None
        )

        fk_report = {}

        for f in self.fingers_name:
            f_ang = angles_dict.get(f)
            f_len = anthropometric_params.get(f)
            mcp_gt = _get_pt(f, "proximal", "mcp")
            pip_gt = _get_pt(f, "intermediate", "pip")
            dip_gt = _get_pt(f, "distal", "dip")
            pts = (local_state.get(f) or {}).get("points") or {}
            tip_gt = (
                np.asarray(pts["tip"], dtype=np.float64)
                if pts.get("tip") is not None
                else None
            )

            if not f_ang or not f_len or mcp_gt is None:
                fk_report[f] = None
                continue

            mcp_a, pip_a, dip_a = f_ang.get("mcp"), f_ang.get("pip"), f_ang.get("dip")
            if not (
                mcp_a
                and pip_a
                and dip_a
                and mcp_a.get("is_valid")
                and pip_a.get("is_valid")
                and dip_a.get("is_valid")
            ):
                fk_report[f] = None
                continue

            R_palm = self._build_palm_rotation(
                wrist_pt, mcp_gt, idx_mcp, pnk_mcp, ref_y
            )
            if R_palm is None:
                fk_report[f] = None
                continue

            # Chuỗi Forward Kinematics (Eq. 1 - 4)
            R_prox = (
                R_palm
                @ self._rot_x(np.deg2rad(mcp_a["flexion_extension"]))
                @ self._rot_y(np.deg2rad(mcp_a["abduction_adduction"]))
            )
            pip_fk = mcp_gt + float(f_len["proximal"]) * R_prox[:, 2]

            R_inter = R_prox @ self._rot_x(np.deg2rad(pip_a["flexion_extension"]))
            dip_fk = pip_fk + float(f_len["intermediate"]) * R_inter[:, 2]

            R_dist = R_inter @ self._rot_x(np.deg2rad(dip_a["flexion_extension"]))
            tip_fk = dip_fk + float(f_len["distal"]) * R_dist[:, 2]

            # Tính sai số tái chiếu Delta_r (mm) theo Eq. (5) trang 1996
            err_pip = (
                float(np.linalg.norm(pip_fk - pip_gt) * 1000.0)
                if pip_gt is not None
                else None
            )
            err_dip = (
                float(np.linalg.norm(dip_fk - dip_gt) * 1000.0)
                if dip_gt is not None
                else None
            )
            err_tip = (
                float(np.linalg.norm(tip_fk - tip_gt) * 1000.0)
                if tip_gt is not None
                else None
            )

            valid_errs = [e for e in [err_pip, err_dip, err_tip] if e is not None]
            mean_rmse = (
                float(np.sqrt(np.mean(np.square(valid_errs)))) if valid_errs else None
            )

            fk_report[f] = {
                "points_fk": {
                    "mcp": mcp_gt,
                    "pip": pip_fk,
                    "dip": dip_fk,
                    "tip": tip_fk,
                },
                "errors_mm": {
                    "pip": round(err_pip, 3) if err_pip is not None else None,
                    "dip": round(err_dip, 3) if err_dip is not None else None,
                    "tip": round(err_tip, 3) if err_tip is not None else None,
                    "rmse": round(mean_rmse, 3) if mean_rmse is not None else None,
                },
            }

        return fk_report
