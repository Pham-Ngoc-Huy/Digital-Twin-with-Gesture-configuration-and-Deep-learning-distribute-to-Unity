import copy

import numpy as np

from src.utils import CfgParse

from ..base import Kinematics
from .functional_constraints import FunctionalConstraints
from .geometrical_constraints import GeometricalConstraints


class OcclusionRecovery(Kinematics):
    """
    Điều phối khôi phục điểm mốc bị che khuất (Figure 5b, 5c, 5d)
    bằng cách kết hợp GeometricalConstraints và FunctionalConstraints.
    """

    def __init__(
        self,
        hands_cfg_path: str,
        geo_constraints: GeometricalConstraints,
        func_constraints: FunctionalConstraints,
    ):
        super().__init__(hands_cfg_path=hands_cfg_path)
        self.hands_cfg = CfgParse(path=self.hands_cfg_path).process()
        self.fingers_name = self.hands_cfg["fingers_name"]
        self.geo = geo_constraints
        self.func = func_constraints

    def process(
        self,
        local_state: dict,
        cor_state: dict,
        anthropometric_params: dict | None,
    ) -> tuple[dict, dict, dict]:
        if not self.geo.enabled or anthropometric_params is None:
            return local_state, cor_state, {}

        rec_local = copy.deepcopy(local_state)
        rec_cor = copy.deepcopy(cor_state)
        report = {}

        for finger in self.fingers_name:
            f_len = anthropometric_params.get(finger)
            if not f_len:
                continue

            f_cor = rec_cor.get(finger) or {}
            f_pts = (rec_local.get(finger) or {}).get("points") or {}
            f_frames = (rec_local.get(finger) or {}).get("local_frames") or {}

            if finger == "thumb":
                cmc = (
                    np.asarray(f_cor["metacarpal"]["origin"], dtype=np.float64)
                    if (f_cor.get("metacarpal") or {}).get("is_valid")
                    else None
                )
                mcp = (
                    np.asarray(f_cor["proximal"]["origin"], dtype=np.float64)
                    if (f_cor.get("proximal") or {}).get("is_valid")
                    else None
                )
                ip = (
                    np.asarray(f_cor["distal"]["origin"], dtype=np.float64)
                    if (f_cor.get("distal") or {}).get("is_valid")
                    else None
                )
                tip = (
                    np.asarray(f_pts["tip"], dtype=np.float64)
                    if f_pts.get("tip") is not None
                    else None
                )

                # Chỉ kiểm tra hợp lệ hình học (không áp dụng liên động DIP = 2/3 PIP)
                valid_meta = (
                    self.geo.is_segment_valid(cmc, mcp, float(f_len["metacarpal"]))
                    if "metacarpal" in f_len
                    else True
                )
                valid_prox = (
                    self.geo.is_segment_valid(mcp, ip, float(f_len["proximal"]))
                    if "proximal" in f_len
                    else True
                )
                valid_dist = (
                    self.geo.is_segment_valid(ip, tip, float(f_len["distal"]))
                    if "distal" in f_len
                    else True
                )

                is_occluded = not (valid_meta and valid_prox and valid_dist)

                report[finger] = {
                    "recovered": [],
                    "is_occluded": is_occluded,
                }
                continue

            mcp = (
                np.asarray(f_cor["proximal"]["origin"], dtype=np.float64)
                if (f_cor.get("proximal") or {}).get("is_valid")
                else None
            )
            pip = (
                np.asarray(f_cor["intermediate"]["origin"], dtype=np.float64)
                if (f_cor.get("intermediate") or {}).get("is_valid")
                else None
            )
            dip = (
                np.asarray(f_cor["distal"]["origin"], dtype=np.float64)
                if (f_cor.get("distal") or {}).get("is_valid")
                else None
            )
            tip = (
                np.asarray(f_pts["tip"], dtype=np.float64)
                if f_pts.get("tip") is not None
                else None
            )

            recovered = []

            # 1. Figure 5b (Palm): Khôi phục MCP qua GeometricalConstraints
            mcp, is_mcp_rec = self.geo.recover_palm_mcp(finger, mcp)
            if is_mcp_rec and mcp is not None:
                f_cor["proximal"]["origin"] = mcp
                f_cor["proximal"]["is_valid"] = True
                recovered.append("mcp(5b)")

            prox_frame = f_frames.get("proximal") or {}
            flex_axis = (
                np.asarray(prox_frame["x_axis"], dtype=np.float64)
                if prox_frame.get("is_valid") and prox_frame.get("x_axis") is not None
                else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            )

            valid_prox = self.geo.is_segment_valid(mcp, pip, float(f_len["proximal"]))
            valid_inter = self.geo.is_segment_valid(
                pip, dip, float(f_len["intermediate"])
            )
            valid_dist = self.geo.is_segment_valid(dip, tip, float(f_len["distal"]))

            # 2. Figure 5d (Distal Phalanges): Khuất TIP -> gọi Functional lấy góc, gọi Geometrical dựng TIP
            if (
                valid_prox
                and valid_inter
                and not valid_dist
                and all(p is not None for p in [mcp, pip, dip])
            ):
                theta_dip = self.func.infer_dip_from_proximal_chain(
                    mcp, pip, dip, flex_axis
                )
                f_pts["tip"] = self.geo.project_polar_3d(
                    origin=dip,
                    dir_vec=dip - pip,
                    normal=flex_axis,
                    rho=float(f_len["distal"]),
                    theta_deg=theta_dip,
                )
                recovered.append("tip(5d)")

            # 3. Figure 5c (Proximal Phalanges): Khuất PIP -> gọi Functional lấy góc, gọi Geometrical dựng PIP
            elif (
                not valid_prox
                and not valid_inter
                and valid_dist
                and all(p is not None for p in [mcp, dip, tip])
            ):
                theta_dip = self.func.infer_dip_from_distal_chain(
                    mcp, dip, tip, flex_axis
                )
                f_cor["intermediate"]["origin"] = self.geo.project_polar_3d(
                    origin=dip,
                    dir_vec=dip - tip,
                    normal=flex_axis,
                    rho=float(f_len["intermediate"]),
                    theta_deg=-theta_dip,
                )
                f_cor["intermediate"]["is_valid"] = True
                recovered.append("pip(5c)")

            report[finger] = {"recovered": recovered, "is_occluded": len(recovered) > 0}

        return rec_local, rec_cor, report
