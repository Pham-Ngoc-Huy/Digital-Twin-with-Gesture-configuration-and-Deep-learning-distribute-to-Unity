import copy
from collections import deque

import numpy as np

from src.utils import CfgParse, Normalize

from ..base import Kinematics


class FunctionalConstraints(Kinematics):
    """
    Functional Constraints:
    - Quan hệ liên khớp gân gấp: theta_dip = (2/3) * theta_pip.
    - Suy luận góc nội suy phục vụ khôi phục occlusion (Figure 5c, 5d).
    - Giới hạn biên độ sinh lý (RoM limits) & bộ lọc thông thấp FIR.
    """

    def __init__(self, hands_cfg_path: str):
        super().__init__(hands_cfg_path=hands_cfg_path)
        self.hands_cfg = CfgParse(path=self.hands_cfg_path).process()
        self.fingers_name = self.hands_cfg["fingers_name"]

        func_cfg = (self.hands_cfg.get("constraints") or {}).get(
            "functional_constraints"
        ) or {}
        self.enabled = func_cfg.get("enabled", True)
        self.rom_limits = func_cfg.get("rom_limits_deg") or {}
        self.coupling_ratio = float(func_cfg.get("dip_pip_coupling_ratio", 2.0 / 3.0))
        self.fir_window = int(func_cfg.get("fir_window_size", 3))

        self.angle_history: dict[str, dict[str, deque]] = {}
        for f in self.fingers_name:
            if f == "thumb":
                self.angle_history[f] = {
                    "cmc_fe": deque(maxlen=self.fir_window),
                    "cmc_aa": deque(maxlen=self.fir_window),
                    "mcp_fe": deque(maxlen=self.fir_window),
                    "ip_fe": deque(maxlen=self.fir_window),
                }
            else:
                self.angle_history[f] = {
                    "mcp_fe": deque(maxlen=self.fir_window),
                    "mcp_aa": deque(maxlen=self.fir_window),
                    "pip_fe": deque(maxlen=self.fir_window),
                    "dip_fe": deque(maxlen=self.fir_window),
                }

    def infer_dip_from_proximal_chain(
        self, mcp: np.ndarray, pip: np.ndarray, dip: np.ndarray, flex_axis: np.ndarray
    ) -> float:
        """Infer DIP flexion angle (degrees) from the proximal chain (MCP->PIP->DIP)."""
        v_prox = Normalize(v=(pip - mcp)).process()
        v_inter = Normalize(v=(dip - pip)).process()
        axis = Normalize(v=flex_axis).process()

        cos_pip = np.clip(np.dot(v_prox, v_inter), -1.0, 1.0)
        sin_pip = np.dot(np.cross(v_prox, v_inter), axis)

        theta_pip_deg = float(np.degrees(np.arctan2(sin_pip, cos_pip)))

        return self.coupling_ratio * theta_pip_deg

    def infer_dip_from_distal_chain(
        self,
        mcp: np.ndarray,
        dip: np.ndarray,
        tip: np.ndarray,
        flex_axis: np.ndarray,
    ) -> float:
        """Infer DIP flexion angle (degrees) from the distal chain (MCP->DIP->TIP)."""
        v_chord = Normalize(v=(dip - mcp)).process()
        v_dist = Normalize(v=(tip - dip)).process()
        axis = Normalize(v=flex_axis).process()

        cos_total = np.clip(np.dot(v_chord, v_dist), -1.0, 1.0)
        sin_total = np.dot(np.cross(v_chord, v_dist), axis)
        theta_total_deg = abs(float(np.degrees(np.arctan2(sin_total, cos_total))))

        # theta_total ~ theta_pip + theta_dip = (5/3)*theta_pip => theta_dip = 0.4 * theta_total
        return (self.coupling_ratio / (1.0 + self.coupling_ratio)) * theta_total_deg

    def _clip_and_smooth(
        self, finger: str, hist_key: str, value: float, limits: list[float]
    ) -> float:
        clipped = float(np.clip(value, limits[0], limits[1]))
        self.angle_history[finger][hist_key].append(clipped)
        return float(np.mean(self.angle_history[finger][hist_key]))

    def apply_rom_and_fir(self, angles_dict: dict | None) -> dict | None:
        """Kẹp góc theo dải RoM sinh lý và làm mượt bằng bộ lọc thông thấp FIR (trang 1995)."""
        if angles_dict is None or not self.enabled:
            return angles_dict

        out = copy.deepcopy(angles_dict)

        lim_mcp_fe = self.rom_limits.get("mcp_fe", [0.0, 90.0])
        lim_mcp_aa = self.rom_limits.get("mcp_aa", [-15.0, 15.0])
        lim_pip_fe = self.rom_limits.get("pip_fe", [0.0, 110.0])
        lim_dip_fe = self.rom_limits.get("dip_fe", [0.0, 90.0])

        lim_thumb_cmc_fe = self.rom_limits.get("cmc_fe", [-180.0, 180.0])
        lim_thumb_cmc_aa = self.rom_limits.get("cmc_aa", [-180.0, 180.0])
        lim_thumb_mcp_fe = self.rom_limits.get("mcp_thumb_fe", [-180.0, 180.0])
        lim_thumb_ip_fe = self.rom_limits.get("ip_fe", [-180.0, 180.0])

        for f in self.fingers_name:
            f_joints = out.get(f)
            if not f_joints:
                continue

            if f == "thumb":
                if (f_joints.get("cmc") or {}).get("is_valid"):
                    f_joints["cmc"]["flexion_extension"] = self._clip_and_smooth(
                        finger=f,
                        hist_key="cmc_fe",
                        value=f_joints["cmc"]["flexion_extension"],
                        limits=lim_thumb_cmc_fe,
                    )

                    f_joints["cmc"]["abduction_adduction"] = self._clip_and_smooth(
                        finger=f,
                        hist_key="cmc_aa",
                        value=f_joints["cmc"]["abduction_adduction"],
                        limits=lim_thumb_cmc_aa,
                    )

                if (f_joints.get("mcp") or {}).get("is_valid"):
                    f_joints["mcp"]["flexion_extension"] = self._clip_and_smooth(
                        finger=f,
                        hist_key="mcp_fe",
                        value=f_joints["mcp"]["flexion_extension"],
                        limits=lim_thumb_mcp_fe,
                    )

                if (f_joints.get("ip") or {}).get("is_valid"):
                    f_joints["ip"]["flexion_extension"] = self._clip_and_smooth(
                        finger=f,
                        hist_key="ip_fe",
                        value=f_joints["ip"]["flexion_extension"],
                        limits=lim_thumb_ip_fe,
                    )
            else:
                if (f_joints.get("mcp") or {}).get("is_valid"):
                    fe = float(
                        np.clip(
                            f_joints["mcp"]["flexion_extension"],
                            lim_mcp_fe[0],
                            lim_mcp_fe[1],
                        )
                    )
                    aa = float(
                        np.clip(
                            f_joints["mcp"]["abduction_adduction"],
                            lim_mcp_aa[0],
                            lim_mcp_aa[1],
                        )
                    )
                    self.angle_history[f]["mcp_fe"].append(fe)
                    self.angle_history[f]["mcp_aa"].append(aa)
                    f_joints["mcp"]["flexion_extension"] = float(
                        np.mean(self.angle_history[f]["mcp_fe"])
                    )
                    f_joints["mcp"]["abduction_adduction"] = float(
                        np.mean(self.angle_history[f]["mcp_aa"])
                    )

                if (f_joints.get("pip") or {}).get("is_valid"):
                    fe = float(
                        np.clip(
                            f_joints["pip"]["flexion_extension"],
                            lim_pip_fe[0],
                            lim_pip_fe[1],
                        )
                    )
                    self.angle_history[f]["pip_fe"].append(fe)
                    f_joints["pip"]["flexion_extension"] = float(
                        np.mean(self.angle_history[f]["pip_fe"])
                    )

                if (f_joints.get("dip") or {}).get("is_valid"):
                    fe = float(
                        np.clip(
                            f_joints["dip"]["flexion_extension"],
                            lim_dip_fe[0],
                            lim_dip_fe[1],
                        )
                    )
                    self.angle_history[f]["dip_fe"].append(fe)
                    f_joints["dip"]["flexion_extension"] = float(
                        np.mean(self.angle_history[f]["dip_fe"])
                    )

        return out

    def process(self):
        pass
