import copy
import math
import time

import numpy as np

from .cfg_parse import CfgParse
from .utils_base import Utils


class KalmanFilter(Utils):
    """Simple 1D Kalman filter baseline (for ablation against AEKF)."""

    def __init__(self, q: float = 1.0, r: float = 4.0):
        self.q = float(q)
        self.r = float(r)
        self.x: float | None = None
        self.p: float = float(r)
        self.p_pred: float | None = None
        self.k: float | None = None
        self.initialized = False

    def update(self, z: float | None) -> float | None:
        if z is not None and not math.isfinite(float(z)):
            z = None

        if not self.initialized:
            if z is None:
                return None
            self.x = float(z)
            self.p = self.r
            self.initialized = True
            return self.x

        # Predict
        self.p_pred = self.p + self.q

        if z is None:
            self.p = self.p_pred
            return self.x

        # Update
        z_val = float(z)
        self.k = self.p_pred / (self.p_pred + self.r)
        self.x = self.x + self.k * (z_val - self.x)
        self.p = (1.0 - self.k) * self.p_pred
        return self.x

    def process(self, z: float | None = None) -> float | None:
        return self.update(z)


class ExtendKalmanFilter(Utils):
    """
    Adaptive Extended Kalman Filter (AEKF) for a 1-DoF joint angle using a
    constant-velocity state vector x = [theta, omega]^T.

    References:
    - Welch, G., & Bishop, G. (1995/2006). An Introduction to the Kalman Filter.
      UNC-Chapel Hill, TR 95-041.
    - Mehra, R. K. (1970). On the identification of variances and adaptive
      Kalman filtering. IEEE TAC, 15(2), 175-184.
    - Akhlaghi, S., Zhou, N., & Huang, Z. (2017). Adaptive adjustment of noise
      covariance in Kalman filter for dynamic state estimation. IEEE PESGM.
    """

    def __init__(
        self,
        dt: float,
        q_angle: float,
        q_vel: float,
        r_init: float,
        alpha: float,
        r_min: float,
        r_max: float,
        q_min: float,
        q_max: float,
        p_max: float,
        rom_limits: tuple[float, float] | None = None,
    ):
        self.default_dt = float(dt)
        self.alpha = float(np.clip(alpha, 0.0, 0.999))
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self.q_min = float(q_min)
        self.q_max = float(q_max)
        self.p_max = float(p_max)
        self.rom_limits = rom_limits

        self.x = np.zeros((2, 1), dtype=np.float64)  # [theta (deg), omega (deg/s)]
        self.P = np.diag([float(r_init), float(q_vel)])
        self.Q = np.diag([float(q_angle), float(q_vel)])
        self.R = float(r_init)
        self.H = np.array([[1.0, 0.0]], dtype=np.float64)
        self.I = np.eye(2, dtype=np.float64)

        self.initialized = False
        self.last_innovation: float = 0.0
        self.last_residual: float = 0.0
        self.last_nis: float = 0.0
        self.innov_ema: float = 0.0
        self.last_gain: np.ndarray = np.zeros((2, 1), dtype=np.float64)
        self.q_angle_base: float = float(q_angle)
        self.q_vel_base: float = float(q_vel)

    def _state_transition(self, dt: float) -> np.ndarray:
        return np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)

    def _clip_angle(self, angle: float) -> float:
        if self.rom_limits is None:
            return float(angle)
        return float(np.clip(angle, self.rom_limits[0], self.rom_limits[1]))

    def reset(self) -> None:
        self.x[:] = 0.0
        self.initialized = False

    def update(self, z: float | None, dt: float | None = None) -> float | None:
        if z is not None and not math.isfinite(float(z)):
            z = None

        step_dt = self.default_dt if dt is None else float(np.clip(dt, 1e-3, 0.25))

        if not self.initialized:
            if z is None:
                return None
            self.x[0, 0] = self._clip_angle(float(z))
            self.x[1, 0] = 0.0
            self.initialized = True
            return float(self.x[0, 0])

        # --- PREDICT ---
        F = self._state_transition(step_dt)
        x_pred = F @ self.x
        if self.rom_limits is not None:
            x_pred[0, 0] = self._clip_angle(x_pred[0, 0])
        P_pred = F @ self.P @ F.T + self.Q

        # Predict-only on occlusion / invalid frame
        if z is None:
            self.x = x_pred
            # Dampen velocity slightly while occluded to avoid unbounded drift
            self.x[1, 0] *= 0.85
            self.P = np.clip(P_pred, -self.p_max, self.p_max)
            self.P[0, 0] = max(self.P[0, 0], self.q_min)
            self.P[1, 1] = max(self.P[1, 1], self.q_min)
            return float(self.x[0, 0])

        # --- UPDATE ---
        z_val = float(z)
        d_k = z_val - float((self.H @ x_pred)[0, 0])  # innovation (pre-fit residual)
        S = float((self.H @ P_pred @ self.H.T)[0, 0]) + self.R
        S = max(S, 1e-9)
        K = (P_pred @ self.H.T) / S  # shape (2, 1)

        x_upd = x_pred + K * d_k
        if self.rom_limits is not None:
            x_upd[0, 0] = self._clip_angle(x_upd[0, 0])

        # Joseph form covariance update for numerical symmetry & PSD guarantee
        I_KH = self.I - K @ self.H
        P_upd = I_KH @ P_pred @ I_KH.T + (K @ K.T) * self.R

        # --- DECOUPLED NIS-GATED ADAPTIVE Q/R UPDATE ---
        # Separate persistent maneuver lag (same-sign innovations -> raise Q, freeze R)
        # from zero-mean measurement noise (adapt R, relax Q toward quiet baseline).
        eps_k = z_val - float((self.H @ x_upd)[0, 0])  # post-fit residual
        hpht = float((self.H @ P_pred @ self.H.T)[0, 0])
        nis = (d_k * d_k) / S
        self.innov_ema = 0.65 * self.innov_ema + 0.35 * d_k

        # Single-frame spike: high NIS with small prior bias -> treat as outlier, raise R briefly
        is_persistent_maneuver = abs(self.innov_ema) > max(2.2, 0.7 * math.sqrt(self.R))
        is_spike = (nis > 9.0) and (not is_persistent_maneuver)

        if is_persistent_maneuver:
            # Fast flexion/extension: do NOT inflate R; expand Q so K tracks motion with low lag
            scale = float(np.clip(1.0 + 0.35 * nis, 1.0, 4.0))
            k_d = K * d_k
            q_est = k_d @ k_d.T
            q0 = max(float(self.Q[0, 0]) * scale * 0.5, float(q_est[0, 0]))
            q1 = max(
                float(self.Q[1, 1]) * scale,
                float(q_est[1, 1]),
                (abs(d_k) / max(step_dt, 1e-3)) ** 2 * 0.05,
            )
            self.Q[0, 0] = float(
                np.clip(
                    self.alpha * self.Q[0, 0] + (1.0 - self.alpha) * q0,
                    self.q_min,
                    self.q_max,
                )
            )
            self.Q[1, 1] = float(
                np.clip(
                    self.alpha * self.Q[1, 1] + (1.0 - self.alpha) * q1,
                    self.q_min,
                    self.q_max,
                )
            )
        elif is_spike:
            # Isolated outlier spike: boost R quickly without destabilizing Q
            r_est = eps_k * eps_k + hpht
            self.R = float(np.clip(0.5 * self.R + 0.5 * r_est, self.r_min, self.r_max))
        else:
            # Stationary / zero-mean jitter: adapt R (Akhlaghi et al., 2017) and relax Q
            r_est = eps_k * eps_k + hpht
            self.R = float(
                np.clip(
                    self.alpha * self.R + (1.0 - self.alpha) * r_est,
                    self.r_min,
                    self.r_max,
                )
            )
            self.Q[0, 0] = float(
                np.clip(
                    self.alpha * self.Q[0, 0] + (1.0 - self.alpha) * self.q_angle_base,
                    self.q_min,
                    self.q_max,
                )
            )
            self.Q[1, 1] = float(
                np.clip(
                    self.alpha * self.Q[1, 1] + (1.0 - self.alpha) * self.q_vel_base,
                    self.q_min,
                    self.q_max,
                )
            )

        self.Q[0, 1] = 0.0
        self.Q[1, 0] = 0.0

        self.x = x_upd
        self.P = P_upd
        self.last_innovation = d_k
        self.last_residual = eps_k
        self.last_nis = nis
        self.last_gain = K
        return float(self.x[0, 0])

    def process(self, z: float | None = None, dt: float | None = None) -> float | None:
        return self.update(z=z, dt=dt)


class HandAngleAEKF(Utils):
    """
    Per-finger / per-joint Adaptive Extended Kalman Filter wrapper matching the
    repository's angle dictionary schema (`final_angles`).

    Reads parameters from `cfg.yaml` under `kalman_filter:`.
    """

    def __init__(self, hands_cfg_path: str):
        self.cfg = CfgParse(path=hands_cfg_path).process()
        kf_cfg = self.cfg.get("kalman_filter") or {}
        self.enabled = bool(kf_cfg.get("enabled", True))
        self.default_dt = float(kf_cfg.get("dt"))

        self.q_angle = float(kf_cfg.get("q_angle"))
        self.q_vel = float(kf_cfg.get("q_vel"))
        self.r_init = float(kf_cfg.get("r_init"))
        self.alpha = float(kf_cfg.get("alpha"))
        self.r_min = float(kf_cfg.get("r_min"))
        self.r_max = float(kf_cfg.get("r_max"))

        self.q_min = float(kf_cfg["q_min"])
        self.q_max = float(kf_cfg["q_max"])
        self.p_max = float(kf_cfg["p_max"])

        func_cfg = (self.cfg.get("constraints") or {}).get(
            "functional_constraints"
        ) or {}

        self.rom_limits = func_cfg.get("rom_limits_deg") or {}
        self.fingers_name = self.cfg.get("fingers_name") or [
            "thumb",
            "index",
            "middle",
            "ring",
            "pinky",
        ]

        self._filters: dict[str, dict[str, ExtendKalmanFilter]] = {}
        self._last_time: float | None = None
        self._init_filters()

    def _rom_pair(self, key: str) -> tuple[float, float] | None:
        lim = self.rom_limits.get(key)
        if isinstance(lim, (list, tuple)) and len(lim) == 2:
            return (float(lim[0]), float(lim[1]))
        return None

    def _make_filter(self, rom_key: str) -> ExtendKalmanFilter:
        return ExtendKalmanFilter(
            dt=self.default_dt,
            q_angle=self.q_angle,
            q_vel=self.q_vel,
            r_init=self.r_init,
            alpha=self.alpha,
            r_min=self.r_min,
            r_max=self.r_max,
            q_min=self.q_min,
            q_max=self.q_max,
            p_max=self.p_max,
            rom_limits=self._rom_pair(rom_key),
        )

    def _init_filters(self) -> None:
        for f in self.fingers_name:
            if f == "thumb":
                self._filters[f] = {
                    "cmc_fe": self._make_filter("cmc_fe"),
                    "cmc_aa": self._make_filter("cmc_aa"),
                    "mcp_fe": self._make_filter("mcp_thumb_fe"),
                    "ip_fe": self._make_filter("ip_fe"),
                }
            else:
                self._filters[f] = {
                    "mcp_fe": self._make_filter("mcp_fe"),
                    "mcp_aa": self._make_filter("mcp_aa"),
                    "pip_fe": self._make_filter("pip_fe"),
                    "dip_fe": self._make_filter("dip_fe"),
                }

    def _filter_joint_value(
        self, finger: str, key: str, joint_dict: dict | None, field: str, dt: float
    ) -> tuple[float | None, bool]:
        valid = bool(joint_dict and joint_dict.get("is_valid"))
        raw = joint_dict.get(field) if valid else None
        filtered = self._filters[finger][key].update(raw, dt=dt)
        return filtered, (filtered is not None)

    def process(self, angles_dict: dict | None, dt: float | None = None) -> dict | None:
        if angles_dict is None or not self.enabled:
            return angles_dict

        now = time.monotonic()
        if dt is None:
            if self._last_time is None:
                step_dt = self.default_dt
            else:
                step_dt = float(np.clip(now - self._last_time, 1e-3, 0.25))
        else:
            step_dt = float(np.clip(dt, 1e-3, 0.25))
        self._last_time = now

        out = copy.deepcopy(angles_dict)

        for f in self.fingers_name:
            f_joints = out.get(f)
            if not isinstance(f_joints, dict):
                continue

            if f == "thumb":
                specs = [
                    ("cmc", "cmc_fe", "flexion_extension"),
                    ("cmc", "cmc_aa", "abduction_adduction"),
                    ("mcp", "mcp_fe", "flexion_extension"),
                    ("ip", "ip_fe", "flexion_extension"),
                ]
            else:
                specs = [
                    ("mcp", "mcp_fe", "flexion_extension"),
                    ("mcp", "mcp_aa", "abduction_adduction"),
                    ("pip", "pip_fe", "flexion_extension"),
                    ("dip", "dip_fe", "flexion_extension"),
                ]

            for joint_name, filter_key, field in specs:
                j_dict = f_joints.get(joint_name)
                if j_dict is None:
                    j_dict = {}
                    f_joints[joint_name] = j_dict
                filtered, ok = self._filter_joint_value(
                    f, filter_key, j_dict, field, step_dt
                )
                if ok:
                    j_dict[field] = filtered
                    j_dict["is_valid"] = True

        return out

    def get_stats(self) -> dict[str, dict[str, dict[str, float]]]:
        """Return current AEKF state and adaptive Q/R values per finger/joint."""
        stats: dict[str, dict[str, dict[str, float]]] = {}
        for f, joints in self._filters.items():
            stats[f] = {}
            for key, flt in joints.items():
                if not flt.initialized:
                    continue
                stats[f][key] = {
                    "theta": float(flt.x[0, 0]),
                    "omega": float(flt.x[1, 0]),
                    "R": float(flt.R),
                    "Q_theta": float(flt.Q[0, 0]),
                    "Q_omega": float(flt.Q[1, 1]),
                    "d": float(flt.last_innovation),
                    "eps": float(flt.last_residual),
                }
        return stats
