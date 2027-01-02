"""Reproducible ablation benchmark: Raw vs. FIR-3 vs. AEKF on joint-angle trajectories.

Uses the repository's actual `ExtendKalmanFilter` and `cfg.yaml` parameters.
Generates:
  - experiments/fir_vs_aekf_metrics.json
  - experiments/fir_vs_aekf_comparison.png
"""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from src.utils.kalman_filter import ExtendKalmanFilter  # noqa: E402

CFG_PATH = ROOT / "src" / "process" / "config" / "cfg.yaml"
OUT_DIR = ROOT / "experiments"

DT = 1.0 / 30.0
ROM_MIN, ROM_MAX = 0.0, 90.0


def run_fir3(measurements: list[float | None]) -> np.ndarray:
    """Exact 3-frame moving average matching FunctionalConstraints._clip_and_smooth."""
    buf: deque[float] = deque(maxlen=3)
    out = np.zeros(len(measurements), dtype=np.float64)
    last_val = 0.0
    for i, z in enumerate(measurements):
        if z is not None and np.isfinite(z):
            buf.append(float(np.clip(z, ROM_MIN, ROM_MAX)))
            last_val = float(np.mean(buf))
        elif len(buf) > 0:
            # No prediction model: hold last FIR-3 output during occlusion
            last_val = float(np.mean(buf))
        out[i] = last_val
    return out


def run_aekf(
    measurements: list[float | None], kf_cfg: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run repository AEKF with parameters loaded from cfg.yaml."""
    flt = ExtendKalmanFilter(
        dt=DT,
        q_angle=float(kf_cfg["q_angle"]),
        q_vel=float(kf_cfg["q_vel"]),
        r_init=float(kf_cfg["r_init"]),
        alpha=float(kf_cfg["alpha"]),
        r_min=float(kf_cfg["r_min"]),
        r_max=float(kf_cfg["r_max"]),
        q_min=float(kf_cfg["q_min"]),
        q_max=float(kf_cfg["q_max"]),
        p_max=float(kf_cfg["p_max"]),
        rom_limits=(ROM_MIN, ROM_MAX),
    )
    out = np.zeros(len(measurements), dtype=np.float64)
    r_hist = np.zeros(len(measurements), dtype=np.float64)
    qt_hist = np.zeros(len(measurements), dtype=np.float64)
    qw_hist = np.zeros(len(measurements), dtype=np.float64)

    last_valid = 0.0
    for i, z in enumerate(measurements):
        est = flt.update(z, dt=DT)
        if est is not None:
            last_valid = est
        out[i] = last_valid
        r_hist[i] = flt.R
        qt_hist[i] = flt.Q[0, 0]
        qw_hist[i] = flt.Q[1, 1]
    return out, r_hist, qt_hist, qw_hist


def compute_metrics(
    truth: np.ndarray,
    est: np.ndarray,
    start_idx: int = 10,
    dt: float = DT,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    t_seg = truth[start_idx:]
    e_seg = est[start_idx:]
    if mask is not None:
        m_seg = mask[start_idx:]
        rmse = float(np.sqrt(np.mean((e_seg[m_seg] - t_seg[m_seg]) ** 2)))
    else:
        rmse = float(np.sqrt(np.mean((e_seg - t_seg) ** 2)))

    # Angular jerk RMS (deg / s^3) on the full post-warmup sequence
    vel = np.diff(e_seg) / dt
    acc = np.diff(vel) / dt
    jerk = np.diff(acc) / dt
    jerk_rms = float(np.sqrt(np.mean(jerk**2))) if len(jerk) > 0 else 0.0

    # Estimate phase lag via cross-correlation (in frames and ms)
    t_c = t_seg - np.mean(t_seg)
    e_c = e_seg - np.mean(e_seg)
    if np.std(t_c) > 1e-6 and np.std(e_c) > 1e-6:
        lags = np.arange(-10, 11)
        corrs = [
            float(
                np.dot(
                    t_c[max(0, -lg) : len(t_c) - max(0, lg)],
                    e_c[max(0, lg) : len(e_c) - max(0, -lg)],
                )
            )
            for lg in lags
        ]
        best_lag = int(lags[int(np.argmax(corrs))])
        lag_ms = round(best_lag * dt * 1000.0, 1)
    else:
        lag_ms = 0.0

    return {
        "rmse_deg": round(rmse, 3),
        "jitter_std_deg": round(float(np.std(e_seg - t_seg)), 3),
        "jerk_rms": round(jerk_rms, 1),
        "lag_ms": lag_ms,
    }


def main() -> None:
    rng = np.random.default_rng(2027)
    cfg = OmegaConf.load(CFG_PATH)
    kf_cfg = dict(cfg.kalman_filter)

    n = 150
    t = np.arange(n) * DT

    # Scenario 1: Stationary Hold (45 deg) with MediaPipe jitter (sigma = 3.5 deg)
    s1_true = np.full(n, 45.0)
    s1_raw_arr = np.clip(s1_true + rng.normal(0.0, 3.5, n), ROM_MIN, ROM_MAX)
    s1_meas: list[float | None] = [float(x) for x in s1_raw_arr]

    # Scenario 2: Fast Flexion/Extension Sweep (0 -> 80 -> 0 deg) with noise
    s2_true = 40.0 + 38.0 * np.sin(2.0 * np.pi * 0.45 * t - np.pi / 2.0)
    s2_raw_arr = np.clip(s2_true + rng.normal(0.0, 2.5, n), ROM_MIN, ROM_MAX)
    s2_meas: list[float | None] = [float(x) for x in s2_raw_arr]

    # Scenario 3: Hold + Transient Outlier Spikes (simulating MediaPipe depth glitch)
    s3_true = np.full(n, 35.0)
    s3_raw_arr = s3_true + rng.normal(0.0, 2.0, n)
    for spike_idx, mag in [(45, 28.0), (80, -22.0), (115, 25.0)]:
        s3_raw_arr[spike_idx] += mag
    s3_raw_arr = np.clip(s3_raw_arr, ROM_MIN, ROM_MAX)
    s3_meas: list[float | None] = [float(x) for x in s3_raw_arr]

    # Scenario 4: Moving Flexion with 10-frame Occlusion Dropout (frames 65..74)
    s4_true = np.clip(
        10.0 + 65.0 * (0.5 - 0.5 * np.cos(2.0 * np.pi * t / (n * DT))), ROM_MIN, ROM_MAX
    )
    s4_raw_arr = np.clip(s4_true + rng.normal(0.0, 2.5, n), ROM_MIN, ROM_MAX)
    s4_meas: list[float | None] = [float(x) for x in s4_raw_arr]
    occ_mask = np.zeros(n, dtype=bool)
    for idx in range(65, 75):
        s4_meas[idx] = None
        occ_mask[idx] = True

    scenarios = [
        (
            "stationary_hold",
            "Stationary Hold (45°, σ=3.5°)",
            s1_true,
            s1_raw_arr,
            s1_meas,
            None,
        ),
        (
            "fast_sweep",
            "Fast Flexion/Extension Sweep (0.45 Hz)",
            s2_true,
            s2_raw_arr,
            s2_meas,
            None,
        ),
        (
            "spike_rejection",
            "Hold + Transient Spikes",
            s3_true,
            s3_raw_arr,
            s3_meas,
            None,
        ),
        (
            "occlusion_dropout",
            "Flexion + 10-Frame Occlusion",
            s4_true,
            s4_raw_arr,
            s4_meas,
            occ_mask,
        ),
    ]

    results: dict = {
        "config": {
            k: float(v) if isinstance(v, (int, float)) else v for k, v in kf_cfg.items()
        },
        "dt_s": round(DT, 4),
        "scenarios": {},
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    fig.suptitle(
        "Raw vs. FIR-3 vs. Adaptive EKF (30 FPS, cfg.yaml parameters)",
        fontsize=13,
        fontweight="bold",
    )

    for ax, (key, title, truth, raw_arr, meas, mask) in zip(axes.flat, scenarios):
        fir_out = run_fir3(meas)
        aekf_out, r_hist, qt_hist, _ = run_aekf(meas, kf_cfg)

        raw_m = compute_metrics(
            truth, raw_arr, mask=mask if key != "occlusion_dropout" else None
        )
        fir_m = compute_metrics(
            truth, fir_out, mask=mask if key == "occlusion_dropout" else None
        )
        aekf_m = compute_metrics(
            truth, aekf_out, mask=mask if key == "occlusion_dropout" else None
        )

        # Also record full-sequence RMSE for occlusion scenario
        if key == "occlusion_dropout":
            fir_full = compute_metrics(truth, fir_out)
            aekf_full = compute_metrics(truth, aekf_out)
            fir_m["full_rmse_deg"] = fir_full["rmse_deg"]
            aekf_m["full_rmse_deg"] = aekf_full["rmse_deg"]

        results["scenarios"][key] = {
            "title": title,
            "raw": raw_m,
            "fir3": fir_m,
            "aekf": aekf_m,
            "aekf_r_range": [
                round(float(r_hist[10:].min()), 2),
                round(float(r_hist[10:].max()), 2),
            ],
            "aekf_q_theta_range": [
                round(float(qt_hist[10:].min()), 3),
                round(float(qt_hist[10:].max()), 3),
            ],
        }

        ax.plot(
            t,
            truth,
            color="#22c55e",
            linestyle="--",
            linewidth=1.6,
            label="Ground Truth",
        )
        if key == "occlusion_dropout":
            valid_idx = ~mask
            ax.scatter(
                t[valid_idx],
                raw_arr[valid_idx],
                s=10,
                color="#94a3b8",
                alpha=0.55,
                label="Raw (noisy)",
            )
            ax.axvspan(
                t[65], t[74], color="#ef4444", alpha=0.12, label="Occlusion (10f)"
            )
        else:
            ax.plot(
                t,
                raw_arr,
                color="#94a3b8",
                linewidth=0.9,
                alpha=0.65,
                label="Raw (noisy)",
            )
        ax.plot(t, fir_out, color="#f59e0b", linewidth=1.6, label="FIR-3 (MA-3)")
        ax.plot(t, aekf_out, color="#2563eb", linewidth=1.9, label="AEKF (repo)")

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Joint Angle (deg)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, loc="best")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = OUT_DIR / "fir_vs_aekf_comparison.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    metrics_path = OUT_DIR / "fir_vs_aekf_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nSaved: {fig_path}")
    print(f"Saved: {metrics_path}")


if __name__ == "__main__":
    main()
