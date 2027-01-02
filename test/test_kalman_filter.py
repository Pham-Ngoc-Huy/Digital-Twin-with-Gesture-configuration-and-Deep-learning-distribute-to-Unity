import math

import numpy as np
from omegaconf import OmegaConf

from src.utils import ExtendKalmanFilter, HandAngleAEKF, KalmanFilter

CFG_PATH = "src/process/config/cfg.yaml"


def _make_aekf(**overrides) -> ExtendKalmanFilter:
    kf_cfg = OmegaConf.load(CFG_PATH).kalman_filter
    params = {
        "dt": float(kf_cfg.dt),
        "q_angle": float(kf_cfg.q_angle),
        "q_vel": float(kf_cfg.q_vel),
        "r_init": float(kf_cfg.r_init),
        "alpha": float(kf_cfg.alpha),
        "r_min": float(kf_cfg.r_min),
        "r_max": float(kf_cfg.r_max),
        "q_min": float(kf_cfg.q_min),
        "q_max": float(kf_cfg.q_max),
        "p_max": float(kf_cfg.p_max),
    }
    params.update(overrides)
    return ExtendKalmanFilter(**params)


def test_kalman_filter_1d_basic_and_occlusion():
    kf = KalmanFilter(q=1.0, r=4.0)
    assert kf.update(None) is None
    assert kf.update(30.0) == 30.0

    out = kf.update(36.0)
    assert 30.0 < out < 36.0

    # Occlusion holds last estimate
    occ = kf.update(None)
    assert math.isclose(occ, out)


def test_aekf_reduces_stationary_jitter():
    rng = np.random.default_rng(42)
    true_angle = 45.0
    noisy = true_angle + rng.normal(0.0, 4.0, size=120)

    aekf = _make_aekf(rom_limits=(0.0, 90.0))
    filtered = np.array([aekf.update(float(z)) for z in noisy])

    raw_std = float(np.std(noisy[20:]))
    filt_std = float(np.std(filtered[20:]))
    assert filt_std < raw_std * 0.7
    assert aekf.R >= aekf.r_min
    assert aekf.R <= aekf.r_max


def test_aekf_handles_occlusion_predict_only():
    aekf = _make_aekf(rom_limits=(0.0, 90.0))
    for ang in [10.0, 15.0, 20.0, 25.0]:
        aekf.update(ang)

    before = float(aekf.x[0, 0])
    pred = aekf.update(None)
    assert pred is not None
    assert pred >= before  # constant-velocity extrapolates upward
    assert 0.0 <= pred <= 90.0
    assert np.all(np.isfinite(aekf.P))


def test_aekf_adapts_r_and_q_safely():
    aekf = _make_aekf(r_init=4.0, r_min=0.5, r_max=50.0)
    aekf.update(20.0)
    # Large sudden jump (innovation spike)
    for z in [50.0, 52.0, 51.0, 49.0, 50.0]:
        out = aekf.update(z)
        assert math.isfinite(out)
        assert aekf.r_min <= aekf.R <= aekf.r_max
        assert np.all(np.diag(aekf.P) >= 0.0)
        assert np.allclose(aekf.P, aekf.P.T, atol=1e-9)


def test_hand_angle_aekf_wrapper_and_disabled_flag(tmp_path):
    sample = {
        "thumb": {
            "cmc": {
                "flexion_extension": 15.0,
                "abduction_adduction": 5.0,
                "is_valid": True,
            },
            "mcp": {"flexion_extension": 20.0, "is_valid": True},
            "ip": {"flexion_extension": 10.0, "is_valid": True},
        },
        "index": {
            "mcp": {
                "flexion_extension": 40.0,
                "abduction_adduction": 2.0,
                "is_valid": True,
            },
            "pip": {"flexion_extension": 55.0, "is_valid": True},
            "dip": {"flexion_extension": 35.0, "is_valid": True},
        },
        "middle": None,
        "ring": None,
        "pinky": None,
    }

    aekf = HandAngleAEKF(hands_cfg_path=CFG_PATH)
    out1 = aekf.process(sample, dt=1.0 / 30.0)
    assert math.isclose(out1["index"]["mcp"]["flexion_extension"], 40.0)

    sample2 = {
        **sample,
        "index": {
            "mcp": {
                "flexion_extension": 50.0,
                "abduction_adduction": 2.0,
                "is_valid": True,
            },
            "pip": {"flexion_extension": None, "is_valid": False},  # occluded PIP
            "dip": {"flexion_extension": 35.0, "is_valid": True},
        },
    }
    out2 = aekf.process(sample2, dt=1.0 / 30.0)
    assert 40.0 < out2["index"]["mcp"]["flexion_extension"] < 50.0
    assert out2["index"]["pip"]["is_valid"] is True
    assert math.isfinite(out2["index"]["pip"]["flexion_extension"])

    # Verify enabled: false returns input unchanged
    cfg = OmegaConf.load(CFG_PATH)
    cfg.kalman_filter.enabled = False
    off_cfg = tmp_path / "cfg_off.yaml"
    OmegaConf.save(cfg, off_cfg)
    aekf_off = HandAngleAEKF(hands_cfg_path=str(off_cfg))
    assert aekf_off.process(sample) is sample
