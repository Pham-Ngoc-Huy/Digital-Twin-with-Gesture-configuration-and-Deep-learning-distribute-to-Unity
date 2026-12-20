from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from src.pipeline.fmt import print_hand_kinematics
from src.process import (
    AnthropometricModel,
    FunctionalConstraints,
    GeometricalConstraints,
    OcclusionRecovery,
    VirtualLocalFrame,
    VirtualRootFrame,
)
from src.utils import (
    CfgParse,
    CrossProduct,
    EuclideanDistance,
    Normalize,
    Projection,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = REPO_ROOT / "src/process/config/cfg.yaml"
LONG_FINGERS = ("index", "middle", "ring", "pinky")
ALL_FINGERS = ("thumb", *LONG_FINGERS)


# --- src/utils math & config helpers ---


def test_cross_product_and_validation():
    assert np.allclose(CrossProduct([1, 0, 0], [0, 1, 0]).process(), [0, 0, 1])
    with pytest.raises(ValueError):
        CrossProduct([1, 0], [0, 1, 0]).process()


def test_euclidean_distance_and_validation():
    assert EuclideanDistance(
        np.array([0.0, 0.0, 0.0]), np.array([3.0, 4.0, 0.0])
    ).process() == pytest.approx(5.0)
    with pytest.raises(ValueError):
        EuclideanDistance(np.array([0.0, 0.0]), np.array([1.0, 0.0, 0.0])).process()
    with pytest.raises(ValueError):
        EuclideanDistance(
            np.array([np.nan, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
        ).process()


def test_normalize_and_validation():
    unit = Normalize([3.0, 4.0, 0.0]).process()
    assert np.allclose(unit, [0.6, 0.8, 0.0])
    assert np.isclose(np.linalg.norm(unit), 1.0)
    with pytest.raises(ValueError):
        Normalize([0.0, 0.0, 0.0]).process()
    with pytest.raises(ValueError):
        Normalize([1.0, np.inf, 0.0]).process()
    with pytest.raises(ValueError):
        Normalize([1.0, 2.0]).process()


def test_projection_gram_schmidt_and_validation():
    ortho = Projection([1.0, 0.0, 0.0], [2.0, 3.0, 0.0]).process()
    assert np.allclose(ortho, [0.0, 1.0, 0.0])
    with pytest.raises(ValueError):
        Projection([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).process()
    with pytest.raises(ValueError):
        Projection([1.0, 0.0, 0.0], [2.0, 0.0, 0.0]).process()
    with pytest.raises(ValueError):
        Projection([1.0, 0.0], [1.0, 0.0, 0.0]).process()


def test_cfg_parse_override():
    parsed = CfgParse(path=str(CFG_PATH), assets={"port": 6000}).process()
    assert parsed["assets"]["port"] == 6000
    assert parsed["assets"]["host"] == "127.0.0.1"


# --- AnthropometricModel ---


def _make_anthro_frame(distal_len: float):
    cor = {}
    local = {}
    for f in ALL_FINGERS:
        if f == "thumb":
            cor[f] = {
                "metacarpal": {"origin": np.array([0.0, 0.0, 0.0])},
                "proximal": {"origin": np.array([0.0, 0.0, 0.04])},
                "distal": {"origin": np.array([0.0, 0.0, 0.07])},
            }
            local[f] = {"points": {"tip": np.array([0.0, 0.0, 0.09])}}
        else:
            cor[f] = {
                "proximal": {"origin": np.array([0.0, 0.0, 0.0])},
                "intermediate": {"origin": np.array([0.0, 0.0, 0.04])},
                "distal": {"origin": np.array([0.0, 0.0, 0.06])},
            }
            local[f] = {"points": {"tip": np.array([0.0, 0.0, 0.06 + distal_len])}}
    return {"calibration_cor": cor, "local": local}


def test_anthropometric_model_estimates_lengths_and_caps_distal(tmp_path):
    cfg = OmegaConf.load(CFG_PATH)
    cfg.calibration.cluster_1d.no_frames = 5
    cfg_path = tmp_path / "anthro.yaml"
    OmegaConf.save(cfg, cfg_path)

    model = AnthropometricModel(hands_cfg_path=str(cfg_path))
    # intermediate = 0.02, distal = 0.025 (> 0.85 * 0.02 = 0.017) -> capped to 0.016
    frames = [_make_anthro_frame(distal_len=0.025) for _ in range(5)]

    res = model.process(frames)
    assert res["is_calibrated"] is True
    assert res["anthropometric_parameters"]["index"]["proximal"] == pytest.approx(0.04)
    assert res["anthropometric_parameters"]["index"]["intermediate"] == pytest.approx(
        0.02
    )
    assert res["anthropometric_parameters"]["index"]["distal"] == pytest.approx(0.016)
    assert res["anthropometric_parameters"]["thumb"]["metacarpal"] == pytest.approx(
        0.04
    )

    # Calling process again returns cached calibration
    cached = model.process([])
    assert cached["is_calibrated"] is True
    assert cached["anthropometric_parameters"] == res["anthropometric_parameters"]


def test_anthropometric_model_rejects_insufficient_or_ambiguous_data(tmp_path):
    cfg = OmegaConf.load(CFG_PATH)
    cfg.calibration.cluster_1d.no_frames = 4
    cfg.calibration.cluster_1d.cluster_tolerance = 0.005
    cfg_path = tmp_path / "anthro_fail.yaml"
    OmegaConf.save(cfg, cfg_path)

    model = AnthropometricModel(hands_cfg_path=str(cfg_path))
    res_short = model.process([_make_anthro_frame(0.015)] * 2)
    assert res_short["is_calibrated"] is False
    assert "insufficient frames" in res_short["reason"]

    # Equal-sized bimodal clusters -> ambiguous clustering
    res_ambig = model.process(
        [_make_anthro_frame(0.010)] * 2 + [_make_anthro_frame(0.030)] * 2
    )
    assert res_ambig["is_calibrated"] is False
    assert "ambiguous clustering" in res_ambig["reason"]


# --- GeometricalConstraints & OcclusionRecovery ---


def test_geometrical_constraints_and_occlusion_recovery_tip_and_pip():
    geo = GeometricalConstraints(hands_cfg_path=str(CFG_PATH))
    func = FunctionalConstraints(hands_cfg_path=str(CFG_PATH))
    rec = OcclusionRecovery(
        hands_cfg_path=str(CFG_PATH),
        geo_constraints=geo,
        func_constraints=func,
    )

    # Polar projection 90 deg about +X rotates +Z toward -Y
    pt = geo.project_polar_3d(
        origin=np.zeros(3),
        dir_vec=np.array([0.0, 0.0, 1.0]),
        normal=np.array([1.0, 0.0, 0.0]),
        rho=0.02,
        theta_deg=90.0,
    )
    assert np.allclose(pt, [0.0, -0.02, 0.0], atol=1e-6)

    mcp = np.array([0.0, 0.0, 0.0])
    pip = np.array([0.0, 0.0, 0.04])
    dip = np.array([0.0, -0.02, 0.04])  # 90 deg flexion
    bad_tip = np.array([0.0, -0.02, 0.20])  # clearly invalid distal length

    anthro = {
        "index": {"proximal": 0.04, "intermediate": 0.02, "distal": 0.015},
        "thumb": {"metacarpal": 0.04, "proximal": 0.03, "distal": 0.02},
    }
    local_state = {
        "index": {
            "points": {"tip": bad_tip},
            "local_frames": {
                "proximal": {"is_valid": True, "x_axis": np.array([1.0, 0.0, 0.0])}
            },
        },
        "thumb": {
            "points": {"tip": np.array([0.0, 0.0, 0.15])},  # invalid distal length
            "local_frames": {},
        },
    }
    cor_state = {
        "index": {
            "proximal": {"is_valid": True, "origin": mcp},
            "intermediate": {"is_valid": True, "origin": pip},
            "distal": {"is_valid": True, "origin": dip},
        },
        "thumb": {
            "metacarpal": {"is_valid": True, "origin": np.array([0.0, 0.0, 0.0])},
            "proximal": {"is_valid": True, "origin": np.array([0.0, 0.0, 0.04])},
            "distal": {"is_valid": True, "origin": np.array([0.0, 0.0, 0.07])},
        },
    }

    # Case 1: TIP occluded (Figure 5d)
    rec_local, rec_cor, report = rec.process(local_state, cor_state, anthro)
    assert report["index"]["recovered"] == ["tip(5d)"]
    assert report["index"]["is_occluded"] is True
    assert np.linalg.norm(rec_local["index"]["points"]["tip"] - dip) == pytest.approx(
        0.015, abs=1e-6
    )
    assert report["thumb"]["recovered"] == []
    assert report["thumb"]["is_occluded"] is True

    # Case 2: PIP occluded (Figure 5c)
    good_tip = dip + np.array([0.0, -0.015, 0.0])
    local_state["index"]["points"]["tip"] = good_tip
    cor_state["index"]["intermediate"]["origin"] = np.array([0.0, 0.5, 0.5])
    _, rec_cor_pip, report_pip = rec.process(local_state, cor_state, anthro)
    assert report_pip["index"]["recovered"] == ["pip(5c)"]
    assert np.linalg.norm(
        rec_cor_pip["index"]["intermediate"]["origin"] - dip
    ) == pytest.approx(0.02, abs=1e-6)


# --- fmt/hand_kinematics regression test ---


def test_print_hand_kinematics_populates_segment_vectors(capsys):
    data = np.load(
        REPO_ROOT / "src/data/landmarks/T01-open-palm.npy", allow_pickle=True
    ).item()["Left"]
    pts = np.vstack(
        [
            np.asarray(data["wrist"]).reshape(1, 3),
            *[np.asarray(data[k]) for k in ALL_FINGERS],
        ]
    )
    root = VirtualRootFrame(str(CFG_PATH)).process(pts)
    local = VirtualLocalFrame(str(CFG_PATH)).process(pts, root)

    print_hand_kinematics(local, precision=4)
    out = capsys.readouterr().out
    assert "=== Points-and-Geometry-Vectors ===" in out
    assert out.count("| True  |") >= 15
