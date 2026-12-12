from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from src.pipeline import HandProcessor, PipeLineOneFrame
from src.pipeline.hand_processor import landmarks_to_array

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = REPO_ROOT / "src/process/config/cfg.yaml"
FINGERS = ("index", "middle", "ring", "pinky")
FRAMES = ("proximal", "intermediate", "distal")
JOINTS = ("mcp", "pip", "dip")


@pytest.fixture
def valid_landmarks():
    """Synthetic (21, 3) hand with non-degenerate finger segments."""
    points = np.zeros((21, 3), dtype=np.float64)

    points[0] = [0.0, 0.0, 0.0]  # wrist

    points[1] = [-0.2, 0.1, 0.0]  # thumb
    points[2] = [-0.4, 0.2, 0.0]
    points[3] = [-0.5, 0.4, 0.1]
    points[4] = [-0.6, 0.5, 0.2]

    points[5] = [0.1, 0.2, 0.0]  # index
    points[6] = [0.1, 0.4, 0.0]
    points[7] = [0.2, 0.6, 0.1]
    points[8] = [0.3, 0.8, 0.2]

    points[9] = [0.0, 0.2, 0.0]  # middle
    points[10] = [0.0, 0.5, 0.0]
    points[11] = [0.1, 0.7, 0.1]
    points[12] = [0.2, 0.9, 0.2]

    points[13] = [-0.1, 0.2, 0.0]  # ring
    points[14] = [-0.1, 0.4, 0.0]
    points[15] = [-0.2, 0.6, 0.1]
    points[16] = [-0.3, 0.8, 0.2]

    points[17] = [-0.2, 0.15, 0.0]  # pinky
    points[18] = [-0.3, 0.35, 0.0]
    points[19] = [-0.4, 0.5, 0.1]
    points[20] = [-0.5, 0.65, 0.2]

    return points


@pytest.fixture
def unconfigured_cfg_path(tmp_path):
    """A config with missing calibration values, so calibration must be skipped."""
    cfg = OmegaConf.load(CFG_PATH)
    cfg.calibration.epsilon = None
    for finger in FINGERS:
        for joint in JOINTS:
            cfg.calibration.joint_thickness[finger][joint] = None

    cfg_path = tmp_path / "unconfigured.yaml"
    OmegaConf.save(cfg, cfg_path)
    return str(cfg_path)


def assert_rotation_matrix(matrix):
    assert matrix.shape == (3, 3)
    assert np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6)


def test_hand_processor_builds_root_and_local_frames(valid_landmarks):
    state = HandProcessor(hands_cfg_path=str(CFG_PATH)).process(valid_landmarks)

    assert set(state) == {
        "root",
        "local",
        "calibration_cor",
        "calibration_aor",
        "calibration_anthropometric",
        "occlusion_recovery",
        "angles_computation",
        "forward_kinematics",
    }

    assert np.asarray(state["root"]["origin"]).shape == (3,)
    assert_rotation_matrix(state["root"]["rotation_matrix"])

    assert set(state["local"]) == set(FINGERS)
    for finger in state["local"].values():
        assert set(finger["local_frames"]) == set(FRAMES)
        for frame in finger["local_frames"].values():
            assert frame["is_valid"]
            assert_rotation_matrix(frame["rotation_matrix"])


def test_calibration_is_skipped_when_values_are_missing(
    unconfigured_cfg_path, valid_landmarks
):
    processor = HandProcessor(hands_cfg_path=unconfigured_cfg_path)

    assert not processor.calibration.calibration_cor.is_configured
    assert not processor.calibration.calibration_aor.is_configured

    state = processor.process(valid_landmarks)

    assert state["calibration_cor"] is None
    assert state["calibration_aor"] is None


def test_center_of_rotation_uses_configured_thickness(valid_landmarks):
    state = HandProcessor(hands_cfg_path=str(CFG_PATH)).process(valid_landmarks)
    cfg = OmegaConf.load(CFG_PATH)

    calibrated = state["calibration_cor"]
    assert set(calibrated) == set(FINGERS)
    local = state["local"]

    valid_count = 0
    for finger in FINGERS:
        assert set(calibrated[finger]) == set(FRAMES)
        for frame_name, joint_name in zip(FRAMES, JOINTS):
            frame = calibrated[finger][frame_name]
            landmark = local[finger]["points"][joint_name]
            thickness = cfg.calibration.joint_thickness[finger][joint_name]
            y_axis = np.asarray(
                local[finger]["local_frames"][frame_name]["y_axis"], dtype=np.float64
            )

            if not frame["is_valid"]:
                assert frame["origin"] is None
                assert frame["offset_vector"] is None
                assert frame["sign"] is None
                continue

            valid_count += 1
            offset = np.asarray(frame["offset_vector"])
            assert offset.shape == (3,)
            assert np.asarray(frame["origin"]).shape == (3,)
            assert frame["sign"] in (-1.0, 1.0)
            assert np.linalg.norm(offset) == pytest.approx(thickness / 2.0)
            assert np.allclose(frame["origin"], landmark + offset)
            # Offset is applied along the local y-axis.
            assert np.allclose(offset, frame["sign"] * (thickness / 2.0) * y_axis)

    assert valid_count > 0


def test_axis_of_rotation_is_derived_from_cor_and_local_axes(valid_landmarks):
    state = HandProcessor(hands_cfg_path=str(CFG_PATH)).process(valid_landmarks)

    calibrated_aor = state["calibration_aor"]
    calibrated_cor = state["calibration_cor"]
    assert set(calibrated_aor) == set(FINGERS)

    valid_count = 0
    for finger in FINGERS:
        assert set(calibrated_aor[finger]) == set(JOINTS)
        for frame_name, joint_name in zip(FRAMES, JOINTS):
            joint_axes = calibrated_aor[finger][joint_name]
            cor_frame = calibrated_cor[finger][frame_name]
            local_frame = state["local"][finger]["local_frames"][frame_name]

            expected_dofs = (
                {"flexion_extension", "abduction_adduction"}
                if joint_name == "mcp"
                else {"flexion_extension"}
            )
            assert set(joint_axes) == expected_dofs

            axis_by_dof = {
                "flexion_extension": local_frame["x_axis"],
                "abduction_adduction": local_frame["y_axis"],
            }

            for dof_name, expected_axis in axis_by_dof.items():
                if dof_name not in joint_axes:
                    continue

                axis = joint_axes[dof_name]

                if not cor_frame["is_valid"]:
                    assert not axis["is_valid"]
                    continue

                assert axis["is_valid"]
                valid_count += 1

                origin = np.asarray(axis["origin"])
                direction = np.asarray(axis["direction"])
                points = np.asarray(axis["axis_points"])
                lambdas = np.asarray(axis["lambda_values"])

                assert origin.shape == direction.shape == (3,)
                assert points.shape == (3, 3)
                assert np.allclose(lambdas, [-1.0, 0.0, 1.0])
                assert np.isclose(np.linalg.norm(direction), 1.0)
                assert np.allclose(origin, cor_frame["origin"])

                expected = np.asarray(expected_axis, dtype=np.float64)
                assert np.allclose(direction, expected / np.linalg.norm(expected))
                assert np.allclose(points, origin + lambdas[:, None] * direction)

    assert valid_count > 0


@pytest.mark.parametrize(
    "landmarks",
    [
        None,
        [],
        np.zeros((1, 3)),
        np.zeros((20, 3)),
        np.full((21, 3), np.nan),
        np.full((21, 3), np.inf),
    ],
)
def test_hand_processor_returns_none_without_usable_landmarks(landmarks):
    processor = HandProcessor(hands_cfg_path=str(CFG_PATH))
    assert processor.process(landmarks) is None


@pytest.mark.parametrize(
    "landmarks",
    [np.zeros((20, 3)), np.full((21, 3), np.nan), np.full((21, 3), np.inf)],
)
def test_landmarks_to_array_rejects_malformed_landmarks(landmarks):
    with pytest.raises(ValueError):
        landmarks_to_array(landmarks)


def test_landmarks_to_array_accepts_objects_with_xy_z():
    class Landmark:
        def __init__(self, point):
            self.x, self.y, self.z = point

    points = np.arange(63, dtype=np.float64).reshape(21, 3)
    landmarks = [Landmark(point) for point in points]

    assert np.array_equal(landmarks_to_array(landmarks), points)


def test_one_frame_pipeline_accepts_array_and_npy_path(tmp_path, valid_landmarks):
    pipeline = PipeLineOneFrame(hands_cfg_path=str(CFG_PATH))

    state_from_array = pipeline.run(valid_landmarks)

    landmark_path = tmp_path / "landmarks.npy"
    np.save(landmark_path, valid_landmarks)
    state_from_file = pipeline.run(landmark_path)

    for state in (state_from_array, state_from_file):
        assert set(state) == {
            "root",
            "local",
            "calibration_cor",
            "calibration_aor",
            "calibration_anthropometric",
            "occlusion_recovery",
            "angles_computation",
            "forward_kinematics",
        }
        assert state["root"] is not None
        assert state["calibration_cor"] is not None
        assert state["calibration_aor"] is not None
