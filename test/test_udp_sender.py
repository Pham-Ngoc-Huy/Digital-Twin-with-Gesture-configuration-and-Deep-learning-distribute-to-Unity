import json
import math
import socket
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from src.utils import HandUDPSender

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = REPO_ROOT / "src/process/config/cfg.yaml"


@pytest.fixture
def sample_angles():
    return {
        "thumb": {
            "cmc": {
                "flexion_extension": 12.3456,
                "abduction_adduction": -4.5678,
                "is_valid": True,
            },
            "mcp": {"flexion_extension": 20.1, "is_valid": True},
            "ip": {"flexion_extension": 15.9999, "is_valid": True},
        },
        "index": {
            "mcp": {
                "flexion_extension": 30.0,
                "abduction_adduction": 2.5,
                "is_valid": True,
            },
            "pip": {"flexion_extension": 45.0, "is_valid": True},
            "dip": {"flexion_extension": 30.0, "is_valid": True},
        },
        "middle": {
            "mcp": {
                "flexion_extension": float("nan"),
                "abduction_adduction": float("inf"),
                "is_valid": True,
            },
            "pip": {"flexion_extension": None, "is_valid": False},
            "dip": {"flexion_extension": 10.0, "is_valid": True},
        },
        "ring": None,
        "pinky": {
            "mcp": {
                "flexion_extension": 5.0,
                "abduction_adduction": -1.0,
                "is_valid": True,
            },
            "pip": {"flexion_extension": 15.0, "is_valid": True},
            "dip": {"flexion_extension": 10.0, "is_valid": True},
        },
    }


def test_udp_sender_reads_cfg_and_closes_via_context_manager():
    cfg = OmegaConf.load(CFG_PATH)
    with HandUDPSender(hands_cfg_path=str(CFG_PATH)) as sender:
        assert sender.host == cfg.assets.host
        assert sender.port == cfg.assets.port
        assert sender.addr == (cfg.assets.host, cfg.assets.port)
        assert sender.sock.fileno() != -1

    assert sender.sock.fileno() == -1


def test_udp_sender_format_payload_includes_all_fingers_and_sanitizes(sample_angles):
    with HandUDPSender(hands_cfg_path=str(CFG_PATH)) as sender:
        payload = sender.format_payload(sample_angles)

    assert isinstance(payload["ts"], float)
    fingers = payload["fingers"]
    assert set(fingers) == {"thumb", "index", "middle", "pinky"}

    cfg = OmegaConf.load(CFG_PATH)
    assert fingers["thumb"] == {
        "cmc_fe": 12.346,
        "cmc_aa": -4.568,
        "mcp_fe": 20.1,
        "ip_fe": 16.0,
        "pronation_deg": float(cfg.angles_computation.thumb_pronation_deg),
        "valid": True,
    }
    assert fingers["index"] == {
        "mcp_fe": 30.0,
        "mcp_aa": 2.5,
        "pip_fe": 45.0,
        "dip_fe": 30.0,
        "valid": True,
    }
    assert fingers["middle"] == {
        "mcp_fe": 0.0,
        "mcp_aa": 0.0,
        "pip_fe": 0.0,
        "dip_fe": 10.0,
        "valid": False,
    }
    assert fingers["pinky"]["valid"] is True

    # Ensure strictly finite JSON values
    encoded = json.dumps(payload, allow_nan=False)
    assert math.isfinite(json.loads(encoded)["fingers"]["middle"]["mcp_fe"])


@pytest.mark.parametrize("empty_input", [None, {}])
def test_udp_sender_handles_empty_payload(empty_input):
    with HandUDPSender(hands_cfg_path=str(CFG_PATH)) as sender:
        payload = sender.format_payload(empty_input)
    assert payload["fingers"] == {}


def test_udp_sender_loopback_send_and_process(tmp_path, sample_angles):
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(1.0)
    host, port = receiver.getsockname()

    try:
        cfg = OmegaConf.load(CFG_PATH)
        cfg.assets.host = host
        cfg.assets.port = port
        cfg_path = tmp_path / "udp_test.yaml"
        OmegaConf.save(cfg, cfg_path)

        with HandUDPSender(hands_cfg_path=str(cfg_path)) as sender:
            sender.send(None)
            sender.send({})
            sender.send(sample_angles)
            data1, _ = receiver.recvfrom(65535)

            sender.process(sample_angles)
            data2, _ = receiver.recvfrom(65535)

        for raw in (data1, data2):
            decoded = json.loads(raw.decode("utf-8"))
            assert set(decoded["fingers"]) == {"thumb", "index", "middle", "pinky"}
            assert decoded["fingers"]["thumb"]["cmc_fe"] == 12.346
            assert decoded["fingers"]["index"]["pip_fe"] == 45.0

        # Ensure send(None) / send({}) did not emit extra packets
        with pytest.raises(socket.timeout):
            receiver.recvfrom(65535)
    finally:
        receiver.close()
