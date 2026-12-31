import json
import math
import socket
import time

from .cfg_parse import CfgParse
from .utils_base import Utils


class HandUDPSender(Utils):
    def __init__(self, hands_cfg_path: str):
        self.config_path = CfgParse(path=hands_cfg_path).process()
        self.host = self.config_path["assets"]["host"]
        self.port = self.config_path["assets"]["port"]
        self.addr = (self.host, self.port)
        self.thumb_pronation_deg = float(
            (self.config_path.get("angles_computation") or {}).get(
                "thumb_pronation_deg", 45.0
            )
        )
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def _safe_float(self, val) -> float:
        if val is None:
            return 0.0
        fval = float(val)
        return round(fval, 3) if math.isfinite(fval) else 0.0

    def format_payload(self, final_angles: dict) -> dict:
        payload = {
            "ts": round(time.time(), 4),
            "fingers": {},
        }

        for finger, joints in (final_angles or {}).items():
            if not isinstance(joints, dict):
                continue

            if finger == "thumb":
                cmc = joints.get("cmc") or {}
                mcp = joints.get("mcp") or {}
                ip = joints.get("ip") or {}
                payload["fingers"]["thumb"] = {
                    "cmc_fe": self._safe_float(cmc.get("flexion_extension")),
                    "cmc_aa": self._safe_float(cmc.get("abduction_adduction")),
                    "mcp_fe": self._safe_float(mcp.get("flexion_extension")),
                    "ip_fe": self._safe_float(ip.get("flexion_extension")),
                    "pronation_deg": self._safe_float(self.thumb_pronation_deg),
                    "valid": bool(
                        cmc.get("is_valid")
                        and mcp.get("is_valid")
                        and ip.get("is_valid")
                    ),
                }
            else:
                mcp = joints.get("mcp") or {}
                pip = joints.get("pip") or {}
                dip = joints.get("dip") or {}
                payload["fingers"][finger] = {
                    "mcp_fe": self._safe_float(mcp.get("flexion_extension")),
                    "mcp_aa": self._safe_float(mcp.get("abduction_adduction")),
                    "pip_fe": self._safe_float(pip.get("flexion_extension")),
                    "dip_fe": self._safe_float(dip.get("flexion_extension")),
                    "valid": bool(
                        mcp.get("is_valid")
                        and pip.get("is_valid")
                        and dip.get("is_valid")
                    ),
                }

        return payload

    def send(self, final_angles: dict | None) -> None:
        if not final_angles:
            return
        try:
            payload = self.format_payload(final_angles)
            data = json.dumps(payload).encode("utf-8")
            self.sock.sendto(data, self.addr)
        except Exception:
            pass

    def process(self, final_angles: dict | None = None) -> None:
        self.send(final_angles)

    def close(self) -> None:
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
