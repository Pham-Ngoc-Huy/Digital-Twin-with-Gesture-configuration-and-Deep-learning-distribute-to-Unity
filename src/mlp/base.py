from abc import ABC, abstractmethod

import torch

from src.utils import CfgParse


class MLPConstructors(ABC):
    def __init__(self, mlp_cfg_path: str):
        self.mlp_cfg_path = mlp_cfg_path
        self.mlp_cfg = CfgParse(path=mlp_cfg_path).process()

    def _get_device(self) -> torch.device:
        preferred = self.mlp_cfg.get("device", "auto")

        if preferred != "auto":
            return torch.device(preferred)

        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    @abstractmethod
    def run(self):
        pass
