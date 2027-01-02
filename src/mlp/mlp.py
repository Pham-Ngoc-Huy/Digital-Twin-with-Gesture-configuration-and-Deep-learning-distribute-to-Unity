import torch
import torch.nn as nn
import torch.nn.functional as f

from .base import MLPConstructors

MLP_CONFIG = "src/mlp/config/cfg.yml"


class PhysicsInformedResidual(MLPConstructors):
    def __init__(self, mlp_cfg_path: str = MLP_CONFIG):
        super().__init__(mlp_cfg_path=mlp_cfg_path)
        self.device = self._get_device()

        m_cfg = self.mlp_cfg.get("model")
        self.loss_w = self.mlp_cfg.get("loss_weights")
        self.model = self._build_sequential(
            in_dim=m_cfg.get("in_dim"),
            hidden_dim=m_cfg.get("hidden_dim"),
            out_dim=m_cfg.get("out_dim"),
        ).to(self.device)

    def _build_sequential(
        self, in_dim: int, hidden_dim: int, out_dim: int
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_features=in_dim, out_features=hidden_dim),
            nn.SiLU(),  # sigmoid linear unit (x * (1/ 1 + e^-x))
            nn.Linear(in_features=hidden_dim, out_features=hidden_dim),
            nn.SiLU(),
            nn.Linear(in_features=hidden_dim, out_features=out_dim),
        )

    def forward(
        self, features: torch.Tensor, base_angles: torch.Tensor
    ) -> torch.Tensor:
        delta = self.model(features)
        return base_angles + delta  # Resiual learning: theta_hat = theta_bio + delta

    def compute_loss(
        self,
        pred_angles: torch.Tensor,
        gt_angles: torch.Tensor,
        pip_indices: list[int],
        dip_indices: list[int],
        rom_min: torch.Tensor,
        rom_max: torch.Tensor,
    ) -> torch.Tensor:
        l_angle = f.smooth_l1_loss(input=pred_angles, target=gt_angles)
        l_coupling = f.mse_loss(
            pred_angles[:, dip_indices],
            (2.0) / (3.0) * pred_angles[:, pip_indices],
        )
        l_rom = (
            f.relu(rom_min - pred_angles).pow(2).mean()
            + f.relu(pred_angles - rom_max).pow(2).mean()
        )
        return (
            self.loss_w["angle"] * l_angle
            + self.loss_w["coupling"] * l_coupling
            + self.loss_w["rom"] * l_rom
        )

    @torch.no_grad()
    def predict(
        self, features: torch.Tensor, base_angles: torch.Tensor
    ) -> torch.Tensor:
        self.model.eval()
        return self.forward(
            features=features.to(self.device), base_angles=base_angles.to(self.device)
        )

    def run(self):
        pass
