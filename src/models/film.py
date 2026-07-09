import torch
import torch.nn as nn


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation: out = gamma(z) * x + beta(z).

    gamma and beta are predicted from the task embedding z.
    Within a single episode z is [1, task_dim]; it broadcasts over the
    spatial dims of x [B, C, H, W] where B is the query batch size.

    If z is [B, task_dim] (one embedding per sample in a grouped batch),
    gamma/beta become [B, C, 1, 1] and modulate each sample independently.
    """

    def __init__(self, feature_dim: int, task_dim: int):
        super().__init__()
        self.gamma_fc = nn.Linear(task_dim, feature_dim)
        self.beta_fc = nn.Linear(task_dim, feature_dim)

        # Identity-at-init: gamma=1, beta=0 when z≈0
        nn.init.zeros_(self.gamma_fc.weight)
        nn.init.ones_(self.gamma_fc.bias)
        nn.init.zeros_(self.beta_fc.weight)
        nn.init.zeros_(self.beta_fc.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        # z: [1, task_dim] or [B, task_dim]
        # x: [B, C, H, W]
        gamma = self.gamma_fc(z).view(z.size(0), -1, 1, 1)  # [*, C, 1, 1]
        beta = self.beta_fc(z).view(z.size(0), -1, 1, 1)
        return gamma * x + beta
