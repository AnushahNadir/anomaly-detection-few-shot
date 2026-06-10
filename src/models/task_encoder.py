import torch
import torch.nn as nn
from src.utils.config import TaskEncoderConfig


class TaskEncoder(nn.Module):
    """Encodes a support set into a permutation-invariant task embedding.

    Input: backbone features for K support images
      layer2: [K, 512, 28, 28]
      layer3: [K, 1024, 14, 14]

    Steps:
      1. GAP each scale → [K, 512] and [K, 1024]
      2. Concatenate → [K, 1536]
      3. Compute mean and var (unbiased=False) over K → each [1536]
         K=1 edge case: var = 0.0 (not NaN) because unbiased=False
      4. Cat mean+var → [3072]
      5. MLP → z ∈ ℝ^256
    """

    def __init__(self, cfg: TaskEncoderConfig):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.hidden_dim, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
        )

    def forward(self, feats: dict) -> torch.Tensor:
        """
        feats: {"layer2": [K,512,H,W], "layer3": [K,1024,H,W]}
        returns z: [1, embed_dim]
        """
        f2 = feats["layer2"].mean(dim=[2, 3])   # [K, 512]
        f3 = feats["layer3"].mean(dim=[2, 3])   # [K, 1024]
        combined = torch.cat([f2, f3], dim=1)   # [K, 1536]

        mean = combined.mean(dim=0)                          # [1536]
        var = combined.var(dim=0, unbiased=False)            # [1536] — 0.0 at K=1, not NaN
        stats = torch.cat([mean, var], dim=0).unsqueeze(0)  # [1, 3072]

        return self.mlp(stats)  # [1, 256]
