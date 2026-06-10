import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.film import FiLMLayer
from src.utils.config import FiLMHeadConfig


class FiLMBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, task_dim: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        # GroupNorm(32) instead of BatchNorm:
        #   BN leaks anomaly statistics from synthetic query samples during episodic training
        #   and degenerates at K=1 at test time; GN is batch-size independent.
        self.norm = nn.GroupNorm(32, out_ch)
        self.act = nn.ReLU(inplace=True)
        self.film = FiLMLayer(out_ch, task_dim)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.film(self.act(self.norm(self.conv(x))), z)


class FiLMHead(nn.Module):
    """Lightweight FiLM-conditioned conv head operating on frozen backbone features.

    Input: backbone features (layer2 + layer3 upsample-concatenated) → [B, 1536, 28, 28]
    Output: modulated patch embeddings → [B, 128, 28, 28]

    Both support and query pass through this head with the same z.
    Support path runs under no_grad; query path carries gradients.
    """

    def __init__(self, cfg: FiLMHeadConfig):
        super().__init__()
        task_dim = cfg.task_embed_dim
        ch = cfg.channels  # [512, 256, 128]
        self.block1 = FiLMBlock(cfg.in_channels, ch[0], task_dim)
        self.block2 = FiLMBlock(ch[0], ch[1], task_dim)
        self.block3 = FiLMBlock(ch[1], ch[2], task_dim)
        self.spatial_size = cfg.spatial_size  # 28

    def forward(self, backbone_feats: dict, z: torch.Tensor) -> torch.Tensor:
        """
        backbone_feats: {"layer2": [B,512,28,28], "layer3": [B,1024,14,14]}
        z: [1, 256] task embedding (broadcast within episode)
        returns: [B, 128, 28, 28]
        """
        f2 = backbone_feats["layer2"]   # [B, 512, 28, 28]
        f3 = backbone_feats["layer3"]   # [B, 1024, 14, 14]

        # Upsample layer3 to match layer2 spatial size
        f3_up = F.interpolate(f3, size=(self.spatial_size, self.spatial_size),
                              mode="bilinear", align_corners=False)  # [B, 1024, 28, 28]

        x = torch.cat([f2, f3_up], dim=1)  # [B, 1536, 28, 28]
        x = self.block1(x, z)
        x = self.block2(x, z)
        x = self.block3(x, z)
        return x  # [B, 128, 28, 28]
