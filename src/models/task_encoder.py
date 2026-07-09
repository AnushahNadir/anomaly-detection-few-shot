import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils.config import TaskEncoderConfig


class TaskEncoder(nn.Module):
    """ProtoNet-style domain prototype encoder.

    Computes the task embedding z from the K support-set images by:
      1. Pooling layer3 backbone features to an image-level vector (GAP)
      2. Mapping through a discriminatively-trained embed_net (2-layer MLP)
      3. Averaging across K images → task prototype z ∈ ℝ^256

    The embed_net weights come from Stage 2 (domain_encoder_trainer) where it
    was trained to discriminate meta-train categories with cross-entropy, then
    frozen. At test time on an *unseen* category the same embed_net is applied
    to the provided K support images; their centroid is the fresh prototype.

    Reference: Snell et al., "Prototypical Networks for Few-shot Learning,"
    NeurIPS 2017 — z is the class prototype in the discriminative embedding space.

    At K=1: z = single-image embedding (no averaging; no zero-variance crash).
    At K>1: z = centroid of K support embeddings.
    """

    def __init__(self, cfg: TaskEncoderConfig):
        super().__init__()
        self.embed_net = nn.Sequential(
            nn.Linear(cfg.gap_dim, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.embed_dim, cfg.embed_dim),
        )

    def forward(self, feats: dict) -> torch.Tensor:
        """
        feats: {"layer3": [K, 1024, H, W]}  (layer2 not used for task encoding)
        returns z: [1, embed_dim]  — task prototype, broadcast across query batch
        """
        gap = F.adaptive_avg_pool2d(feats["layer3"], 1).flatten(1)  # [K, 1024]
        embeds = self.embed_net(gap)                                  # [K, 256]
        z = embeds.mean(dim=0, keepdim=True)                          # [1, 256]
        return z
