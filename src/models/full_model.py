import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.backbone import Backbone
from src.models.task_encoder import TaskEncoder
from src.models.film_head import FiLMHead
from src.utils.config import ModelConfig


class AnomalyDetector(nn.Module):
    """End-to-end few-shot anomaly detector.

    Three coupled components:
      1. Backbone (WideResNet-50, frozen after SSL) — shared feature extractor
      2. TaskEncoder — permutation-invariant support-set → task embedding z
      3. FiLMHead — task-conditioned conv head; both support+query use same z

    Scoring:
      - Prototype bank built from support features (no_grad, detached)
      - Anomaly score = softplus(â) * min_dist_to_bank + b
      - Raw logits returned for BCEWithLogitsLoss during training
      - Gaussian smooth + sigmoid applied only at inference

    Ablation toggles (from ModelConfig):
      use_film_head: if False, use raw backbone spatial features as prototype bank (≈PatchCore)
      use_task_encoder: if False, z = zeros (FiLM head present but task-blind)
      ssl_finetuned / local_crop_ssl: select backbone checkpoint externally before calling
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = Backbone(ssl_mode=False)
        self.task_encoder = TaskEncoder(cfg.task_encoder) if cfg.use_task_encoder else None
        self.film_head = FiLMHead(cfg.film_head) if cfg.use_film_head else None

        # Learnable score calibration: logit = softplus(â) * dist + b
        # a = softplus(â) is always positive — prevents ranking flip
        self._a = nn.Parameter(torch.tensor(cfg.a_init))
        self._b = nn.Parameter(torch.tensor(cfg.b_init))

        self._task_embed_dim = cfg.task_encoder.embed_dim
        self._spatial = cfg.film_head.spatial_size

    @property
    def a(self) -> torch.Tensor:
        return F.softplus(self._a)

    def _extract_features(self, images: torch.Tensor) -> dict:
        return self.backbone(images)

    def _head_features(self, backbone_feats: dict, z: torch.Tensor) -> torch.Tensor:
        """Pass backbone features through FiLM head (or use raw spatial features)."""
        if self.film_head is not None:
            return self.film_head(backbone_feats, z)
        # PatchCore-equivalent ablation: spatial backbone features, no GAP
        # (no GAP preserves spatial prototype scoring and AUPRO comparability)
        f2 = backbone_feats["layer2"]   # [B, 512, 28, 28]
        f3 = backbone_feats["layer3"]   # [B, 1024, 14, 14]
        f3_up = F.interpolate(f3, size=(self._spatial, self._spatial),
                              mode="bilinear", align_corners=False)
        return torch.cat([f2, f3_up], dim=1)  # [B, 1536, 28, 28]

    def _task_embedding(self, support_feats: dict) -> torch.Tensor:
        """Compute task embedding from support set features."""
        if self.task_encoder is not None:
            return self.task_encoder(support_feats)  # [1, 256]
        # Constant z = zeros when task_encoder toggled off
        device = support_feats["layer2"].device
        return torch.zeros(1, self._task_embed_dim, device=device)

    def _build_prototype_bank(self, support_images: torch.Tensor,
                               z: torch.Tensor) -> torch.Tensor:
        """Extract support features through FiLM head (no_grad), return flat bank."""
        with torch.no_grad():
            support_feats = self._extract_features(support_images)
            support_head = self._head_features(support_feats, z)
            # [K, C, H, W] → [K*H*W, C]
            K, C, H, W = support_head.shape
            bank = support_head.permute(0, 2, 3, 1).reshape(-1, C)
        return bank.detach()

    def _chunked_min_dist(self, query_feats: torch.Tensor,
                           bank: torch.Tensor,
                           chunk_size: int = 256) -> torch.Tensor:
        """Memory-safe min L2 distance from each query patch to prototype bank.

        K=5, 28×28 spatial → bank has ~20k prototypes.
        Naive cdist over a 4-episode batch spikes memory; chunking over
        query positions avoids OOM.

        query_feats: [B, C, H, W]
        bank: [M, C]
        returns: [B, H, W] score map
        """
        B, C, H, W = query_feats.shape
        # Reshape to [B*H*W, C] for distance computation
        qf = query_feats.permute(0, 2, 3, 1).reshape(-1, C)  # [N, C]

        min_dists = torch.empty(qf.size(0), device=qf.device)
        for start in range(0, qf.size(0), chunk_size):
            end = min(start + chunk_size, qf.size(0))
            chunk = qf[start:end]                            # [chunk, C]
            dists = torch.cdist(chunk.unsqueeze(0),
                                bank.unsqueeze(0)).squeeze(0)  # [chunk, M]
            min_dists[start:end] = dists.min(dim=1).values

        return min_dists.reshape(B, H, W)

    def forward(self, support_images: torch.Tensor,
                query_images: torch.Tensor,
                inference: bool = False):
        """
        support_images: [K, 3, 224, 224]
        query_images:   [B, 3, 224, 224]
        inference: if True, applies Gaussian smooth and sigmoid (not during training)

        Training returns: logit_map [B, 1, 224, 224] — feed to BCEWithLogitsLoss
        Inference returns: prob_map [B, 1, 224, 224] smoothed, image_scores [B]
        """
        # Step 1: task embedding from support
        support_feats = self._extract_features(support_images)
        z = self._task_embedding(support_feats)  # [1, 256]

        # Step 2: build prototype bank (no_grad, detached)
        bank = self._build_prototype_bank(support_images, z)  # [M, C]

        # Step 3: query features through FiLM head (with grad)
        query_feats = self._extract_features(query_images)
        query_head = self._head_features(query_feats, z)       # [B, C, 28, 28]

        # Step 4: chunked min-distance score map
        dist_map = self._chunked_min_dist(query_head, bank)    # [B, 28, 28]

        # Step 5: learnable calibration to logits (softplus ensures a > 0)
        logit_map = self.a * dist_map + self._b                # [B, 28, 28]

        # Step 6: bilinear upsample to input resolution
        logit_map = F.interpolate(logit_map.unsqueeze(1),
                                  size=(224, 224),
                                  mode="bilinear",
                                  align_corners=False)         # [B, 1, 224, 224]

        if not inference:
            # Training: return raw logits for BCEWithLogitsLoss
            # Image-level logit: max over spatial (before sigmoid, consistent with eval)
            image_logits = logit_map.flatten(1).max(dim=1).values  # [B]
            return logit_map, image_logits

        # Inference: Gaussian smooth then sigmoid
        # Note: training uses pre-smooth max logit; eval uses post-smooth max sigmoid
        # Asymmetry is intentional — eval benefits from smoothing, training needs sharp gradients
        prob_map = self._smooth_and_sigmoid(logit_map)         # [B, 1, 224, 224]
        image_scores = prob_map.flatten(1).max(dim=1).values   # [B]
        return prob_map, image_scores

    def _smooth_and_sigmoid(self, logit_map: torch.Tensor) -> torch.Tensor:
        """Gaussian smooth then sigmoid — only called at inference."""
        kernel_size = 11
        sigma = 4.0
        # Build Gaussian kernel
        k = kernel_size
        x = torch.arange(k, dtype=logit_map.dtype, device=logit_map.device) - k // 2
        gauss_1d = torch.exp(-x ** 2 / (2 * sigma ** 2))
        gauss_1d = gauss_1d / gauss_1d.sum()
        kernel = gauss_1d.outer(gauss_1d).view(1, 1, k, k)
        smoothed = F.conv2d(logit_map, kernel, padding=k // 2)
        return torch.sigmoid(smoothed)
