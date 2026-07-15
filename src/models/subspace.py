"""
Amortized-subspace Model 3 (PyTorch, GPU-ready).

Pivot from FiLM: instead of modulating the query's features (which lets an
anomalous query disguise itself -> "self-normalization" collapse), Model 3
predicts a *normal subspace* (mu, U) from the support summary z, and a query is
scored by its residual OUTSIDE that subspace. The query is passive, so it cannot
move the subspace toward itself -> structurally safe.

    Model 1 (frozen backbone) -> patch features
    Model 2 (TaskEncoder)     -> z  (permutation-invariant support summary)
    Model 3 (SubspacePredictor) -> (mu, U)  normal subspace for this task
    Scorer  -> ||x - proj_U(x - mu)||^2   patch anomaly score

This is the method used for the full-scale MVTec run. The in-session controlled
study lives in src/experiments/sim_subspace.py (pure numpy, no torch needed).

Requires: torch (only on the GPU/Colab machine).
"""
from __future__ import annotations
import torch
import torch.nn as nn


class TaskEncoder(nn.Module):
    """Model 2: support patch features -> permutation-invariant task embedding z.

    Permutation invariance comes from mean/var pooling over the support patches,
    so shuffling the support order (or count) leaves z unchanged.
    """

    def __init__(self, feat_dim: int = 768, z_dim: int = 256, hidden: int = 512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim * 2, hidden), nn.GELU(),
            nn.Linear(hidden, z_dim), nn.LayerNorm(z_dim),
        )

    def forward(self, support_feats: torch.Tensor) -> torch.Tensor:
        # support_feats: [M, D]  (M = n_support_images * patches_per_image)
        mu = support_feats.mean(dim=0)                    # [D] permutation-invariant
        var = support_feats.var(dim=0, unbiased=False)    # [D] permutation-invariant
        stats = torch.cat([mu, var], dim=-1)              # [2D]
        return self.mlp(stats)                            # [z_dim]


class SubspacePredictor(nn.Module):
    """Model 3: z -> (center mu, orthonormal basis U) of the normal subspace.

    A globally-learned base_U carries the shared prior over normal-feature
    structure (all industrial categories share dominant feature directions).
    z contributes only a task-specific adjustment dU. basis_head is
    zero-initialised so training starts at U = base_U (identity init), which
    keeps early optimisation stable and guarantees B starts near the PCA prior.
    """

    def __init__(self, z_dim: int = 256, feat_dim: int = 768, rank: int = 32):
        super().__init__()
        self.D, self.r = feat_dim, rank
        self.base_U = nn.Parameter(torch.randn(feat_dim, rank) * 0.02)
        self.center_head = nn.Linear(z_dim, feat_dim)          # z -> mu
        self.basis_head = nn.Linear(z_dim, feat_dim * rank)    # z -> dU
        nn.init.zeros_(self.basis_head.weight)                 # identity init:
        nn.init.zeros_(self.basis_head.bias)                   # dU = 0 -> U = base_U

    def forward(self, z: torch.Tensor):
        mu = self.center_head(z)                               # [D]
        dU = self.basis_head(z).view(self.D, self.r)           # [D, r]
        U = self.base_U + dU                                   # global prior + task adj.
        U, _ = torch.linalg.qr(U)                              # orthonormalise -> stable proj
        return mu, U


def subspace_residual(x: torch.Tensor, mu: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    """Patch anomaly score = squared residual outside the normal subspace.

    x: [P, D] query patches. Returns [P] per-patch scores.
    Because U is orthonormal, the projection is U U^T (x-mu).
    """
    xc = x - mu                                                # [P, D] centre
    proj = (xc @ U) @ U.transpose(0, 1)                        # [P, D] in-subspace part
    resid = xc - proj                                          # off-subspace part
    return (resid ** 2).sum(dim=-1)                            # [P]


@torch.no_grad()
def direct_pca_subspace(sup_feat: torch.Tensor, rank: int = 32):
    """Baseline A: training-free per-task PCA subspace (SubspaceAD-style).

    Same scorer (subspace_residual) is used for A and B -> the ONLY difference
    is how (mu, U) are obtained: PCA here vs meta-learned predictor for B.
    """
    mu = sup_feat.mean(0)
    Xc = sup_feat - mu
    U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    U_basis = Vt[:rank].transpose(0, 1)                        # top-r principal directions
    return mu, U_basis


def image_score_from_map(smap: torch.Tensor) -> torch.Tensor:
    """Image-level score = max patch residual (RegAD convention)."""
    return smap.max()
