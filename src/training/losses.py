import torch
import torch.nn.functional as F


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor,
                 temperature: float = 0.07) -> torch.Tensor:
    """NT-Xent contrastive loss (SimCLR).

    z1, z2: [B, D] L2-normalised projection embeddings
    NT-Xent quality is strongly batch-size dependent; document batch_size in config.
    """
    B = z1.size(0)
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)  # [2B, D]
    sim = torch.mm(z, z.T) / temperature                 # [2B, 2B]

    # Mask out self-similarities
    mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    sim.masked_fill_(mask, float("-inf"))

    # Positive pairs: (i, i+B) and (i+B, i)
    targets = torch.cat([
        torch.arange(B, 2 * B, device=z.device),
        torch.arange(0, B, device=z.device),
    ])
    return F.cross_entropy(sim, targets)


def meta_loss(pixel_logits: torch.Tensor,
              pixel_masks: torch.Tensor,
              image_logits: torch.Tensor,
              image_labels: torch.Tensor,
              pos_weight: float,
              pixel_bce_weight: float = 1.0,
              image_bce_weight: float = 0.5) -> torch.Tensor:
    """Combined pixel-level and image-level BCE loss for meta-training.

    pixel_logits: [B, 1, H, W] — raw logits (no sigmoid), feed to BCEWithLogitsLoss
    pixel_masks:  [B, 1, H, W] — float {0, 1} from synthetic anomaly generator
    image_logits: [B]
    image_labels: [B] — float {0, 1}
    pos_weight: config constant ≈ 39
      Derivation: r ≈ 2.5% (5% anomalous pixels × 50% anomalous-image fraction in query)
      pos_weight = (1 - r) / r ≈ 39
      NEVER computed from live batch (r=0 → div-by-zero when all-normal).

    BCEWithLogitsLoss applies sigmoid internally — never pass pre-sigmoided logits here.
    """
    pw = torch.tensor(pos_weight, device=pixel_logits.device)
    pixel_bce = F.binary_cross_entropy_with_logits(
        pixel_logits, pixel_masks, pos_weight=pw
    )
    image_bce = F.binary_cross_entropy_with_logits(image_logits, image_labels)
    return pixel_bce_weight * pixel_bce + image_bce_weight * image_bce
