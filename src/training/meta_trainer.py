import random
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

from src.models.full_model import AnomalyDetector
from src.data.episode_sampler import EpisodeSampler
from src.training.losses import meta_loss
from src.utils.config import MetaConfig


def train_meta(cfg: MetaConfig, data_root: str,
               backbone_checkpoint: str | None = None,
               domain_encoder_checkpoint: str | None = None):
    """Episodic meta-training loop.

    Model selection rule (stated before training):
      Report the FINAL checkpoint (episode cfg.n_episodes).
      The held-out val category is used only for periodic sanity monitoring —
      never for checkpoint selection. Best-on-test-fold selection = leakage.

    Gradient flow:
      Backbone: frozen throughout meta-training.
      TaskEncoder + FiLMHead + (â, b): trainable.
      Support path runs under no_grad (detached bank);
      gradients flow only through the query path.

    Episode composition:
      - K ~ Uniform{1,2,5} per episode (encoder sees K=1 during training → no OOD at eval)
      - 50% normal + 50% synthetic anomaly query (50/50 mix is critical:
        all-anomalous degenerates image-level BCE; all-normal gives div-by-zero in pos_weight)
      - pos_weight = cfg.pos_weight (constant ≈ 39, never from live batch)
      - Episodes sample from 9 categories (10 meta-train minus 1 val category per fold)
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnomalyDetector(cfg.model).to(device)

    if backbone_checkpoint:
        ckpt = torch.load(backbone_checkpoint, map_location=device, weights_only=False)
        model.backbone.stem.load_state_dict(ckpt["stem"])
        model.backbone.layer1.load_state_dict(ckpt["layer1"])
        model.backbone.layer2.load_state_dict(ckpt["layer2"])
        model.backbone.layer3.load_state_dict(ckpt["layer3"])
        print(f"Loaded SSL backbone from {backbone_checkpoint}")

    # Load domain encoder (Stage 2) weights into task encoder embed_net
    if domain_encoder_checkpoint and model.task_encoder:
        de_ckpt = torch.load(domain_encoder_checkpoint, map_location=device,
                             weights_only=False)
        model.task_encoder.embed_net.load_state_dict(de_ckpt["embed_net"])
        print(f"Loaded domain encoder from {domain_encoder_checkpoint}")

    # Backbone always frozen during meta-training
    model.backbone._freeze_for_meta()

    trainable: list = []
    if model.task_encoder:
        trainable += list(model.task_encoder.parameters())
    if model.film_head:
        trainable += list(model.film_head.parameters())
    trainable += [model._a, model._b]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr,
                                   weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.n_episodes)

    sampler = EpisodeSampler(cfg, data_root)
    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    optimizer.zero_grad()
    running_loss = 0.0

    for episode_idx in tqdm(range(1, cfg.n_episodes + 1), desc="Meta-training"):
        episode_seed = cfg.seed + episode_idx
        episode = sampler.sample_episode(seed=episode_seed)

        support = episode["support_images"].to(device)
        queries = episode["query_images"].to(device)
        masks = episode["query_masks"].to(device)
        labels = episode["query_labels"].to(device)

        # Forward pass (training mode — returns raw logits)
        pixel_logits, image_logits = model(support, queries, inference=False)

        loss = meta_loss(
            pixel_logits=pixel_logits,
            pixel_masks=masks,
            image_logits=image_logits,
            image_labels=labels,
            pos_weight=cfg.pos_weight,
            pixel_bce_weight=cfg.pixel_bce_weight,
            image_bce_weight=cfg.image_bce_weight,
        )
        # Gradient accumulation over cfg.grad_accum_steps episodes
        (loss / cfg.grad_accum_steps).backward()
        running_loss += loss.item()

        if episode_idx % cfg.grad_accum_steps == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if episode_idx % 500 == 0:
            print(f"Episode {episode_idx}: loss={running_loss/500:.4f}")
            running_loss = 0.0

        if episode_idx % cfg.checkpoint_every == 0:
            save_path = ckpt_dir / f"episode_{episode_idx:06d}.pt"
            torch.save({
                "episode": episode_idx,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": cfg,
            }, save_path)
            print(f"Checkpoint saved: {save_path}")

    # Final checkpoint (this is the one reported in Table 1 — see model selection rule above)
    final_path = ckpt_dir / "final.pt"
    torch.save({
        "episode": cfg.n_episodes,
        "model_state": model.state_dict(),
        "config": cfg,
    }, final_path)
    print(f"Final checkpoint saved: {final_path}")
    return model
