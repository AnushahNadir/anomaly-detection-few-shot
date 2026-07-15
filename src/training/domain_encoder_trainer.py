import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from src.models.backbone import Backbone
from src.models.task_encoder import TaskEncoder
from src.data.augmentations import eval_transform
from src.utils.config import DomainEncoderConfig


class DomainDataset(Dataset):
    """Normal images from meta-train categories, labelled by category index.

    Used to train the domain embed head to discriminate between categories
    so that category prototypes cluster in embedding space (ProtoNet assumption).
    """

    def __init__(self, image_paths: list, labels: list, input_size: int = 224):
        assert len(image_paths) == len(labels)
        self.paths = image_paths
        self.labels = labels
        self.transform = eval_transform(input_size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


def collect_category_paths(data_root: str, categories: list) -> tuple[list, list]:
    """Collect (image_path, category_index) pairs for all meta-train categories."""
    paths, labels = [], []
    for cat_idx, cat in enumerate(categories):
        good_dir = Path(data_root) / cat / "train" / "good"
        if not good_dir.exists():
            continue
        for p in sorted(good_dir.glob("*.png")):
            paths.append(str(p))
            labels.append(cat_idx)
    return paths, labels


def train_domain_encoder(cfg: DomainEncoderConfig,
                          image_paths: list,
                          labels: list,
                          n_categories: int,
                          backbone_checkpoint: str | None,
                          save_path: str):
    """Stage 2: Train domain embed head to discriminate meta-train categories.

    Backbone is frozen (loaded from SSL Stage 1 checkpoint).
    Only embed_net (2-layer MLP) + temporary category_head are trained.
    Saves embed_net weights only; category_head is discarded after training.

    Sanity target: accuracy on held-out meta-train images > 70% by epoch 30.
    A t-SNE of the 256-d embeddings should show category clusters — this
    confirms the ProtoNet assumption (prototypes = cluster centroids) holds.
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Frozen backbone
    backbone = Backbone(ssl_mode=False).to(device)
    if backbone_checkpoint:
        ckpt = torch.load(backbone_checkpoint, map_location=device, weights_only=False)
        backbone.stem.load_state_dict(ckpt["stem"])
        backbone.layer1.load_state_dict(ckpt["layer1"])
        backbone.layer2.load_state_dict(ckpt["layer2"])
        backbone.layer3.load_state_dict(ckpt["layer3"])
        print(f"Loaded SSL backbone from {backbone_checkpoint}")
    backbone._freeze_for_meta()

    # TaskEncoder holds embed_net (the part we train and keep)
    from src.utils.config import TaskEncoderConfig
    task_encoder = TaskEncoder(TaskEncoderConfig(
        gap_dim=cfg.gap_dim, embed_dim=cfg.embed_dim
    )).to(device)

    # Temporary category classification head (discarded after training)
    category_head = nn.Linear(cfg.embed_dim, n_categories).to(device)

    dataset = DomainDataset(image_paths, labels)

    # 90/10 train/val split (stratified by category)
    rng = random.Random(cfg.seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    val_size = max(n_categories, len(indices) // 10)
    val_idx = set(indices[:val_size])
    train_idx = [i for i in indices if i not in val_idx]
    val_idx = list(val_idx)

    from torch.utils.data import Subset
    train_loader = DataLoader(Subset(dataset, train_idx),
                              batch_size=cfg.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(Subset(dataset, val_idx),
                            batch_size=cfg.batch_size, shuffle=False,
                            num_workers=2)

    optimizer = torch.optim.AdamW(
        list(task_encoder.parameters()) + list(category_head.parameters()),
        lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs * len(train_loader)
    )

    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg.epochs):
        task_encoder.train()
        category_head.train()
        total_loss, total_correct, n = 0.0, 0, 0

        for imgs, lbls in tqdm(train_loader, desc=f"Domain encoder epoch {epoch+1}"):
            imgs, lbls = imgs.to(device), lbls.to(device)

            with torch.no_grad():
                feats = backbone(imgs)

            # embed_net forward (via TaskEncoder structure, but as [B, 256] not mean)
            gap = F.adaptive_avg_pool2d(feats["layer3"], 1).flatten(1)  # [B, 1024]
            embeds = task_encoder.embed_net(gap)                          # [B, 256]
            logits = category_head(embeds)                                # [B, n_cat]

            loss = F.cross_entropy(logits, lbls)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            total_correct += (logits.argmax(1) == lbls).sum().item()
            n += imgs.size(0)

        val_acc = _eval_accuracy(backbone, task_encoder, category_head, val_loader, device)
        print(f"Epoch {epoch+1}: loss={total_loss/len(train_loader):.4f}  "
              f"train_acc={total_correct/n:.3f}  val_acc={val_acc:.3f}")

    # Save only embed_net — category_head is discarded
    torch.save({
        "embed_net": task_encoder.embed_net.state_dict(),
        "config": cfg,
        "n_categories": n_categories,
    }, save_path)
    print(f"Domain encoder saved to {save_path}")
    return task_encoder


def _eval_accuracy(backbone, task_encoder, category_head, loader, device):
    task_encoder.eval()
    category_head.eval()
    correct, n = 0, 0
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            feats = backbone(imgs)
            gap = F.adaptive_avg_pool2d(feats["layer3"], 1).flatten(1)
            embeds = task_encoder.embed_net(gap)
            preds = category_head(embeds).argmax(1)
            correct += (preds == lbls).sum().item()
            n += imgs.size(0)
    return correct / n if n > 0 else 0.0
