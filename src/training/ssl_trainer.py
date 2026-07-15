import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from src.models.backbone import Backbone
from src.data.augmentations import ssl_pair_transform, CutPasteTransform, eval_transform
from src.training.losses import nt_xent_loss
from src.utils.config import SSLConfig


class SSLDataset(Dataset):
    """Normal images from meta-train categories for SSL fine-tuning.

    Returns two independent local-crop augmentations of the same image (positive pair)
    plus an optional CutPaste corrupted version for the auxiliary classification head.
    """

    def __init__(self, image_paths: list, cfg: SSLConfig):
        self.paths = image_paths
        self.pair_transform = ssl_pair_transform(cfg.input_size,
                                                  cfg.crop_scale_min,
                                                  cfg.crop_scale_max)
        self.cutpaste = CutPasteTransform(cfg.input_size)
        self.clean_transform = eval_transform(cfg.input_size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        # Two independent local augmentations for NT-Xent
        view1 = self.pair_transform(img)
        view2 = self.pair_transform(img)

        # Auxiliary CutPaste: 50/50 clean vs corrupted (binary classification)
        # Without this 50/50 split the classifier trivially predicts 1 for everything
        if random.random() < 0.5:
            src_path = random.choice(self.paths)
            src_img = Image.open(src_path).convert("RGB")
            aux_img, cp_label = self.cutpaste(img, src_img)  # label = 1
        else:
            aux_img = self.clean_transform(img)
            cp_label = 0

        return view1, view2, aux_img, torch.tensor(cp_label, dtype=torch.long)


def collect_image_paths(data_root: str, categories: list) -> list:
    paths = []
    for cat in categories:
        good_dir = Path(data_root) / cat / "train" / "good"
        if good_dir.exists():
            paths.extend([str(p) for p in sorted(good_dir.glob("*.png"))])
    return paths


def train_ssl(cfg: SSLConfig, image_paths: list, backbone_save_path: str):
    """SSL fine-tuning of WideResNet-50 backbone.

    image_paths: pre-collected normal images from meta-train categories only
      (caller is responsible for excluding meta-test categories to avoid leakage)

    Stage: unfreeze layer3 + projection_head + cutpaste_head only.
    Trains with NT-Xent on local-crop positive pairs + auxiliary CutPaste BCE.

    Sanity targets:
      - NT-Xent loss < 2.0 within 5 epochs at BS=256
      - CutPaste accuracy > 80% by epoch 10
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Backbone(ssl_mode=True).to(device)

    dataset = SSLDataset(image_paths, cfg)
    loader = DataLoader(dataset, batch_size=cfg.batch_size,
                        shuffle=True, num_workers=4, pin_memory=True,
                        drop_last=True)

    trainable = (list(model.layer3.parameters()) +
                 list(model.projection_head.parameters()) +
                 list(model.cutpaste_head.parameters()))
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr,
                                   weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs * len(loader))

    save_path = Path(backbone_save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg.epochs):
        model.train()
        total_nt, total_cp, total_cp_correct, n = 0.0, 0.0, 0, 0

        for v1, v2, corrupt, cp_label in tqdm(loader, desc=f"SSL epoch {epoch+1}"):
            v1, v2 = v1.to(device), v2.to(device)
            corrupt, cp_label = corrupt.to(device), cp_label.to(device)

            # NT-Xent on positive pairs
            proj1, _ = model.forward_ssl(v1)
            proj2, _ = model.forward_ssl(v2)
            z1 = F.normalize(proj1, dim=1)
            z2 = F.normalize(proj2, dim=1)
            loss_nt = nt_xent_loss(z1, z2, temperature=cfg.temperature)

            # Auxiliary CutPaste classification (crop-then-paste, correct label order)
            _, cp_logits = model.forward_ssl(corrupt)
            loss_cp = torch.nn.functional.cross_entropy(cp_logits, cp_label)

            loss = loss_nt + cfg.cutpaste_weight * loss_cp
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_nt += loss_nt.item()
            total_cp += loss_cp.item()
            preds = cp_logits.argmax(dim=1)
            total_cp_correct += (preds == cp_label).sum().item()
            n += v1.size(0)

        cp_acc = total_cp_correct / n
        print(f"Epoch {epoch+1}: NT-Xent={total_nt/len(loader):.4f}  "
              f"CutPaste={total_cp/len(loader):.4f}  CP_acc={cp_acc:.3f}")

    # Save only backbone (projection_head and cutpaste_head discarded)
    torch.save({
        "stem": model.stem.state_dict(),
        "layer1": model.layer1.state_dict(),
        "layer2": model.layer2.state_dict(),
        "layer3": model.layer3.state_dict(),
        "config": cfg,
    }, save_path)
    print(f"SSL backbone saved to {save_path}")
