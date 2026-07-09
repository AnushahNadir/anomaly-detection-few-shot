"""
STEP 1 (GPU): cache frozen DINOv2 patch features for every MVTec category.

Run ONCE. The frozen backbone means these features are reused by every experiment,
so the meta-training/eval loop (run_all.py) becomes fast and does not touch images.

Usage:
    python scripts/gpu/cache_features.py --data data/mvtec/mvtec_anomaly_detection \
        --out feature_cache --img_size 224 --max_train 200
    # smoke test (one category, few images):
    python scripts/gpu/cache_features.py --smoke

Outputs one .pt per category in --out:
    { 'train_feats': fp16 [Ntrain, P, 768],   # normal support pool (train/good)
      'test_feats' : fp16 [Ntest,  P, 768],
      'test_img_label': int8 [Ntest],          # 1 = anomalous image
      'test_pix_label': uint8 [Ntest, ph, pw], # patch-grid mask (0/1), from GT
      'patch_hw': (ph, pw) }
"""
import os, argparse, glob
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm

IM_MEAN = [0.485, 0.456, 0.406]
IM_STD = [0.229, 0.224, 0.225]


def build_transform(img_size):
    return T.Compose([
        T.Resize(img_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(IM_MEAN, IM_STD),
    ])


def load_backbone(device):
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def extract(model, imgs, device):
    """imgs: [B,3,H,W] -> patch tokens [B, P, 768]."""
    out = model.forward_features(imgs.to(device))
    return out["x_norm_patchtokens"].to(torch.float16).cpu()


def mask_to_patch_grid(mask_path, ph, pw, img_size):
    if mask_path is None:
        return np.zeros((ph, pw), np.uint8)
    m = Image.open(mask_path).convert("L").resize((img_size, img_size))
    m = (np.array(m) > 0).astype(np.uint8)
    # pool to patch grid
    m = m.reshape(ph, img_size // ph, pw, img_size // pw).max(axis=(1, 3))
    return m.astype(np.uint8)


def process_category(model, cat_dir, tfm, img_size, max_train, device):
    p_side = img_size // 14
    train_imgs = sorted(glob.glob(os.path.join(cat_dir, "train", "good", "*.png")))[:max_train]
    train_feats = []
    for i in range(0, len(train_imgs), 16):
        batch = torch.stack([tfm(Image.open(f).convert("RGB")) for f in train_imgs[i:i + 16]])
        train_feats.append(extract(model, batch, device))
    train_feats = torch.cat(train_feats) if train_feats else torch.empty(0)

    test_feats, img_lab, pix_lab = [], [], []
    for defect_dir in sorted(glob.glob(os.path.join(cat_dir, "test", "*"))):
        defect = os.path.basename(defect_dir)
        files = sorted(glob.glob(os.path.join(defect_dir, "*.png")))
        for i in range(0, len(files), 16):
            chunk = files[i:i + 16]
            batch = torch.stack([tfm(Image.open(f).convert("RGB")) for f in chunk])
            test_feats.append(extract(model, batch, device))
            for f in chunk:
                if defect == "good":
                    img_lab.append(0); pix_lab.append(np.zeros((p_side, p_side), np.uint8))
                else:
                    img_lab.append(1)
                    gt = f.replace(os.sep + "test" + os.sep, os.sep + "ground_truth" + os.sep)
                    gt = gt.replace(".png", "_mask.png")
                    pix_lab.append(mask_to_patch_grid(gt if os.path.exists(gt) else None,
                                                      p_side, p_side, img_size))
    return {
        "train_feats": train_feats,
        "test_feats": torch.cat(test_feats) if test_feats else torch.empty(0),
        "test_img_label": torch.tensor(img_lab, dtype=torch.int8),
        "test_pix_label": torch.tensor(np.stack(pix_lab)) if pix_lab else torch.empty(0),
        "patch_hw": (p_side, p_side),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mvtec/mvtec_anomaly_detection")
    ap.add_argument("--out", default="feature_cache")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--max_train", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| torch:", torch.__version__)
    os.makedirs(args.out, exist_ok=True)
    tfm = build_transform(args.img_size)
    model = load_backbone(device)

    cats = sorted(d for d in os.listdir(args.data)
                  if os.path.isdir(os.path.join(args.data, d)))
    if args.smoke:
        cats = cats[:1]; args.max_train = 8
    for c in tqdm(cats, desc="categories"):
        data = process_category(model, os.path.join(args.data, c), tfm,
                                args.img_size, args.max_train, device)
        torch.save(data, os.path.join(args.out, f"{c}.pt"))
        print(f"  {c}: train {tuple(data['train_feats'].shape)} "
              f"test {tuple(data['test_feats'].shape)}")
    print("Done. Cache in", args.out)


if __name__ == "__main__":
    main()
