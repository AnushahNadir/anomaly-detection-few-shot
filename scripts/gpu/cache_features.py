"""
STEP 1 (GPU): cache frozen backbone patch features for every MVTec category.

Run ONCE per backbone. Frozen backbone => features are reused by every experiment.

Two backbones (paper runs BOTH):
  --backbone dinov2  : DINOv2 ViT-B/14 patch tokens, D=768, grid 16x16 @224.
                       Matches SubspaceAD/AnomalyDINO -> fair, competitive comparison.
  --backbone wrn50   : WideResNet-50 layer2+layer3 (PatchCore-style), D=1536, grid 28x28.
                       Weaker features -> per-task PCA noisier at low shot, so the
                       amortization advantage shows up larger (the paper's contribution).

Usage:
    python scripts/gpu/cache_features.py --backbone dinov2 --out feature_cache_dino
    python scripts/gpu/cache_features.py --backbone wrn50  --out feature_cache_wrn
    python scripts/gpu/cache_features.py --smoke
"""
import os, argparse, glob, math
import numpy as np
import torch
import torch.nn.functional as F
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


def make_extractor(name, device):
    """Return extract(imgs[B,3,H,W]) -> patch features [B, P, D] (fp16, cpu)."""
    if name == "dinov2":
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        model.eval().to(device)
        for p in model.parameters():
            p.requires_grad_(False)

        @torch.no_grad()
        def extract(imgs):
            out = model.forward_features(imgs.to(device))
            return out["x_norm_patchtokens"].to(torch.float16).cpu()
        return extract

    if name == "wrn50":
        from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights
        model = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        model.eval().to(device)
        for p in model.parameters():
            p.requires_grad_(False)
        feats = {}
        model.layer2.register_forward_hook(lambda m, i, o: feats.__setitem__("l2", o))
        model.layer3.register_forward_hook(lambda m, i, o: feats.__setitem__("l3", o))

        @torch.no_grad()
        def extract(imgs):
            model(imgs.to(device))
            l2, l3 = feats["l2"], feats["l3"]
            l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
            fmap = torch.cat([l2, l3], dim=1)
            B, C, H, W = fmap.shape
            return fmap.permute(0, 2, 3, 1).reshape(B, H * W, C).to(torch.float16).cpu()
        return extract

    raise ValueError("unknown backbone " + name)


def mask_to_patch_grid(mask_path, ph, pw, img_size):
    if mask_path is None:
        return np.zeros((ph, pw), np.uint8)
    m = Image.open(mask_path).convert("L").resize((img_size, img_size))
    m = (np.array(m) > 0).astype(np.uint8)
    m = m.reshape(ph, img_size // ph, pw, img_size // pw).max(axis=(1, 3))
    return m.astype(np.uint8)


def _side(P):
    s = int(round(math.sqrt(P)))
    assert s * s == P, "non-square patch grid P=%d" % P
    return s


def process_category(extract, cat_dir, tfm, img_size, max_train):
    train_imgs = sorted(glob.glob(os.path.join(cat_dir, "train", "good", "*.png")))[:max_train]
    train_feats = []
    for i in range(0, len(train_imgs), 16):
        batch = torch.stack([tfm(Image.open(f).convert("RGB")) for f in train_imgs[i:i + 16]])
        train_feats.append(extract(batch))
    train_feats = torch.cat(train_feats) if train_feats else torch.empty(0)
    p_side = _side(train_feats.shape[1]) if len(train_feats) else img_size // 14

    test_feats, img_lab, pix_lab = [], [], []
    for defect_dir in sorted(glob.glob(os.path.join(cat_dir, "test", "*"))):
        defect = os.path.basename(defect_dir)
        files = sorted(glob.glob(os.path.join(defect_dir, "*.png")))
        for i in range(0, len(files), 16):
            chunk = files[i:i + 16]
            batch = torch.stack([tfm(Image.open(f).convert("RGB")) for f in chunk])
            test_feats.append(extract(batch))
            for f in chunk:
                if defect == "good":
                    img_lab.append(0)
                    pix_lab.append(np.zeros((p_side, p_side), np.uint8))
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
    ap.add_argument("--backbone", choices=["dinov2", "wrn50"], default="dinov2")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--max_train", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device: %s | torch: %s | backbone: %s" % (device, torch.__version__, args.backbone))
    os.makedirs(args.out, exist_ok=True)
    tfm = build_transform(args.img_size)
    extract = make_extractor(args.backbone, device)

    cats = sorted(d for d in os.listdir(args.data)
                  if os.path.isdir(os.path.join(args.data, d)))
    if args.smoke:
        cats = cats[:1]
        args.max_train = 8
    for c in tqdm(cats, desc="categories"):
        data = process_category(extract, os.path.join(args.data, c), tfm,
                                args.img_size, args.max_train)
        torch.save(data, os.path.join(args.out, c + ".pt"))
        print("  %s: train %s test %s grid %s" % (
            c, tuple(data["train_feats"].shape), tuple(data["test_feats"].shape),
            data["patch_hw"]))
    print("Done. Cache in", args.out)


if __name__ == "__main__":
    main()
