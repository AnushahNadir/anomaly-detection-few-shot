import torch
import torch.nn as nn
from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights


class Backbone(nn.Module):
    """WideResNet-50 feature extractor with hooks on layer2 and layer3.

    At input 224×224:
      layer2 → [B, 512, 28, 28]
      layer3 → [B, 1024, 14, 14]

    SSL stage: layer3 + projection_head unfrozen; everything else frozen.
    Meta stage: entire backbone frozen.
    """

    def __init__(self, ssl_mode: bool = False):
        super().__init__()
        base = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        # layer4 not used — we only need layer2 and layer3 features

        # Projection head for NT-Xent (discarded after SSL stage)
        # Input: layer3 GAP → 1024-d
        self.projection_head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128),
        )

        # Auxiliary CutPaste binary classification head (discarded after SSL)
        self.cutpaste_head = nn.Linear(1024, 2)

        self._freeze_for_meta()
        if ssl_mode:
            self._unfreeze_for_ssl()

    def _freeze_for_meta(self):
        for p in self.parameters():
            p.requires_grad_(False)

    def _unfreeze_for_ssl(self):
        # Only layer3, projection_head, and cutpaste_head are trainable during SSL
        for p in self.layer3.parameters():
            p.requires_grad_(True)
        for p in self.projection_head.parameters():
            p.requires_grad_(True)
        for p in self.cutpaste_head.parameters():
            p.requires_grad_(True)

    def forward(self, x: torch.Tensor) -> dict:
        """Returns intermediate feature maps."""
        x = self.stem(x)
        x = self.layer1(x)
        f2 = self.layer2(x)   # [B, 512, 28, 28]
        f3 = self.layer3(f2)  # [B, 1024, 14, 14]
        return {"layer2": f2, "layer3": f3}

    def forward_ssl(self, x: torch.Tensor):
        """SSL forward: returns projection embedding and CutPaste logits."""
        feats = self.forward(x)
        gap = feats["layer3"].mean(dim=[2, 3])   # [B, 1024]
        proj = self.projection_head(gap)          # [B, 128]
        cutpaste_logits = self.cutpaste_head(gap) # [B, 2]
        return proj, cutpaste_logits
