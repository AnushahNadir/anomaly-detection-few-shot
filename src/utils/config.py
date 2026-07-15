from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class BackboneConfig:
    arch: str = "wide_resnet50_2"
    weights: str = "Wide_ResNet50_2_Weights.IMAGENET1K_V1"
    freeze_after_ssl: bool = True


@dataclass
class SSLConfig:
    seed: int = 42
    batch_size: int = 256
    epochs: int = 50
    lr: float = 3e-4
    weight_decay: float = 1e-4
    temperature: float = 0.07
    # Local crop scale: tight to force local views (appearance/geometry augments only)
    crop_scale_min: float = 0.1
    crop_scale_max: float = 0.4
    input_size: int = 224
    # Auxiliary CutPaste classification head
    cutpaste_weight: float = 0.5
    projection_dim: int = 128
    # Meta-train categories excluded from SSL pretraining per fold
    # (populated at runtime from MetaConfig.meta_train_categories)
    exclude_categories: List[str] = field(default_factory=list)
    checkpoint_dir: str = "checkpoints/ssl"
    backbone: BackboneConfig = field(default_factory=BackboneConfig)


@dataclass
class DomainEncoderConfig:
    seed: int = 42
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    gap_dim: int = 1024         # layer3 GAP output dim
    embed_dim: int = 256        # domain prototype dimension
    checkpoint_dir: str = "checkpoints/domain_encoder"
    backbone: BackboneConfig = field(default_factory=BackboneConfig)


@dataclass
class TaskEncoderConfig:
    gap_dim: int = 1024    # layer3 GAP → domain_embed_net input
    embed_dim: int = 256   # domain prototype / FiLM conditioning dim


@dataclass
class FiLMHeadConfig:
    in_channels: int = 1536   # layer2(512) + layer3(1024) concat
    channels: List[int] = field(default_factory=lambda: [512, 256, 128])
    task_embed_dim: int = 256
    spatial_size: int = 28    # feature map spatial dim at 224 input


@dataclass
class ModelConfig:
    seed: int = 42
    input_size: int = 224
    task_encoder: TaskEncoderConfig = field(default_factory=TaskEncoderConfig)
    film_head: FiLMHeadConfig = field(default_factory=FiLMHeadConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    # Ablation toggles
    use_film_head: bool = True
    use_task_encoder: bool = True
    ssl_finetuned: bool = True
    local_crop_ssl: bool = True
    # Learnable score calibration: logit = softplus(a_init) * dist + b
    a_init: float = 0.541   # softplus(0.541) ≈ 1.0
    b_init: float = 0.0


@dataclass
class MetaConfig:
    seed: int = 42
    fold: int = 0               # 0=FoldA, 1=FoldB, 2=FoldC
    n_episodes: int = 50_000
    grad_accum_steps: int = 4
    lr: float = 3e-4
    weight_decay: float = 1e-4
    # K sampled ~ Uniform{1,2,5} per episode — encoder sees K=1 during training
    k_support_choices: List[int] = field(default_factory=lambda: [1, 2, 5])
    n_query: int = 8            # query images per episode (50% normal, 50% synthetic)
    # BCE loss: pos_weight = (1-r)/r where r≈2.5% (5% anomalous pixels × 50% anomalous images)
    pos_weight: float = 13.0   # measured: mean_synthetic_mask≈15%, r=7.5% → (1-r)/r≈12.4
    pixel_bce_weight: float = 1.0
    image_bce_weight: float = 0.5
    checkpoint_dir: str = "checkpoints/meta"
    checkpoint_every: int = 5_000
    # Paths to pre-trained stage checkpoints (populated by meta_train.py script)
    ssl_checkpoint: Optional[str] = None
    domain_encoder_checkpoint: Optional[str] = None
    # Model selection: always report final checkpoint (episode n_episodes)
    # Val category used for sanity monitoring only, never for checkpoint selection
    val_categories: List[str] = field(default_factory=lambda: ["hazelnut", "leather", "wood"])
    model: ModelConfig = field(default_factory=ModelConfig)

    # Three stratified folds (2/1/2 texture distribution)
    FOLDS: List[List[str]] = field(default_factory=lambda: [
        # Fold A: 2 textures (carpet, grid) + 3 objects
        ["bottle", "carpet", "grid", "screw", "zipper"],
        # Fold B: 1 texture (leather) + 4 objects
        ["capsule", "hazelnut", "leather", "metal_nut", "pill"],
        # Fold C: 2 textures (tile, wood) + 3 objects
        ["cable", "tile", "toothbrush", "transistor", "wood"],
    ])

    ALL_CATEGORIES: List[str] = field(default_factory=lambda: [
        "bottle", "cable", "capsule", "carpet", "grid",
        "hazelnut", "leather", "metal_nut", "pill", "screw",
        "tile", "toothbrush", "transistor", "wood", "zipper",
    ])

    @property
    def meta_test_categories(self) -> List[str]:
        return self.FOLDS[self.fold]

    @property
    def meta_train_categories(self) -> List[str]:
        test = set(self.meta_test_categories)
        return [c for c in self.ALL_CATEGORIES if c not in test]

    @property
    def episode_categories(self) -> List[str]:
        """9 categories: meta-train minus val category for this fold."""
        val = set(self.val_categories[self.fold:self.fold + 1])
        return [c for c in self.meta_train_categories if c not in val]


@dataclass
class EvalConfig:
    seed: int = 42
    fold: int = 0
    n_support_draws: int = 10       # average over 10 random support draws per category
    k_support: int = 1              # 1-shot or 5-shot
    # Gaussian smoothing at inference only (not during training)
    gaussian_kernel: int = 11
    gaussian_sigma: float = 4.0
    # Image-level score: max of smoothed probability map
    aupro_fpr_limit: float = 0.3
    checkpoint_path: str = ""
    data_root: str = "data/mvtec/mvtec_anomaly_detection"
    output_dir: str = "outputs/eval"
    run_baselines: bool = True
    model: ModelConfig = field(default_factory=ModelConfig)
