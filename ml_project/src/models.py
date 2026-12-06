"""
Four Food-101 models of increasing architectural sophistication:
  Model 1: BaselineCNN           (from scratch, 4 Conv-BN-ReLU-MaxPool blocks, 128x128)
  Model 2: AdvancedResNetCNN     (from scratch, residual skip connections + GAP, 128x128)
  Model 3: PretrainedEfficientNet (ImageNet EfficientNet-B0, 2-stage transfer learning, 224x224)
  Model 4: HybridEffNetSwin      (EfficientNet-B0 CNN + Swin-Tiny ViT dual-branch fusion, 224x224)
"""

import torch
import torch.nn as nn
import timm


# ---------------------------------------------------------------------------
# MODEL 1: Baseline CNN (from scratch)
# ---------------------------------------------------------------------------
class BaselineCNN(nn.Module):
    """Simple 4-block Conv -> BatchNorm -> ReLU -> MaxPool network."""

    def __init__(self, num_classes: int = 101, dropout: float = 0.4):
        super().__init__()

        def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            )

        # 128 -> 64 -> 32 -> 16 -> 8
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256 * 2 * 2, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# MODEL 2: Advanced ResNet-Style CNN (from scratch)
# ---------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    """Residual block with skip connection so deeper layers train without vanishing gradients."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class AdvancedResNetCNN(nn.Module):
    """Custom deeper ResNet-style CNN with Global Average Pooling (GAP)."""

    def __init__(self, num_classes: int = 101, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResidualBlock(64, 64, stride=1), ResidualBlock(64, 64, stride=1))
        self.stage2 = nn.Sequential(ResidualBlock(64, 128, stride=2), ResidualBlock(128, 128, stride=1))
        self.stage3 = nn.Sequential(ResidualBlock(128, 256, stride=2), ResidualBlock(256, 256, stride=1))
        self.stage4 = nn.Sequential(ResidualBlock(256, 512, stride=2), ResidualBlock(512, 512, stride=1))
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.gap(x)
        return self.head(x)


# ---------------------------------------------------------------------------
# MODEL 3: Pre-trained EfficientNet-B0 (2-stage transfer learning)
# ---------------------------------------------------------------------------
class PretrainedEfficientNet(nn.Module):
    """
    EfficientNet-B0 pre-trained on ImageNet-1K.
      Stage 1: freeze_backbone() -> train only the new 101-class head.
      Stage 2: unfreeze_top_layers() -> fine-tune top MBConv blocks at a low learning rate.
    """

    def __init__(self, num_classes: int = 101, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            num_classes=0,  # return pooled 1280-dim embedding
            global_pool="avg",
        )
        feat_dim = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_top_layers(self) -> None:
        """Unfreeze top ~40% of layers so high-level food features adapt without forgetting edges."""
        params = list(self.backbone.parameters())
        cutoff = int(len(params) * 0.6)
        for i, param in enumerate(params):
            param.requires_grad = i >= cutoff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.classifier(feats)


# ---------------------------------------------------------------------------
# MODEL 4: Hybrid CNN + Vision Transformer (EfficientNet-B0 + Swin-Tiny)
# ---------------------------------------------------------------------------
class HybridEffNetSwin(nn.Module):
    """
    Why is this a HYBRID model?
    It runs two fundamentally different vision architectures in parallel on the same food photo:
      1. CNN branch (EfficientNet-B0): excels at LOCAL inductive biases — crisp textures like
         lattice pie crust, grill sear marks, sesame seeds, and broth sheen.
      2. Vision Transformer branch (Swin-Tiny): uses shifted-window self-attention to capture
         GLOBAL spatial layout — bowl vs. plate geometry, layered ingredients, and portion shape.

    We concatenate both pooled embeddings (1280 + 768 = 2048 dims) and pass them through a
    dedicated Fusion Head: Linear -> BatchNorm -> ReLU -> Dropout -> Linear.
    """

    def __init__(self, num_classes: int = 101, pretrained: bool = True, dropout: float = 0.35):
        super().__init__()
        self.cnn_branch = timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        self.vit_branch = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        fused_dim = self.cnn_branch.num_features + self.vit_branch.num_features  # 1280 + 768 = 2048

        self.fusion_head = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def freeze_backbone(self) -> None:
        for param in self.cnn_branch.parameters():
            param.requires_grad = False
        for param in self.vit_branch.parameters():
            param.requires_grad = False

    def unfreeze_top_layers(self) -> None:
        for branch in (self.cnn_branch, self.vit_branch):
            params = list(branch.parameters())
            cutoff = int(len(params) * 0.7)
            for i, param in enumerate(params):
                param.requires_grad = i >= cutoff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cnn_feats = self.cnn_branch(x)
        vit_feats = self.vit_branch(x)
        fused = torch.cat([cnn_feats, vit_feats], dim=1)
        return self.fusion_head(fused)


def build_model(model_name: str, num_classes: int = 101, pretrained: bool = True) -> nn.Module:
    if model_name == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)
    if model_name == "advanced_resnet":
        return AdvancedResNetCNN(num_classes=num_classes)
    if model_name == "pretrained_efficientnet":
        return PretrainedEfficientNet(num_classes=num_classes, pretrained=pretrained)
    if model_name == "hybrid_effnet_swin":
        return HybridEffNetSwin(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown model name: {model_name}")
