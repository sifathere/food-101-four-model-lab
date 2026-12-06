"""
Shared configuration for all 4 Food-101 models.
Keeping one config file guarantees every model uses the exact same random seed,
train/validation/test splits, and directory paths.
"""

from pathlib import Path
import random
import numpy as np
import torch

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
GRADCAM_DIR = RESULTS_DIR / "gradcam"

# Reproducibility
SEED = 42
VAL_RATIO = 0.10  # 10% stratified validation split held out from official train.txt
UNCERTAINTY_THRESHOLD = 0.40  # Below 40% confidence -> warn user "Not sure"

# Subset defaults for fast Google Colab / Kaggle experimentation
SUBSET_NUM_CLASSES = 25
SUBSET_MAX_TRAIN_PER_CLASS = 300
SUBSET_MAX_TEST_PER_CLASS = 100

# Model registry: input sizes & default hyperparameters
MODEL_CONFIGS = {
    "baseline_cnn": {
        "display_name": "Baseline CNN",
        "type": "From scratch (4-block ConvNet)",
        "img_size": 128,
        "batch_size": 128,
        "epochs": 25,
        "lr": 1e-3,
        "strong_aug": False,
        "label_smoothing": 0.0,
    },
    "advanced_resnet": {
        "display_name": "Advanced ResNet-Style CNN",
        "type": "From scratch (Residual + GAP)",
        "img_size": 128,
        "batch_size": 128,
        "epochs": 35,
        "lr": 2e-3,
        "strong_aug": True,
        "label_smoothing": 0.1,
    },
    "pretrained_efficientnet": {
        "display_name": "EfficientNet-B0",
        "type": "Transfer learning (ImageNet-1K)",
        "img_size": 224,
        "batch_size": 64,
        "stage1_epochs": 5,
        "stage2_epochs": 13,
        "stage1_lr": 1e-3,
        "stage2_lr": 1.5e-4,
        "strong_aug": True,
        "label_smoothing": 0.1,
    },
    "hybrid_effnet_swin": {
        "display_name": "EfficientNet + Swin-Tiny",
        "type": "Hybrid fusion (CNN + Vision Transformer)",
        "img_size": 224,
        "batch_size": 48,
        "stage1_epochs": 4,
        "stage2_epochs": 12,
        "stage1_lr": 8e-4,
        "stage2_lr": 8e-5,
        "strong_aug": True,
        "label_smoothing": 0.1,
    },
}


def seed_everything(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for fair comparisons."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
