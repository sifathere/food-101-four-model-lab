"""
Food-101 Dataset & DataLoader pipeline.
- Downloads official ETH Zurich Food-101 (~5 GB) via torchvision if not present.
- Reads official meta/train.txt and meta/test.txt so the test split is never touched during tuning.
- Creates a stratified 10% validation set from train.txt using a fixed random seed.
- Supports quick subset mode (e.g. 25 classes, 300 train images/class) for Colab/Kaggle.
"""

from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

from config import (
    DATA_DIR,
    SEED,
    VAL_RATIO,
    SUBSET_NUM_CLASSES,
    SUBSET_MAX_TRAIN_PER_CLASS,
    SUBSET_MAX_TEST_PER_CLASS,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Food101ListDataset(Dataset):
    """Lightweight PyTorch Dataset backed by (image_path, class_index) pairs."""

    def __init__(self, samples: List[Tuple[Path, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def ensure_food101_downloaded(data_dir: Path = DATA_DIR) -> Path:
    """Download Food-101 once via torchvision if food-101/meta/train.txt does not exist."""
    root = data_dir / "food-101"
    if not (root / "meta" / "train.txt").exists():
        print("Downloading Food-101 (~5 GB) to", data_dir)
        datasets.Food101(root=str(data_dir), split="train", download=True)
    return root


def _read_split_file(
    food_root: Path,
    split_file: Path,
    class_to_idx: Dict[str, int],
    max_per_class: int | None = None,
) -> List[Tuple[Path, int]]:
    samples: List[Tuple[Path, int]] = []
    counts: Dict[int, int] = {}

    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            rel = line.strip()
            if not rel:
                continue
            class_name = rel.split("/")[0]
            if class_name not in class_to_idx:
                continue
            cls_idx = class_to_idx[class_name]
            if max_per_class is not None and counts.get(cls_idx, 0) >= max_per_class:
                continue
            img_path = food_root / "images" / f"{rel}.jpg"
            samples.append((img_path, cls_idx))
            counts[cls_idx] = counts.get(cls_idx, 0) + 1
    return samples


def build_transforms(img_size: int, strong_aug: bool):
    """
    Model 1 uses light augmentation (resize + horizontal flip).
    Models 2-4 use strong augmentation (RandomResizedCrop, rotation, ColorJitter).
    """
    if strong_aug:
        train_tf = transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    else:
        train_tf = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def get_dataloaders(
    img_size: int,
    batch_size: int,
    strong_aug: bool = False,
    subset: bool = False,
    num_workers: int = 2,
):
    """Return train_loader, val_loader, test_loader, and ordered class_names list."""
    food_root = ensure_food101_downloaded()
    classes_path = food_root / "meta" / "classes.txt"
    all_classes = [c.strip() for c in classes_path.read_text(encoding="utf-8").splitlines() if c.strip()]

    selected_classes = all_classes[:SUBSET_NUM_CLASSES] if subset else all_classes
    class_to_idx = {name: i for i, name in enumerate(selected_classes)}

    full_train = _read_split_file(
        food_root,
        food_root / "meta" / "train.txt",
        class_to_idx,
        max_per_class=SUBSET_MAX_TRAIN_PER_CLASS if subset else None,
    )
    test_samples = _read_split_file(
        food_root,
        food_root / "meta" / "test.txt",
        class_to_idx,
        max_per_class=SUBSET_MAX_TEST_PER_CLASS if subset else None,
    )

    # Stratified 10% holdout from official train.txt (same split for all 4 models)
    train_labels = [label for _, label in full_train]
    train_samples, val_samples = train_test_split(
        full_train,
        test_size=VAL_RATIO,
        random_state=SEED,
        stratify=train_labels,
    )

    train_tf, eval_tf = build_transforms(img_size=img_size, strong_aug=strong_aug)

    train_loader = DataLoader(
        Food101ListDataset(train_samples, transform=train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        Food101ListDataset(val_samples, transform=eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        Food101ListDataset(test_samples, transform=eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader, selected_classes
