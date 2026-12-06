"""
Unified training script for all 4 Food-101 models.
Features shared across every run:
  - Identical random seed & stratified 90/10 train/val split
  - Automatic mixed precision (FP16 on CUDA GPU) for faster Colab/Kaggle runs
  - Early stopping + best validation checkpoint saving
  - Two-stage transfer learning (freeze -> unfreeze) for Models 3 and 4

Example usage:
  python src/train.py --model baseline_cnn --subset
  python src/train.py --model hybrid_effnet_swin
"""

import argparse
import json
import time
import torch
import torch.nn as nn
from tqdm import tqdm

from config import CHECKPOINT_DIR, MODEL_CONFIGS, RESULTS_DIR, seed_everything
from dataset import get_dataloaders
from models import build_model


def run_epoch(model, loader, criterion, optimizer, scaler, device, is_train: bool):
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    use_amp = device.type == "cuda"

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False, desc="Train" if is_train else "Val"):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, (correct / total) * 100.0


def train_model(model_name: str, subset: bool = False, patience: int = 5):
    seed_everything()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cfg = MODEL_CONFIGS[model_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {cfg['display_name']} on {device} (subset={subset})")

    train_loader, val_loader, _, class_names = get_dataloaders(
        img_size=cfg["img_size"],
        batch_size=cfg["batch_size"],
        strong_aug=cfg["strong_aug"],
        subset=subset,
    )

    model = build_model(model_name, num_classes=len(class_names), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    history = []
    best_val_acc = 0.0
    no_improve = 0
    start_time = time.time()
    ckpt_path = CHECKPOINT_DIR / f"{model_name}.pt"

    # Two-stage schedule for pre-trained / hybrid models vs single-stage for from-scratch models
    if model_name in ("pretrained_efficientnet", "hybrid_effnet_swin"):
        stages = [
            ("Stage 1: Head only (backbone frozen)", cfg["stage1_epochs"], cfg["stage1_lr"], True),
            ("Stage 2: Fine-tune top layers", cfg["stage2_epochs"], cfg["stage2_lr"], False),
        ]
    else:
        stages = [("From-scratch training", cfg["epochs"], cfg["lr"], False)]

    global_epoch = 0
    for stage_label, epochs, lr, freeze_backbone in stages:
        print(f"\n--- {stage_label} ({epochs} epochs, lr={lr}) ---")
        if hasattr(model, "freeze_backbone"):
            if freeze_backbone:
                model.freeze_backbone()
            else:
                model.unfreeze_top_layers()

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

        if model_name == "advanced_resnet":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=1
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        for _ in range(epochs):
            global_epoch += 1
            tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, scaler, device, True)
            val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, scaler, device, False)
            scheduler.step()

            history.append(
                {
                    "epoch": global_epoch,
                    "trainAcc": round(tr_acc, 2),
                    "valAcc": round(val_acc, 2),
                    "trainLoss": round(tr_loss, 4),
                    "valLoss": round(val_loss, 4),
                }
            )
            print(
                f"Epoch {global_epoch:02d} | train_acc={tr_acc:.1f}% val_acc={val_acc:.1f}% "
                f"| train_loss={tr_loss:.3f} val_loss={val_loss:.3f}"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                no_improve = 0
                torch.save(
                    {
                        "model_name": model_name,
                        "class_names": class_names,
                        "img_size": cfg["img_size"],
                        "state_dict": model.state_dict(),
                        "best_val_acc": best_val_acc,
                    },
                    ckpt_path,
                )
            else:
                no_improve += 1
                if no_improve >= patience and not freeze_backbone:
                    print(f"Early stopping triggered after {patience} epochs without improvement.")
                    break

    elapsed_min = round((time.time() - start_time) / 60.0, 1)
    history_path = RESULTS_DIR / f"history_{model_name}.json"
    history_path.write_text(
        json.dumps(
            {
                "modelId": model_name,
                "trainingTimeMin": elapsed_min,
                "bestValAcc": round(best_val_acc, 2),
                "trainingCurves": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved best checkpoint -> {ckpt_path} ({best_val_acc:.2f}% val acc, {elapsed_min} min)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one of the 4 Food-101 models.")
    parser.add_argument("--model", required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--subset", action="store_true", help="Run fast 25-class subset mode for Colab")
    args = parser.parse_args()
    train_model(args.model, subset=args.subset)
