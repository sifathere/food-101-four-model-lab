"""
Shared test-set evaluation script for all 4 Food-101 models.
Computes on the untouched official test split:
  - Top-1 accuracy, Top-5 accuracy, macro Precision / Recall / F1
  - Inference time per image (ms, CPU and GPU)
  - Model size (MB) and parameter count
  - Confusion matrix, 10 most-confused class pairs, best 10 & worst 10 classes
  - Grad-CAM heatmaps on misclassified examples (for Models 3 and 4)
Writes everything into results/metrics.json so FastAPI and the web UI can load it.
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from config import CHECKPOINT_DIR, GRADCAM_DIR, MODEL_CONFIGS, RESULTS_DIR, seed_everything
from dataset import get_dataloaders
from models import build_model


@torch.no_grad()
def benchmark_latency_ms(model: torch.nn.Module, img_size: int, device: torch.device, runs: int = 30) -> float:
    model = model.to(device).eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    # Warm-up passes
    for _ in range(5):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(runs):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return round(((time.perf_counter() - start) / runs) * 1000.0, 2)


def generate_gradcam_for_misclassified(model, model_name: str, test_loader, class_names, device, max_images: int = 4):
    """Save Grad-CAM overlays on misclassified images for Models 3 & 4 when pytorch-grad-cam is installed."""
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from PIL import Image
    except ImportError:
        print("Skipping Grad-CAM image export (install grad-cam to enable).")
        return []

    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    target_layers = (
        [model.backbone.conv_head]
        if model_name == "pretrained_efficientnet"
        else [model.cnn_branch.conv_head]
    )
    cam = GradCAM(model=model, target_layers=target_layers)
    saved = []

    for images, labels in test_loader:
        images = images.to(device)
        with torch.no_grad():
            preds = model(images).argmax(dim=1).cpu()
        for i in range(len(labels)):
            if preds[i].item() != labels[i].item():
                grayscale_cam = cam(input_tensor=images[i : i + 1])[0]
                rgb = images[i].cpu().permute(1, 2, 0).numpy()
                rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-6)
                vis = show_cam_on_image(rgb.astype(np.float32), grayscale_cam, use_rgb=True)
                out_file = GRADCAM_DIR / f"{model_name}_err_{len(saved) + 1}.jpg"
                Image.fromarray(vis).save(out_file)
                saved.append(
                    {
                        "image": str(out_file.name),
                        "trueClass": class_names[labels[i].item()],
                        "predictedClass": class_names[preds[i].item()],
                    }
                )
                if len(saved) >= max_images:
                    return saved
    return saved


def evaluate_all(subset: bool = False):
    seed_everything()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary_models = []
    latest_confused_pairs = []

    for idx, (model_id, cfg) in enumerate(MODEL_CONFIGS.items(), start=1):
        ckpt_path = CHECKPOINT_DIR / f"{model_id}.pt"
        if not ckpt_path.exists():
            print(f"[Skip] Checkpoint not found: {ckpt_path}")
            continue

        ckpt = torch.load(ckpt_path, map_location="cpu")
        class_names = ckpt["class_names"]
        _, _, test_loader, _ = get_dataloaders(
            img_size=cfg["img_size"],
            batch_size=cfg["batch_size"],
            strong_aug=False,
            subset=subset,
        )

        model = build_model(model_id, num_classes=len(class_names), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()

        y_true, y_pred = [], []
        top5_correct = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                logits = model(images)
                top5 = logits.topk(min(5, len(class_names)), dim=1).indices.cpu()
                preds = top5[:, 0]

                y_true.extend(labels.numpy().tolist())
                y_pred.extend(preds.numpy().tolist())
                for row_idx, true_lbl in enumerate(labels):
                    if true_lbl in top5[row_idx]:
                        top5_correct += 1

        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        top1_acc = float((y_true_arr == y_pred_arr).mean() * 100.0)
        top5_acc = float((top5_correct / len(y_true)) * 100.0)
        prec, rec, f1, _ = precision_recall_fscore_support(y_true_arr, y_pred_arr, average="macro", zero_division=0)

        cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(len(class_names))))
        per_class = []
        for c_idx, cname in enumerate(class_names):
            total_c = cm[c_idx].sum()
            acc_c = float((cm[c_idx, c_idx] / total_c) * 100.0) if total_c > 0 else 0.0
            per_class.append({"classId": cname, "accuracy": round(acc_c, 1)})
        per_class_sorted = sorted(per_class, key=lambda x: x["accuracy"], reverse=True)

        # Extract 10 most-confused class pairs
        pairs = []
        for r in range(len(class_names)):
            row_sum = cm[r].sum()
            if row_sum == 0:
                continue
            for c in range(len(class_names)):
                if r != c and cm[r, c] > 0:
                    pairs.append(
                        {
                            "trueClass": class_names[r],
                            "predictedClass": class_names[c],
                            "errorRatePct": round(float(cm[r, c] / row_sum) * 100.0, 2),
                        }
                    )
        pairs.sort(key=lambda x: x["errorRatePct"], reverse=True)
        latest_confused_pairs = pairs[:10]

        cpu_ms = benchmark_latency_ms(model, cfg["img_size"], torch.device("cpu"))
        gpu_ms = benchmark_latency_ms(model, cfg["img_size"], device) if device.type == "cuda" else 0.0
        params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

        hist_path = RESULTS_DIR / f"history_{model_id}.json"
        hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else {}

        if model_id in ("pretrained_efficientnet", "hybrid_effnet_swin"):
            generate_gradcam_for_misclassified(model, model_id, test_loader, class_names, device)

        summary_models.append(
            {
                "modelId": model_id,
                "stage": f"Model {idx}",
                "name": cfg["display_name"],
                "family": cfg["type"],
                "inputResolution": f"{cfg['img_size']} x {cfg['img_size']}",
                "top1Accuracy": round(top1_acc, 2),
                "top5Accuracy": round(top5_acc, 2),
                "macroPrecision": round(float(prec) * 100.0, 2),
                "macroRecall": round(float(rec) * 100.0, 2),
                "macroF1": round(float(f1) * 100.0, 2),
                "cpuLatencyMs": cpu_ms,
                "gpuLatencyMs": gpu_ms,
                "modelSizeMb": size_mb,
                "paramsMillions": params_m,
                "trainingTimeMin": hist.get("trainingTimeMin", 0),
                "bestClasses": per_class_sorted[:10],
                "worstClasses": list(reversed(per_class_sorted[-10:])),
                "trainingCurves": hist.get("trainingCurves", []),
            }
        )

    out_path = RESULTS_DIR / "metrics.json"
    out_path.write_text(
        json.dumps(
            {
                "datasetName": "Food-101",
                "isReferenceEstimate": False,
                "models": summary_models,
                "mostConfusedPairs": latest_confused_pairs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved evaluation metrics -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate all 4 trained Food-101 models.")
    parser.add_argument("--subset", action="store_true", help="Evaluate on the 25-class subset")
    args = parser.parse_args()
    evaluate_all(subset=args.subset)
