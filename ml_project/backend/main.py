"""
FastAPI backend that loads all four Food-101 PyTorch models ONCE at startup
and exposes:
  - POST /predict : accepts an uploaded image, returns all 4 models' top-5 predictions,
                    confidence scores, inference times (ms), agreement status, and <40% warnings.
  - GET  /metrics : returns results/metrics.json produced by src/evaluate.py.
"""

from contextlib import asynccontextmanager
import io
import json
from pathlib import Path
import sys
import time
from typing import Dict

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
from torchvision import transforms

# Allow importing shared src/ modules
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from config import CHECKPOINT_DIR, MODEL_CONFIGS, RESULTS_DIR, UNCERTAINTY_THRESHOLD  # noqa: E402
from models import build_model  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

LOADED_MODELS: Dict[str, dict] = {}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_eval_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load all 4 model checkpoints into memory once when the server boots."""
    for model_id, cfg in MODEL_CONFIGS.items():
        ckpt_path = CHECKPOINT_DIR / f"{model_id}.pt"
        if not ckpt_path.exists():
            print(f"[Warning] Missing checkpoint {ckpt_path}. Train it before serving.")
            continue

        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        class_names = ckpt["class_names"]
        model = build_model(model_id, num_classes=len(class_names), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.to(DEVICE).eval()

        LOADED_MODELS[model_id] = {
            "model": model,
            "class_names": class_names,
            "transform": make_eval_transform(cfg["img_size"]),
            "cfg": cfg,
        }
        print(f"[Loaded] {cfg['display_name']} ({len(class_names)} classes) on {DEVICE}")
    yield
    LOADED_MODELS.clear()


app = FastAPI(title="Food-101 Four-Model Classifier API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def format_label(class_id: str) -> str:
    return " ".join(part.capitalize() for part in class_id.split("_"))


@app.get("/metrics")
def get_metrics():
    metrics_path = RESULTS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="results/metrics.json not found. Run src/evaluate.py first.")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if not LOADED_MODELS:
        raise HTTPException(status_code=503, detail="No trained checkpoints loaded in checkpoints/*.pt")

    raw_bytes = await file.read()
    try:
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image file.") from exc

    results = []
    for idx, (model_id, entry) in enumerate(LOADED_MODELS.items(), start=1):
        tensor = entry["transform"](image).unsqueeze(0).to(DEVICE)

        start = time.perf_counter()
        with torch.no_grad():
            logits = entry["model"](tensor)
            probs = torch.softmax(logits, dim=1)[0]
            top_probs, top_indices = probs.topk(min(5, len(entry["class_names"])))
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)

        top5 = [
            {
                "classId": entry["class_names"][int(c_idx)],
                "label": format_label(entry["class_names"][int(c_idx)]),
                "confidence": round(float(prob), 4),
            }
            for prob, c_idx in zip(top_probs.cpu().tolist(), top_indices.cpu().tolist())
        ]

        results.append(
            {
                "modelId": model_id,
                "stageNumber": f"Model {idx}",
                "name": entry["cfg"]["display_name"],
                "architectureType": entry["cfg"]["type"],
                "inputSize": f"{entry['cfg']['img_size']} x {entry['cfg']['img_size']}",
                "top1": top5[0],
                "top5": top5,
                "inferenceTimeMs": elapsed_ms,
                "isUncertain": top5[0]["confidence"] < UNCERTAINTY_THRESHOLD,
                "isHighestConfidence": False,
            }
        )

    best = max(results, key=lambda r: r["top1"]["confidence"])
    best["isHighestConfidence"] = True

    top1_classes = [r["top1"]["classId"] for r in results]
    consensus = max(set(top1_classes), key=top1_classes.count)
    agreement_count = top1_classes.count(consensus)

    return {
        "source": "fastapi-local",
        "isLikelyFood101": not all(r["isUncertain"] for r in results),
        "uncertaintyThreshold": UNCERTAINTY_THRESHOLD,
        "highestConfidenceModelId": best["modelId"],
        "consensusClassId": consensus,
        "consensusLabel": format_label(consensus),
        "agreementCount": agreement_count,
        "hasDisagreement": len(set(top1_classes)) > 1,
        "allUncertain": all(r["isUncertain"] for r in results),
        "models": results,
    }
