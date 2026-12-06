# Food-101 Four-Model Image Classifier (PyTorch + FastAPI)

A beginner-friendly, reproducible machine learning project that trains **four progressively sophisticated neural networks** on the **Food-101** dataset (101 dishes, 101,000 images) and serves all four side-by-side through a FastAPI backend.

## Why PyTorch + `timm`?
We use **PyTorch** (with `torchvision` and `timm`) because:
1. It is the standard framework on Google Colab and Kaggle GPUs (pre-installed, zero setup friction).
2. Debugging shapes is straightforward—every tensor is a normal Python object.
3. `timm` gives one-line access to both **EfficientNet-B0** (Model 3) and **Swin-Tiny** (Model 4) with ImageNet pre-trained weights.

---

## Project Folder Structure

```text
ml_project/
├── README.md                  # Plain-English guide & Colab/local instructions
├── requirements.txt           # Python packages for training + FastAPI
├── src/
│   ├── config.py              # Shared seed, paths, quick-subset vs full mode
│   ├── dataset.py             # Official train/test split + 10% stratified val
│   ├── models.py              # All 4 models (Baseline, ResNet, EffNet, Hybrid)
│   ├── train.py               # Mixed-precision training, early stopping, checkpoints
│   └── evaluate.py            # Shared test-set metrics + Grad-CAM -> metrics.json
├── backend/
│   └── main.py                # FastAPI server (POST /predict, GET /metrics)
├── checkpoints/               # Saved best model weights (.pt)
└── results/
    ├── metrics.json           # Loaded automatically by the web UI
    └── gradcam/               # Saved Grad-CAM heatmaps for Models 3 & 4
```

---

## The Four Models (In Plain Words)

| Stage | Model | Input | How It Learns | Estimated Full Food-101 Top-1* |
| :--- | :--- | :--- | :--- | :--- |
| **Model 1** | Baseline CNN (4 blocks) | 128×128 | Starts with random weights. Learns basic color and edge filters from scratch. | ~45–52% (estimate) |
| **Model 2** | Advanced ResNet-Style CNN | 128×128 | Still from scratch, but adds residual skip connections, Global Average Pooling, strong augmentation, label smoothing, and OneCycleLR. | ~62–69% (estimate) |
| **Model 3** | Pre-trained EfficientNet-B0 | 224×224 | Transfer learning from 1.2M ImageNet photos. Stage 1 trains only the new head; Stage 2 gently unfreezes the top blocks. | ~80–84% (estimate) |
| **Model 4** | Hybrid EfficientNet + Swin-Tiny | 224×224 | Runs two distinct vision backbones in parallel: EfficientNet captures fine local textures (crust, sear, herbs) while Swin-Tiny captures global spatial layout (plate shape, layers). Their features are concatenated into a fusion head. | ~86–89% (estimate) |

*\*All accuracy ranges above are estimates based on standard Food-101 benchmarks, not guarantees. Your exact results depend on subset size, epochs, and GPU budget.*

---

## Step 1: Train on Free Google Colab or Kaggle GPU

You do **not** need a powerful PC. Open a free **T4 GPU** notebook on Google Colab or Kaggle:

```bash
# 1. Install dependencies (torch is already installed on Colab/Kaggle)
pip install timm fastapi uvicorn python-multipart scikit-learn matplotlib pytorch-grad-cam

# 2. Quick experiment first (~20 classes, 300 train images/class — runs in ~5-10 min!)
python src/train.py --model baseline_cnn --subset
python src/train.py --model advanced_resnet --subset
python src/train.py --model pretrained_efficientnet --subset
python src/train.py --model hybrid_effnet_swin --subset

# 3. Full Food-101 dataset (101 classes, 75,750 train / 25,250 test)
python src/train.py --model baseline_cnn
python src/train.py --model advanced_resnet
python src/train.py --model pretrained_efficientnet
python src/train.py --model hybrid_effnet_swin

# 4. Evaluate all 4 models on the untouched official test split & generate Grad-CAM
python src/evaluate.py
```

Download the generated `checkpoints/*.pt` files and `results/metrics.json` to your local machine.

---

## Step 2: Run the FastAPI Website Locally (CPU Friendly)

```bash
cd ml_project
pip install -r requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

- `GET http://localhost:8000/metrics` returns `results/metrics.json`.
- `POST http://localhost:8000/predict` accepts an uploaded image (`file`) and returns all four models' top-5 predictions, confidence scores, inference latency (ms), agreement status, and `<40%` uncertainty flags.
- To connect the Next.js frontend to your local FastAPI server, set `FASTAPI_BACKEND_URL=http://127.0.0.1:8000` in your environment.
