import { NextResponse } from 'next/server';
import { readFile } from 'node:fs/promises';
import path from 'node:path';

export interface ProjectFileItem {
  id: string;
  path: string;
  label: string;
  stage: string;
  language: string;
  summary: string;
  content: string;
}

const MANIFEST: Array<Omit<ProjectFileItem, 'content'>> = [
  {
    id: 'readme',
    path: 'README.md',
    label: 'README.md',
    stage: 'Guide & Setup',
    language: 'markdown',
    summary: 'Beginner-friendly explanation of all 4 models, Colab/Kaggle training commands, and local FastAPI run steps.',
  },
  {
    id: 'requirements',
    path: 'requirements.txt',
    label: 'requirements.txt',
    stage: 'Dependencies',
    language: 'text',
    summary: 'Minimal Python dependencies (PyTorch, timm, FastAPI, scikit-learn, pytorch-grad-cam).',
  },
  {
    id: 'config',
    path: 'src/config.py',
    label: 'src/config.py',
    stage: 'Shared Config',
    language: 'python',
    summary: 'Shared random seed (42), 10% stratified val ratio, 40% uncertainty threshold, and subset toggle.',
  },
  {
    id: 'dataset',
    path: 'src/dataset.py',
    label: 'src/dataset.py',
    stage: 'Data Pipeline',
    language: 'python',
    summary: 'Downloads Food-101, reads official train.txt/test.txt, builds stratified validation split and 128px/224px DataLoaders.',
  },
  {
    id: 'models',
    path: 'src/models.py',
    label: 'src/models.py',
    stage: 'Models 1–4',
    language: 'python',
    summary: 'BaselineCNN, AdvancedResNetCNN, PretrainedEfficientNet (2-stage), and HybridEffNetSwin fusion architecture.',
  },
  {
    id: 'train',
    path: 'src/train.py',
    label: 'src/train.py',
    stage: 'Training Loop',
    language: 'python',
    summary: 'Mixed precision (AMP), early stopping, best-weight checkpointing, OneCycle/Cosine LR, and --subset CLI flag.',
  },
  {
    id: 'evaluate',
    path: 'src/evaluate.py',
    label: 'src/evaluate.py',
    stage: 'Evaluation & Grad-CAM',
    language: 'python',
    summary: 'Computes Top-1/Top-5, macro P/R/F1, CPU/GPU latency, confusion pairs, Grad-CAM heatmaps, and results/metrics.json.',
  },
  {
    id: 'backend',
    path: 'backend/main.py',
    label: 'backend/main.py',
    stage: 'FastAPI Server',
    language: 'python',
    summary: 'Loads all 4 checkpoints once at startup and serves POST /predict and GET /metrics.',
  },
];

export async function GET() {
  const baseDir = path.join(process.cwd(), 'ml_project');
  const files: ProjectFileItem[] = [];

  for (const item of MANIFEST) {
    try {
      const content = await readFile(path.join(baseDir, item.path), 'utf-8');
      files.push({ ...item, content });
    } catch {
      files.push({ ...item, content: '# File unavailable in workspace.' });
    }
  }

  return NextResponse.json({ files }, { status: 200 });
}
