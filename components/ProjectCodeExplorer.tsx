'use client';

import { useEffect, useState } from 'react';
import { Check, Copy, Download, FileCode2, FolderTree } from 'lucide-react';
import type { ProjectFileItem } from '@/app/api/project-files/route';

const FOLDER_TREE = `ml_project/
├── README.md                  # Plain-English guide & Colab/local steps
├── requirements.txt           # PyTorch, timm, FastAPI, Grad-CAM
├── src/
│   ├── config.py              # Shared seed=42, subset toggle, hyperparams
│   ├── dataset.py             # Official split + 10% stratified val
│   ├── models.py              # Models 1–4 (CNN, ResNet, EffNet, Hybrid)
│   ├── train.py               # Mixed precision, early stopping, 2-stage FT
│   └── evaluate.py            # Shared test metrics + Grad-CAM -> metrics.json
└── backend/
    └── main.py                # FastAPI server (POST /predict, GET /metrics)`;

export function ProjectCodeExplorer() {
  const [files, setFiles] = useState<ProjectFileItem[]>([]);
  const [selectedId, setSelectedId] = useState<string>('models');
  const [isLoading, setIsLoading] = useState(true);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/api/project-files')
      .then((res) => res.json())
      .then((data: { files?: ProjectFileItem[] }) => {
        if (!active) return;
        const loaded = data.files ?? [];
        setFiles(loaded);
        if (loaded.length > 0 && !loaded.some((f) => f.id === 'models')) {
          setSelectedId(loaded[0].id);
        }
      })
      .catch(() => {
        if (active) setFiles([]);
      })
      .finally(() => {
        if (active) setIsLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const activeFile = files.find((f) => f.id === selectedId) ?? files[0] ?? null;

  const handleCopy = async () => {
    if (!activeFile) return;
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopiedId(activeFile.id);
      window.setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // Ignore clipboard failures in restricted frames
    }
  };

  const handleDownload = () => {
    if (!activeFile) return;
    const blob = new Blob([activeFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = activeFile.path.split('/').pop() || 'file.py';
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section
      id="pytorch-code"
      className="mx-auto max-w-[1240px] border-t border-[var(--border-hairline)] px-4 py-16 sm:px-6 lg:px-8"
    >
      <div className="max-w-3xl">
        <p className="text-xs font-medium text-[var(--ink-muted)]">
          Complete Reproducible Codebase · PyTorch + timm + FastAPI
        </p>
        <h2 className="mt-1.5 font-display text-2xl sm:text-3xl font-semibold tracking-tight text-[var(--ink-primary)] [text-wrap:balance]">
          Train all four models on free Google Colab or Kaggle GPU
        </h2>
        <p className="mt-2 text-sm leading-relaxed text-[var(--ink-secondary)]">
          Every training script, dataset loader, evaluation runner, and FastAPI server file is
          included in this repository under <span className="font-mono text-xs">ml_project/</span>.
          Use <span className="font-mono text-xs">--subset</span> for a 10-minute 25-class test run,
          or omit it to train on all 101,000 images.
        </p>
      </div>

      <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left 4 cols: Folder structure + file picker */}
        <div className="lg:col-span-4 flex flex-col gap-4">
          <div className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-4">
            <div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink-primary)]">
              <FolderTree className="h-4 w-4 text-[var(--ink-muted)]" aria-hidden="true" />
              <span>Project folder structure</span>
            </div>
            <pre className="mt-3 overflow-x-auto rounded-[var(--radius-md)] bg-[var(--surface-code)] p-3 font-mono text-[11px] leading-relaxed text-[var(--ink-secondary)]">
              {FOLDER_TREE}
            </pre>
          </div>

          <div className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-2">
            <p className="px-2.5 pt-1.5 pb-2 text-xs font-medium text-[var(--ink-muted)]">
              Select a deliverable file
            </p>
            <div className="space-y-1">
              {isLoading ? (
                <div className="space-y-1.5 p-2">
                  {[0, 1, 2, 3, 4].map((idx) => (
                    <div
                      key={idx}
                      className="h-10 animate-pulse rounded-[var(--radius-sm)] bg-[var(--surface-subtle)]"
                    />
                  ))}
                </div>
              ) : (
                files.map((file) => {
                  const isActive = activeFile?.id === file.id;
                  return (
                    <button
                      key={file.id}
                      type="button"
                      onClick={() => setSelectedId(file.id)}
                      className={`flex w-full items-center justify-between gap-2 rounded-[var(--radius-md)] px-3 py-2.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] cursor-pointer ${
                        isActive
                          ? 'bg-[var(--accent-soft)] text-[var(--accent-primary)]'
                          : 'text-[var(--ink-primary)] hover:bg-[var(--surface-subtle)]'
                      }`}
                    >
                      <span className="flex items-center gap-2 min-w-0">
                        <FileCode2 className="h-4 w-4 shrink-0 opacity-75" aria-hidden="true" />
                        <span className="font-mono text-xs font-medium truncate">
                          {file.path}
                        </span>
                      </span>
                      <span className="text-[11px] text-[var(--ink-muted)] whitespace-nowrap shrink-0">
                        {file.stage}
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </div>
        </div>

        {/* Right 8 cols: Code viewer */}
        <div className="lg:col-span-8 flex flex-col rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] overflow-hidden">
          {activeFile ? (
            <>
              <div className="flex flex-col gap-3 border-b border-[var(--border-hairline)] px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0">
                  <p className="font-mono text-sm font-semibold text-[var(--ink-primary)] truncate">
                    ml_project/{activeFile.path}
                  </p>
                  <p className="mt-0.5 text-xs text-[var(--ink-secondary)]">
                    {activeFile.summary}
                  </p>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={handleCopy}
                    className="inline-flex min-h-[36px] items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--surface-canvas)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] whitespace-nowrap transition-colors hover:bg-[var(--surface-subtle)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] cursor-pointer"
                  >
                    {copiedId === activeFile.id ? (
                      <>
                        <Check className="h-3.5 w-3.5 text-[var(--signal-nominal)]" aria-hidden="true" />
                        <span>Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>Copy File</span>
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={handleDownload}
                    className="inline-flex min-h-[36px] items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--surface-canvas)] px-3 py-1.5 text-xs font-medium text-[var(--ink-primary)] whitespace-nowrap transition-colors hover:bg-[var(--surface-subtle)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] cursor-pointer"
                  >
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Download</span>
                  </button>
                </div>
              </div>

              <div className="max-h-[560px] overflow-auto bg-[var(--surface-code)] p-5">
                <pre className="font-mono text-xs leading-relaxed text-[var(--ink-primary)] whitespace-pre">
                  <code>{activeFile.content}</code>
                </pre>
              </div>
            </>
          ) : (
            <div className="flex h-64 items-center justify-center text-sm text-[var(--ink-muted)]">
              Loading project files...
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
