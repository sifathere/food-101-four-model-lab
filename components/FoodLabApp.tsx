'use client';

import { useEffect, useRef, useState } from 'react';
import type { BenchmarkDataset } from '@/lib/benchmark-data';
import { TopHeader } from './TopHeader';
import { InferenceWorkbench } from './InferenceWorkbench';
import { BenchmarkTable } from './BenchmarkTable';
import { BenchmarkCharts } from './BenchmarkCharts';
import { ErrorAnalysisSection } from './ErrorAnalysisSection';
import { ConclusionSection } from './ConclusionSection';
import { ProjectCodeExplorer } from './ProjectCodeExplorer';

interface FoodLabAppProps {
  initialBenchmarks: BenchmarkDataset;
}

export function FoodLabApp({ initialBenchmarks }: FoodLabAppProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarkDataset>(initialBenchmarks);

  useEffect(() => {
    let mounted = true;
    fetch('/api/metrics')
      .then((res) => (res.ok ? res.json() : null))
      .then((loaded: BenchmarkDataset | null) => {
        if (mounted && loaded && Array.isArray(loaded.models) && loaded.models.length > 0) {
          setBenchmarks(loaded);
        }
      })
      .catch(() => {
        // Keep initial SSR benchmark dataset
      });
    return () => {
      mounted = false;
    };
  }, []);

  const handleHeaderUpload = () => {
    const section = document.getElementById('try-it');
    section?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    fileInputRef.current?.click();
  };

  return (
    <div className="min-h-screen flex flex-col bg-[var(--surface-canvas)] text-[var(--ink-primary)]">
      <TopHeader onUploadAction={handleHeaderUpload} />

      <main className="flex-1">
        {/* Top Section: Try It */}
        <InferenceWorkbench fileInputRef={fileInputRef} />

        {/* Bottom Section: Model Comparison */}
        <section
          id="benchmarks"
          className="mx-auto max-w-[1240px] border-t border-[var(--border-hairline)] px-4 py-16 sm:px-6 lg:px-8"
        >
          <div className="max-w-2xl">
            <p className="text-xs font-medium text-[var(--ink-muted)]">
              Model Comparison · Official Food-101 Split
            </p>
            <h2 className="mt-1.5 font-display text-2xl sm:text-3xl font-semibold tracking-tight text-[var(--ink-primary)] [text-wrap:balance]">
              How architecture sophistication changes accuracy, size, and speed
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-[var(--ink-secondary)]">
              All four models share the same random seed (42), stratified 10% validation holdout,
              early stopping, and untouched 25,250-image official test split.
            </p>
          </div>

          <div className="mt-8 space-y-6">
            <BenchmarkTable data={benchmarks} />
            <BenchmarkCharts data={benchmarks} />
          </div>
        </section>

        {/* Confusion Matrix, Per-Class Accuracy, and Grad-CAM */}
        <ErrorAnalysisSection data={benchmarks} />

        {/* Honest Verdict & Recommendations */}
        <ConclusionSection />

        {/* Complete PyTorch + FastAPI Deliverable Codebase */}
        <ProjectCodeExplorer />
      </main>

      <footer className="border-t border-[var(--border-hairline)] bg-[var(--surface-panel)]">
        <div className="mx-auto flex max-w-[1240px] flex-col gap-2 px-4 py-6 text-xs text-[var(--ink-muted)] sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
          <span>Food-101 Four-Model Lab · PyTorch, timm &amp; FastAPI</span>
          <span>Dataset: ETH Zurich Food-101 (101 classes, 101,000 images)</span>
        </div>
      </footer>
    </div>
  );
}
