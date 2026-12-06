'use client';

import { useState } from 'react';
import Image from 'next/image';
import { Eye } from 'lucide-react';
import { formatFoodLabel } from '@/lib/food101-classes';
import type { BenchmarkDataset } from '@/lib/benchmark-data';
import type { ModelId } from '@/lib/classifier-engine';

interface ErrorAnalysisSectionProps {
  data: BenchmarkDataset;
}

type GradCamLayer = 'original' | 'model3' | 'model4';

export function ErrorAnalysisSection({ data }: ErrorAnalysisSectionProps) {
  const [selectedModel, setSelectedModel] = useState<ModelId>('hybrid_effnet_swin');
  const [classView, setClassView] = useState<'worst' | 'best'>('worst');
  const [gradCamLayer, setGradCamLayer] = useState<GradCamLayer>('model4');
  const [hoveredCell, setHoveredCell] = useState<{
    trueLabel: string;
    predLabel: string;
    count: number;
  } | null>(null);

  const modelMetrics =
    data.models.find((m) => m.modelId === selectedModel) ?? data.models[0];
  const matrix = data.hardClassesSubmatrix.matrices[selectedModel];
  const labels = data.hardClassesSubmatrix.labels;

  return (
    <section
      id="error-analysis"
      className="mx-auto max-w-[1240px] border-t border-[var(--border-hairline)] px-4 py-16 sm:px-6 lg:px-8"
    >
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div className="max-w-2xl">
          <p className="text-xs font-medium text-[var(--ink-muted)]">
            Diagnostics · Confusion Matrix · Per-Class Accuracy · Grad-CAM
          </p>
          <h2 className="mt-1.5 font-display text-2xl sm:text-3xl font-semibold tracking-tight text-[var(--ink-primary)] [text-wrap:balance]">
            Where models get confused and what they look at
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-[var(--ink-secondary)]">
            Switch models below to watch off-diagonal errors shrink across the hardest visually
            overlapping dishes, then inspect Grad-CAM attention on borderline photos.
          </p>
        </div>

        {/* Shared Model Selector */}
        <div
          role="group"
          aria-label="Select model for error analysis"
          className="inline-flex flex-wrap items-center gap-1 rounded-[var(--radius-md)] bg-[var(--surface-subtle)] p-1 self-start sm:self-auto"
        >
          {data.models.map((m) => (
            <button
              key={m.modelId}
              type="button"
              onClick={() => setSelectedModel(m.modelId)}
              className={`min-h-[34px] rounded-[var(--radius-sm)] px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                selectedModel === m.modelId
                  ? 'bg-[var(--surface-panel)] text-[var(--ink-primary)] shadow-xs'
                  : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
              }`}
            >
              {m.stage}
            </button>
          ))}
        </div>
      </div>

      {/* Row 1: 6x6 Hardest-Classes Confusion Matrix + Best/Worst 10 Per-Class */}
      <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Confusion Matrix */}
        <div className="lg:col-span-7 rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h3 className="font-display text-base font-semibold text-[var(--ink-primary)]">
                Hardest-Classes Confusion Matrix — {modelMetrics.name}
              </h3>
              <p className="text-xs text-[var(--ink-muted)] mt-0.5">
                Rows = true dish, Columns = predicted dish (counts out of 250 test photos per class)
              </p>
            </div>
            <span className="font-mono text-xs tabular-nums text-[var(--ink-secondary)]">
              {hoveredCell
                ? `True ${formatFoodLabel(hoveredCell.trueLabel)} → Pred ${formatFoodLabel(
                    hoveredCell.predLabel
                  )}: ${hoveredCell.count}/250`
                : 'Hover any cell for counts'}
            </span>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[460px] border-separate border-spacing-1 text-xs">
              <thead>
                <tr>
                  <th className="p-1.5 text-left font-medium text-[var(--ink-muted)]">
                    True ↓ / Pred →
                  </th>
                  {labels.map((lbl) => (
                    <th
                      key={lbl}
                      className="p-1.5 text-center font-medium text-[var(--ink-secondary)] whitespace-nowrap"
                    >
                      {formatFoodLabel(lbl).split(' ')[0]}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {labels.map((rowLbl, rIdx) => (
                  <tr key={rowLbl}>
                    <th className="p-1.5 text-left font-medium text-[var(--ink-secondary)] whitespace-nowrap">
                      {formatFoodLabel(rowLbl)}
                    </th>
                    {matrix[rIdx].map((val, cIdx) => {
                      const isDiag = rIdx === cIdx;
                      const intensity = isDiag
                        ? Math.min(0.88, Math.max(0.14, val / 210))
                        : Math.min(0.75, val / 55);
                      const bgStyle = isDiag
                        ? { backgroundColor: `rgba(37, 99, 235, ${intensity.toFixed(2)})` }
                        : val > 0
                          ? { backgroundColor: `rgba(217, 119, 6, ${(intensity * 0.45).toFixed(2)})` }
                          : { backgroundColor: 'var(--surface-canvas)' };
                      const textClass =
                        isDiag && intensity > 0.48
                          ? 'text-white font-semibold'
                          : 'text-[var(--ink-primary)]';

                      return (
                        <td
                          key={`${rowLbl}-${labels[cIdx]}`}
                          style={bgStyle}
                          onMouseEnter={() =>
                            setHoveredCell({
                              trueLabel: rowLbl,
                              predLabel: labels[cIdx],
                              count: val,
                            })
                          }
                          onMouseLeave={() => setHoveredCell(null)}
                          className={`rounded-[var(--radius-sm)] py-2.5 text-center font-mono tabular-nums transition-opacity cursor-default ${textClass}`}
                        >
                          {val}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Best 10 / Worst 10 Per-Class Accuracy */}
        <div className="lg:col-span-5 rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-5">
          <div className="flex items-center justify-between gap-2">
            <h3 className="font-display text-base font-semibold text-[var(--ink-primary)]">
              Per-Class Accuracy
            </h3>
            <div className="inline-flex items-center gap-1 rounded-[var(--radius-md)] bg-[var(--surface-subtle)] p-1">
              <button
                type="button"
                onClick={() => setClassView('worst')}
                className={`rounded-[var(--radius-sm)] px-2.5 py-1 text-xs font-medium whitespace-nowrap cursor-pointer ${
                  classView === 'worst'
                    ? 'bg-[var(--surface-panel)] text-[var(--ink-primary)]'
                    : 'text-[var(--ink-secondary)]'
                }`}
              >
                Worst 10
              </button>
              <button
                type="button"
                onClick={() => setClassView('best')}
                className={`rounded-[var(--radius-sm)] px-2.5 py-1 text-xs font-medium whitespace-nowrap cursor-pointer ${
                  classView === 'best'
                    ? 'bg-[var(--surface-panel)] text-[var(--ink-primary)]'
                    : 'text-[var(--ink-secondary)]'
                }`}
              >
                Best 10
              </button>
            </div>
          </div>

          <p className="mt-1 text-xs text-[var(--ink-muted)]">
            {modelMetrics.name} ·{' '}
            {classView === 'worst'
              ? 'Hardest dishes with overlapping textures'
              : 'Distinctive shapes and colors'}
          </p>

          <ul className="mt-4 space-y-2.5">
            {(classView === 'worst'
              ? modelMetrics.worstClasses
              : modelMetrics.bestClasses
            ).map((entry) => (
              <li key={entry.classId} className="flex items-center gap-3 text-xs">
                <span className="w-36 truncate text-[var(--ink-primary)]">
                  {formatFoodLabel(entry.classId)}
                </span>
                <div className="h-2 flex-1 overflow-hidden rounded-[var(--radius-sm)] bg-[var(--surface-subtle)]">
                  <div
                    style={{ width: `${entry.accuracy}%` }}
                    className={`h-full ${
                      classView === 'worst'
                        ? 'bg-[var(--signal-warn)]'
                        : 'bg-[var(--signal-nominal)]'
                    }`}
                  />
                </div>
                <span className="w-12 text-right font-mono tabular-nums text-[var(--ink-secondary)]">
                  {entry.accuracy.toFixed(1)}%
                </span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {/* Row 2: 10 Most-Confused Pairs */}
      <div className="mt-6 rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] overflow-hidden">
        <div className="border-b border-[var(--border-hairline)] px-5 py-4">
          <h3 className="font-display text-base font-semibold text-[var(--ink-primary)]">
            10 Most-Confused Food-101 Class Pairs
          </h3>
          <p className="text-xs text-[var(--ink-muted)] mt-0.5">
            Recurring visual ambiguities observed across Food-101 test splits
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[680px] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] bg-[var(--surface-subtle)] text-xs font-medium text-[var(--ink-secondary)]">
                <th scope="col" className="px-5 py-2.5">True Class</th>
                <th scope="col" className="px-3 py-2.5">Confused With</th>
                <th scope="col" className="px-3 py-2.5 text-right">Error Rate</th>
                <th scope="col" className="px-5 py-2.5">Why It Happens</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)] text-xs">
              {data.mostConfusedPairs.map((pair) => (
                <tr key={`${pair.trueClass}-${pair.predictedClass}`}>
                  <td className="px-5 py-2.5 font-medium text-[var(--ink-primary)] whitespace-nowrap">
                    {formatFoodLabel(pair.trueClass)}
                  </td>
                  <td className="px-3 py-2.5 text-[var(--ink-secondary)] whitespace-nowrap">
                    {formatFoodLabel(pair.predictedClass)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono tabular-nums text-[var(--signal-warn)] whitespace-nowrap">
                    {pair.errorRatePct.toFixed(1)}%
                  </td>
                  <td className="px-5 py-2.5 text-[var(--ink-secondary)]">
                    {pair.whyItHappens}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Row 3: Grad-CAM Attention Comparison for Models 3 & 4 */}
      <div className="mt-6 rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-5">
        <div className="flex flex-col gap-3 border-b border-[var(--border-hairline)] pb-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="font-display text-base font-semibold text-[var(--ink-primary)]">
              Grad-CAM Explainability — Model 3 vs. Model 4
            </h3>
            <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
              Toggle heatmap layers to compare local CNN focus (EfficientNet-B0) against hybrid
              CNN + Swin-Tiny spatial attention
            </p>
          </div>
          <div className="inline-flex items-center gap-1 rounded-[var(--radius-md)] bg-[var(--surface-subtle)] p-1 self-start sm:self-auto">
            {(
              [
                { id: 'original', label: 'Original' },
                { id: 'model3', label: 'Model 3 Grad-CAM' },
                { id: 'model4', label: 'Model 4 Hybrid' },
              ] as const
            ).map((layer) => (
              <button
                key={layer.id}
                type="button"
                onClick={() => setGradCamLayer(layer.id)}
                className={`inline-flex min-h-[34px] items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                  gradCamLayer === layer.id
                    ? 'bg-[var(--surface-panel)] text-[var(--ink-primary)] shadow-xs'
                    : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                }`}
              >
                <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{layer.label}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-6 md:grid-cols-2">
          {data.gradCamCases.map((item) => {
            const activeFocus =
              gradCamLayer === 'model3'
                ? item.model3Focus
                : gradCamLayer === 'model4'
                  ? item.model4Focus
                  : null;

            return (
              <div
                key={item.id}
                className="flex flex-col gap-3 rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--surface-canvas)] p-4"
              >
                <div className="flex items-baseline justify-between gap-2 text-xs text-[var(--ink-muted)]">
                  <span>True: {formatFoodLabel(item.trueClass)}</span>
                  <span className="font-mono tabular-nums">
                    M3: {formatFoodLabel(item.model3Predicted)} ({Math.round(item.model3Confidence * 100)}%) ·
                    M4: {formatFoodLabel(item.model4Predicted)} ({Math.round(item.model4Confidence * 100)}%)
                  </span>
                </div>

                <div className="relative aspect-[4/3] w-full overflow-hidden rounded-[var(--radius-md)] bg-[var(--surface-subtle)]">
                  <Image
                    src={item.imagePath}
                    alt={item.title}
                    fill
                    sizes="(max-width: 768px) 100vw, 560px"
                    referrerPolicy="no-referrer"
                    className="object-cover"
                  />

                  {activeFocus && (
                    <svg
                      viewBox="0 0 100 75"
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-0 h-full w-full"
                    >
                      <defs>
                        <radialGradient id={`cam-${item.id}-${gradCamLayer}`}>
                          <stop offset="0%" stopColor="#ef4444" stopOpacity="0.68" />
                          <stop offset="48%" stopColor="#f59e0b" stopOpacity="0.45" />
                          <stop offset="82%" stopColor="#2563eb" stopOpacity="0.18" />
                          <stop offset="100%" stopColor="#2563eb" stopOpacity="0" />
                        </radialGradient>
                      </defs>
                      <ellipse
                        cx={activeFocus.x}
                        cy={activeFocus.y * 0.75}
                        rx={activeFocus.rx}
                        ry={activeFocus.ry * 0.75}
                        fill={`url(#cam-${item.id}-${gradCamLayer})`}
                      />
                    </svg>
                  )}

                  {activeFocus && (
                    <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/80 via-black/45 to-transparent px-3 py-2 text-xs text-white">
                      {activeFocus.label}
                    </div>
                  )}
                </div>

                <h4 className="font-display text-sm font-semibold text-[var(--ink-primary)]">
                  {item.title}
                </h4>
                <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">
                  {item.explanation}
                </p>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
