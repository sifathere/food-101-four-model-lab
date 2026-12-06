'use client';

import type { BenchmarkDataset } from '@/lib/benchmark-data';

interface BenchmarkTableProps {
  data: BenchmarkDataset;
}

export function BenchmarkTable({ data }: BenchmarkTableProps) {
  const bestTop1 = Math.max(...data.models.map((m) => m.top1Accuracy));
  const bestF1 = Math.max(...data.models.map((m) => m.macroF1));
  const fastestCpu = Math.min(...data.models.map((m) => m.cpuLatencyMs));
  const smallestMb = Math.min(...data.models.map((m) => m.modelSizeMb));

  return (
    <div className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] overflow-hidden">
      <div className="border-b border-[var(--border-hairline)] px-5 py-4 flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between">
        <div>
          <h3 className="font-display text-lg font-semibold text-[var(--ink-primary)]">
            Shared Test-Set Metrics (All Four Models)
          </h3>
          <p className="text-xs text-[var(--ink-muted)] mt-0.5">{data.splitNote}</p>
        </div>
        <span className="font-mono text-xs text-[var(--ink-muted)]">
          {data.isReferenceEstimate ? 'Reference estimates · Food-101 full split' : 'Measured from results/metrics.json'}
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[820px] border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-[var(--border-hairline)] bg-[var(--surface-subtle)] text-xs font-medium text-[var(--ink-secondary)]">
              <th scope="col" className="px-5 py-3">Model</th>
              <th scope="col" className="px-3 py-3 text-right">Input</th>
              <th scope="col" className="px-3 py-3 text-right">Top-1 Acc</th>
              <th scope="col" className="px-3 py-3 text-right">Top-5 Acc</th>
              <th scope="col" className="px-3 py-3 text-right">Macro P / R / F1</th>
              <th scope="col" className="px-3 py-3 text-right">Size (MB)</th>
              <th scope="col" className="px-3 py-3 text-right">Params</th>
              <th scope="col" className="px-3 py-3 text-right">CPU / GPU</th>
              <th scope="col" className="px-5 py-3 text-right">Train (T4)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-hairline)]">
            {data.models.map((model) => (
              <tr
                key={model.modelId}
                className="transition-colors hover:bg-[var(--surface-canvas)]"
              >
                <td className="px-5 py-3.5">
                  <div className="font-medium text-[var(--ink-primary)]">
                    {model.stage}: {model.name}
                  </div>
                  <div className="text-xs text-[var(--ink-muted)]">{model.family}</div>
                </td>
                <td className="px-3 py-3.5 text-right font-mono text-xs tabular-nums text-[var(--ink-secondary)]">
                  {model.inputResolution}
                </td>
                <td
                  className={`px-3 py-3.5 text-right font-mono tabular-nums ${
                    model.top1Accuracy === bestTop1
                      ? 'font-semibold text-[var(--signal-nominal)]'
                      : 'text-[var(--ink-primary)]'
                  }`}
                >
                  {model.top1Accuracy.toFixed(1)}%
                </td>
                <td className="px-3 py-3.5 text-right font-mono tabular-nums text-[var(--ink-secondary)]">
                  {model.top5Accuracy.toFixed(1)}%
                </td>
                <td
                  className={`px-3 py-3.5 text-right font-mono text-xs tabular-nums ${
                    model.macroF1 === bestF1
                      ? 'font-semibold text-[var(--ink-primary)]'
                      : 'text-[var(--ink-secondary)]'
                  }`}
                >
                  {model.macroPrecision.toFixed(1)} / {model.macroRecall.toFixed(1)} /{' '}
                  {model.macroF1.toFixed(1)}
                </td>
                <td
                  className={`px-3 py-3.5 text-right font-mono tabular-nums ${
                    model.modelSizeMb === smallestMb
                      ? 'font-semibold text-[var(--accent-primary)]'
                      : 'text-[var(--ink-secondary)]'
                  }`}
                >
                  {model.modelSizeMb.toFixed(1)} MB
                </td>
                <td className="px-3 py-3.5 text-right font-mono tabular-nums text-[var(--ink-secondary)]">
                  {model.paramsMillions.toFixed(2)}M
                </td>
                <td
                  className={`px-3 py-3.5 text-right font-mono text-xs tabular-nums ${
                    model.cpuLatencyMs === fastestCpu
                      ? 'font-semibold text-[var(--accent-primary)]'
                      : 'text-[var(--ink-secondary)]'
                  }`}
                >
                  {model.cpuLatencyMs.toFixed(1)} / {model.gpuLatencyMs.toFixed(1)} ms
                </td>
                <td className="px-5 py-3.5 text-right font-mono text-xs tabular-nums text-[var(--ink-secondary)]">
                  ~{model.trainingTimeMin} min
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {data.isReferenceEstimate && (
        <div className="border-t border-[var(--border-hairline)] bg-[var(--surface-canvas)] px-5 py-3 text-xs text-[var(--ink-secondary)]">
          <strong className="font-semibold text-[var(--ink-primary)]">Estimate note:</strong>{' '}
          {data.estimateDisclaimer}
        </div>
      )}
    </div>
  );
}
