'use client';

import { useState } from 'react';
import type { BenchmarkDataset, ModelBenchmarkMetrics } from '@/lib/benchmark-data';
import type { ModelId } from '@/lib/classifier-engine';

type ChartTab = 'accuracy' | 'tradeoff' | 'curves';
type TradeoffX = 'size' | 'cpu';
type CurveMetric = 'acc' | 'loss';

const MODEL_COLORS: Record<ModelId, string> = {
  baseline_cnn: '#64748b',
  advanced_resnet: '#0f766e',
  pretrained_efficientnet: '#2563eb',
  hybrid_effnet_swin: '#1d4ed8',
};

interface BenchmarkChartsProps {
  data: BenchmarkDataset;
}

export function BenchmarkCharts({ data }: BenchmarkChartsProps) {
  const [activeTab, setActiveTab] = useState<ChartTab>('accuracy');
  const [tradeoffX, setTradeoffX] = useState<TradeoffX>('size');
  const [curveMetric, setCurveMetric] = useState<CurveMetric>('acc');
  const [selectedCurveModel, setSelectedCurveModel] = useState<ModelId>('hybrid_effnet_swin');

  const activeCurveData: ModelBenchmarkMetrics =
    data.models.find((m) => m.modelId === selectedCurveModel) ?? data.models[0];

  return (
    <div className="rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-5">
      <div className="flex flex-col gap-3 border-b border-[var(--border-hairline)] pb-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h3 className="font-display text-lg font-semibold text-[var(--ink-primary)]">
            Visual Trade-Offs &amp; Learning Curves
          </h3>
          <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
            Inspect how transfer learning and hybrid fusion shift accuracy, size, speed, and overfitting
          </p>
        </div>

        {/* Interactive segmented control */}
        <div
          role="tablist"
          aria-label="Benchmark chart views"
          className="inline-flex items-center gap-1 rounded-[var(--radius-md)] bg-[var(--surface-subtle)] p-1 self-start sm:self-auto"
        >
          {(
            [
              { id: 'accuracy', label: 'Accuracy Bars' },
              { id: 'tradeoff', label: 'Size & Speed' },
              { id: 'curves', label: 'Training Curves' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={activeTab === tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`min-h-[34px] rounded-[var(--radius-sm)] px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] cursor-pointer ${
                activeTab === tab.id
                  ? 'bg-[var(--surface-panel)] text-[var(--ink-primary)] shadow-xs'
                  : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* Tab 1: Top-1 vs Top-5 Accuracy Bar Chart */}
      {activeTab === 'accuracy' && (
        <div className="mt-5" role="tabpanel" aria-label="Accuracy bar chart">
          <div className="flex flex-wrap items-center gap-5 text-xs text-[var(--ink-secondary)] mb-4">
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-[2px] bg-[var(--accent-primary)]" />
              Top-1 Accuracy (exact first guess)
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-[2px] bg-[var(--border-strong)]" />
              Top-5 Accuracy (correct dish in top 5)
            </span>
          </div>

          <div className="space-y-4">
            {data.models.map((m) => (
              <div key={m.modelId} className="grid grid-cols-1 gap-2 sm:grid-cols-12 sm:items-center">
                <div className="sm:col-span-3">
                  <p className="text-sm font-medium text-[var(--ink-primary)]">
                    {m.stage}: {m.shortName}
                  </p>
                  <p className="text-xs text-[var(--ink-muted)]">{m.inputResolution}</p>
                </div>
                <div className="sm:col-span-9 space-y-1.5">
                  <div className="flex items-center gap-3">
                    <div className="h-3.5 flex-1 overflow-hidden rounded-[var(--radius-sm)] bg-[var(--surface-subtle)]">
                      <div
                        style={{ width: `${m.top1Accuracy}%` }}
                        className="h-full bg-[var(--accent-primary)] transition-all duration-300"
                      />
                    </div>
                    <span className="w-16 text-right font-mono text-xs font-semibold tabular-nums text-[var(--ink-primary)]">
                      {m.top1Accuracy.toFixed(1)}%
                    </span>
                  </div>
                  <div className="flex items-center gap-3">
                    <div className="h-2.5 flex-1 overflow-hidden rounded-[var(--radius-sm)] bg-[var(--surface-subtle)]">
                      <div
                        style={{ width: `${m.top5Accuracy}%` }}
                        className="h-full bg-[var(--border-strong)] transition-all duration-300"
                      />
                    </div>
                    <span className="w-16 text-right font-mono text-xs tabular-nums text-[var(--ink-muted)]">
                      {m.top5Accuracy.toFixed(1)}%
                    </span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Tab 2: Accuracy vs Model Size / CPU Speed Trade-off Scatter */}
      {activeTab === 'tradeoff' && (
        <div className="mt-5" role="tabpanel" aria-label="Accuracy vs size and speed trade-off">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <p className="text-xs text-[var(--ink-secondary)]">
              Upper-left is ideal: higher accuracy with smaller footprint or faster CPU speed.
            </p>
            <div className="inline-flex items-center gap-1 rounded-[var(--radius-md)] bg-[var(--surface-subtle)] p-1">
              <button
                type="button"
                onClick={() => setTradeoffX('size')}
                className={`rounded-[var(--radius-sm)] px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                  tradeoffX === 'size'
                    ? 'bg-[var(--surface-panel)] text-[var(--ink-primary)]'
                    : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                }`}
              >
                X: Model Size (MB)
              </button>
              <button
                type="button"
                onClick={() => setTradeoffX('cpu')}
                className={`rounded-[var(--radius-sm)] px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                  tradeoffX === 'cpu'
                    ? 'bg-[var(--surface-panel)] text-[var(--ink-primary)]'
                    : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                }`}
              >
                X: CPU Latency (ms)
              </button>
            </div>
          </div>

          <div className="w-full overflow-x-auto">
            <svg
              viewBox="0 0 680 300"
              role="img"
              aria-label={`Scatter plot of Top-1 Accuracy versus ${
                tradeoffX === 'size' ? 'Model Size in MB' : 'CPU Latency in ms'
              }`}
              className="h-auto w-full min-w-[540px]"
            >
              {/* Grid lines */}
              {[40, 55, 70, 85, 100].map((accTick) => {
                const y = 250 - ((accTick - 35) / 65) * 210;
                return (
                  <g key={accTick}>
                    <line
                      x1="64"
                      y1={y}
                      x2="640"
                      y2={y}
                      stroke="var(--border-hairline)"
                      strokeWidth="1"
                    />
                    <text
                      x="54"
                      y={y + 4}
                      textAnchor="end"
                      className="fill-[var(--ink-muted)] font-mono text-[11px]"
                    >
                      {accTick}%
                    </text>
                  </g>
                );
              })}

              {/* X-axis ticks */}
              {(tradeoffX === 'size' ? [0, 35, 70, 105, 140] : [0, 30, 60, 90, 120]).map(
                (xTick) => {
                  const maxX = tradeoffX === 'size' ? 140 : 120;
                  const x = 64 + (xTick / maxX) * 560;
                  return (
                    <g key={xTick}>
                      <line
                        x1={x}
                        y1="35"
                        x2={x}
                        y2="250"
                        stroke="var(--border-hairline)"
                        strokeDasharray="3 3"
                        strokeWidth="1"
                      />
                      <text
                        x={x}
                        y="270"
                        textAnchor="middle"
                        className="fill-[var(--ink-muted)] font-mono text-[11px]"
                      >
                        {xTick}
                        {tradeoffX === 'size' ? ' MB' : ' ms'}
                      </text>
                    </g>
                  );
                }
              )}

              {/* Axes */}
              <line x1="64" y1="250" x2="640" y2="250" stroke="var(--border-strong)" strokeWidth="1" />
              <line x1="64" y1="35" x2="64" y2="250" stroke="var(--border-strong)" strokeWidth="1" />

              {/* Sweet spot callout around Model 3 */}
              <text
                x="636"
                y="24"
                textAnchor="end"
                className="fill-[var(--ink-muted)] font-mono text-[11px]"
              >
                Bubble radius proportional to parameter count
              </text>

              {/* Data points */}
              {data.models.map((m) => {
                const maxX = tradeoffX === 'size' ? 140 : 120;
                const xVal = tradeoffX === 'size' ? m.modelSizeMb : m.cpuLatencyMs;
                const cx = 64 + (xVal / maxX) * 560;
                const cy = 250 - ((m.top1Accuracy - 35) / 65) * 210;
                const radius = Math.max(7, Math.min(18, 6 + Math.sqrt(m.paramsMillions) * 2.1));
                const alignEnd = cx > 480;
                const labelX = alignEnd ? cx - radius - 8 : cx + radius + 8;

                return (
                  <g key={m.modelId}>
                    <circle
                      cx={cx}
                      cy={cy}
                      r={radius}
                      fill={MODEL_COLORS[m.modelId]}
                      fillOpacity={0.22}
                      stroke={MODEL_COLORS[m.modelId]}
                      strokeWidth="2"
                    />
                    <circle cx={cx} cy={cy} r="3" fill={MODEL_COLORS[m.modelId]} />
                    <text
                      x={labelX}
                      y={cy - 3}
                      textAnchor={alignEnd ? 'end' : 'start'}
                      className="fill-[var(--ink-primary)] text-[12px] font-semibold"
                    >
                      {m.stage}: {m.shortName}
                    </text>
                    <text
                      x={labelX}
                      y={cy + 12}
                      textAnchor={alignEnd ? 'end' : 'start'}
                      className="fill-[var(--ink-muted)] font-mono text-[10.5px]"
                    >
                      {m.top1Accuracy.toFixed(1)}% · {xVal.toFixed(1)}
                      {tradeoffX === 'size' ? ' MB' : ' ms'}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </div>
      )}

      {/* Tab 3: Training vs Validation Curves */}
      {activeTab === 'curves' && (
        <div className="mt-5" role="tabpanel" aria-label="Training and validation curves">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div className="flex flex-wrap items-center gap-1.5">
              {data.models.map((m) => (
                <button
                  key={m.modelId}
                  type="button"
                  onClick={() => setSelectedCurveModel(m.modelId)}
                  className={`rounded-[var(--radius-sm)] border px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                    selectedCurveModel === m.modelId
                      ? 'border-[var(--accent-primary)] bg-[var(--accent-soft)] text-[var(--accent-primary)]'
                      : 'border-[var(--border-hairline)] bg-[var(--surface-canvas)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                  }`}
                >
                  {m.stage}: {m.shortName}
                </button>
              ))}
            </div>

            <div className="inline-flex items-center gap-1 rounded-[var(--radius-md)] bg-[var(--surface-subtle)] p-1">
              <button
                type="button"
                onClick={() => setCurveMetric('acc')}
                className={`rounded-[var(--radius-sm)] px-2.5 py-1 text-xs font-medium whitespace-nowrap cursor-pointer ${
                  curveMetric === 'acc'
                    ? 'bg-[var(--surface-panel)] text-[var(--ink-primary)]'
                    : 'text-[var(--ink-secondary)]'
                }`}
              >
                Accuracy (%)
              </button>
              <button
                type="button"
                onClick={() => setCurveMetric('loss')}
                className={`rounded-[var(--radius-sm)] px-2.5 py-1 text-xs font-medium whitespace-nowrap cursor-pointer ${
                  curveMetric === 'loss'
                    ? 'bg-[var(--surface-panel)] text-[var(--ink-primary)]'
                    : 'text-[var(--ink-secondary)]'
                }`}
              >
                Loss
              </button>
            </div>
          </div>

          <div className="flex items-center gap-5 text-xs text-[var(--ink-secondary)] mb-3">
            <span className="inline-flex items-center gap-2">
              <span className="h-0.5 w-5 bg-[var(--accent-primary)]" />
              Validation {curveMetric === 'acc' ? 'accuracy' : 'loss'} (solid)
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="h-0.5 w-5 border-t-2 border-dashed border-[var(--ink-muted)]" />
              Training {curveMetric === 'acc' ? 'accuracy' : 'loss'} (dashed)
            </span>
          </div>

          <div className="w-full overflow-x-auto">
            <CurveSvg model={activeCurveData} metric={curveMetric} />
          </div>
        </div>
      )}
    </div>
  );
}

function CurveSvg({
  model,
  metric,
}: {
  model: ModelBenchmarkMetrics;
  metric: CurveMetric;
}) {
  const pts = model.trainingCurves;
  const maxEpoch = pts[pts.length - 1]?.epoch ?? 25;
  const minEpoch = pts[0]?.epoch ?? 1;
  const yMin = metric === 'acc' ? 0 : 0;
  const yMax = metric === 'acc' ? 100 : 4.2;

  const mapX = (ep: number) =>
    64 + ((ep - minEpoch) / Math.max(1, maxEpoch - minEpoch)) * 560;
  const mapY = (val: number) => 240 - ((val - yMin) / (yMax - yMin)) * 205;

  const trainPath = pts
    .map(
      (p, i) =>
        `${i === 0 ? 'M' : 'L'} ${mapX(p.epoch).toFixed(1)} ${mapY(
          metric === 'acc' ? p.trainAcc : p.trainLoss
        ).toFixed(1)}`
    )
    .join(' ');
  const valPath = pts
    .map(
      (p, i) =>
        `${i === 0 ? 'M' : 'L'} ${mapX(p.epoch).toFixed(1)} ${mapY(
          metric === 'acc' ? p.valAcc : p.valLoss
        ).toFixed(1)}`
    )
    .join(' ');

  const yTicks = metric === 'acc' ? [0, 25, 50, 75, 100] : [0, 1.0, 2.0, 3.0, 4.0];

  return (
    <svg
      viewBox="0 0 680 280"
      role="img"
      aria-label={`${model.name} training and validation ${metric === 'acc' ? 'accuracy' : 'loss'} curves`}
      className="h-auto w-full min-w-[540px]"
    >
      {yTicks.map((t) => {
        const y = mapY(t);
        return (
          <g key={t}>
            <line x1="64" y1={y} x2="632" y2={y} stroke="var(--border-hairline)" strokeWidth="1" />
            <text
              x="54"
              y={y + 4}
              textAnchor="end"
              className="fill-[var(--ink-muted)] font-mono text-[11px]"
            >
              {metric === 'acc' ? `${t}%` : t.toFixed(1)}
            </text>
          </g>
        );
      })}

      <line x1="64" y1="240" x2="632" y2="240" stroke="var(--border-strong)" strokeWidth="1" />
      <line x1="64" y1="35" x2="64" y2="240" stroke="var(--border-strong)" strokeWidth="1" />

      <path
        d={trainPath}
        fill="none"
        stroke="var(--ink-muted)"
        strokeWidth="2"
        strokeDasharray="5 4"
      />
      <path d={valPath} fill="none" stroke="var(--accent-primary)" strokeWidth="2.5" />

      {pts.map((p) => {
        const x = mapX(p.epoch);
        const yVal = mapY(metric === 'acc' ? p.valAcc : p.valLoss);
        const yTr = mapY(metric === 'acc' ? p.trainAcc : p.trainLoss);
        return (
          <g key={p.epoch}>
            <circle cx={x} cy={yTr} r="3" fill="var(--ink-muted)" />
            <circle cx={x} cy={yVal} r="4" fill="var(--accent-primary)" />
            <text
              x={x}
              y="260"
              textAnchor="middle"
              className="fill-[var(--ink-muted)] font-mono text-[11px]"
            >
              Ep {p.epoch}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
