'use client';

import { motion } from 'motion/react';
import { AlertTriangle, CheckCircle2 } from 'lucide-react';
import {
  formatMs,
  formatPercent,
  type ModelDescriptor,
  type ModelPredictionResult,
} from '@/lib/classifier-engine';

interface ModelPredictionCardProps {
  descriptor: ModelDescriptor;
  result: ModelPredictionResult | null;
  isLoading: boolean;
  hasDisagreement: boolean;
  consensusClassId: string | null;
}

export function ModelPredictionCard({
  descriptor,
  result,
  isLoading,
  hasDisagreement,
  consensusClassId,
}: ModelPredictionCardProps) {
  const isWinner = Boolean(result?.isHighestConfidence && !result?.isUncertain);
  const disagreesWithConsensus = Boolean(
    result &&
      hasDisagreement &&
      consensusClassId &&
      result.top1.classId !== consensusClassId &&
      !result.isUncertain
  );

  const borderClass = result?.isUncertain
    ? 'border-[var(--signal-warn)]'
    : isWinner
      ? 'border-[var(--accent-primary)] ring-1 ring-[var(--accent-primary)]/20'
      : 'border-[var(--border-hairline)]';

  return (
    <article
      data-testid={`model-card-${descriptor.id}`}
      className={`flex flex-col justify-between rounded-[var(--radius-lg)] border bg-[var(--surface-panel)] p-5 transition-colors ${borderClass}`}
    >
      <div>
        {/* Quiet unboxed metadata line */}
        <div className="flex items-center justify-between gap-2 text-xs text-[var(--ink-muted)]">
          <span className="font-mono tabular-nums">
            {descriptor.stageNumber} · {descriptor.inputSize}
          </span>
          {result && (
            <span className="font-mono tabular-nums text-[var(--ink-secondary)]">
              {formatMs(result.inferenceTimeMs)}
            </span>
          )}
        </div>

        <h3 className="mt-1.5 font-display text-lg font-semibold tracking-tight text-[var(--ink-primary)]">
          {descriptor.name}
        </h3>
        <p className="mt-0.5 text-xs text-[var(--ink-muted)]">
          {descriptor.architectureType}
        </p>

        {/* Status line (explicit text + icon, never color alone, never pills) */}
        <div className="mt-3 min-h-[20px]">
          {isWinner && (
            <div className="flex items-center gap-1.5 text-xs font-medium text-[var(--signal-nominal)]">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Highest confidence</span>
            </div>
          )}
          {!isWinner && disagreesWithConsensus && (
            <div className="flex items-center gap-1.5 text-xs font-medium text-[var(--signal-warn)]">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Disagrees with majority</span>
            </div>
          )}
          {result?.isUncertain && (
            <div className="flex items-center gap-1.5 text-xs font-medium text-[var(--signal-warn)]">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Below 40% confidence threshold</span>
            </div>
          )}
        </div>

        {/* Main Verdict Area */}
        <div className="mt-3 border-t border-[var(--border-hairline)] pt-4">
          {isLoading ? (
            <div className="space-y-3" aria-busy="true" aria-label={`Running ${descriptor.name}`}>
              <div className="h-7 w-3/4 animate-pulse rounded-[var(--radius-sm)] bg-[var(--surface-subtle)]" />
              <div className="h-4 w-1/3 animate-pulse rounded-[var(--radius-sm)] bg-[var(--surface-subtle)]" />
              <div className="space-y-2.5 pt-2">
                {[0, 1, 2, 3, 4].map((row) => (
                  <div
                    key={row}
                    className="h-5 w-full animate-pulse rounded-[var(--radius-sm)] bg-[var(--surface-subtle)]"
                  />
                ))}
              </div>
            </div>
          ) : result ? (
            <motion.div
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.2, ease: [0.16, 1, 0.3, 1] }}
            >
              {result.isUncertain ? (
                <div className="rounded-[var(--radius-md)] border border-[var(--signal-warn)]/40 bg-[var(--signal-warn-bg)] p-3">
                  <p className="text-sm font-semibold text-[var(--ink-primary)]">
                    Not sure / may not be one of the 101 foods
                  </p>
                  <p className="mt-1 text-xs text-[var(--ink-secondary)]">
                    Closest guess:{' '}
                    <span className="font-medium text-[var(--ink-primary)]">
                      {result.top1.label}
                    </span>{' '}
                    <span className="font-mono tabular-nums">
                      ({formatPercent(result.top1.confidence)})
                    </span>
                  </p>
                </div>
              ) : (
                <div className="flex items-baseline justify-between gap-2">
                  <p className="font-display text-xl font-semibold text-[var(--ink-primary)] truncate">
                    {result.top1.label}
                  </p>
                  <p className="font-mono text-xl font-semibold tabular-nums text-[var(--accent-primary)] shrink-0">
                    {formatPercent(result.top1.confidence)}
                  </p>
                </div>
              )}

              {/* Top-5 horizontal probability distribution */}
              <div className="mt-4 space-y-2.5">
                <p className="text-xs font-medium text-[var(--ink-muted)]">
                  Top-5 class probabilities
                </p>
                <ol className="space-y-2">
                  {result.top5.map((pred, index) => {
                    const barColor = result.isUncertain
                      ? 'bg-[var(--signal-warn)]'
                      : index === 0
                        ? 'bg-[var(--accent-primary)]'
                        : 'bg-[var(--border-strong)]';
                    return (
                      <li key={pred.classId} className="space-y-1">
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <span
                            className={`truncate ${
                              index === 0
                                ? 'font-medium text-[var(--ink-primary)]'
                                : 'text-[var(--ink-secondary)]'
                            }`}
                          >
                            {index + 1}. {pred.label}
                          </span>
                          <span className="font-mono tabular-nums text-[var(--ink-secondary)] shrink-0">
                            {formatPercent(pred.confidence)}
                          </span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-[var(--radius-sm)] bg-[var(--surface-subtle)]">
                          <motion.div
                            initial={{ scaleX: 0 }}
                            animate={{ scaleX: Math.max(0.02, pred.confidence) }}
                            transition={{ duration: 0.28, ease: [0.16, 1, 0.3, 1] }}
                            style={{ transformOrigin: 'left' }}
                            className={`h-full w-full ${barColor}`}
                          />
                        </div>
                      </li>
                    );
                  })}
                </ol>
              </div>
            </motion.div>
          ) : (
            <div className="space-y-2.5 py-2">
              <p className="text-sm leading-relaxed text-[var(--ink-secondary)]">
                {descriptor.plainSummary}
              </p>
              <p className="pt-2 font-mono text-xs tabular-nums text-[var(--ink-muted)]">
                Typical CPU speed: ~{descriptor.expectedCpuMs.toFixed(1)} ms
              </p>
            </div>
          )}
        </div>
      </div>

      <footer className="mt-5 border-t border-[var(--border-hairline)] pt-3 text-xs text-[var(--ink-muted)]">
        {descriptor.trainingMode}
      </footer>
    </article>
  );
}
