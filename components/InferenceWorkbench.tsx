'use client';

import { useCallback, useRef, useState } from 'react';
import Image from 'next/image';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Loader2,
  Play,
  RotateCcw,
  Upload,
} from 'lucide-react';
import {
  MODEL_DESCRIPTORS,
  formatPercent,
  type PredictionResponse,
} from '@/lib/classifier-engine';
import { ModelPredictionCard } from './ModelPredictionCard';

export interface SamplePhoto {
  id: string;
  label: string;
  hint: string;
  src: string;
}

export const SAMPLE_PHOTOS: readonly SamplePhoto[] = [
  {
    id: 'ramen',
    label: 'Ramen',
    hint: 'Clear dish',
    src: '/samples/ramen.jpg',
  },
  {
    id: 'filet_mignon',
    label: 'Filet Mignon',
    hint: 'Steak lookalike',
    src: '/samples/filet_mignon.jpg',
  },
  {
    id: 'sushi',
    label: 'Sushi',
    hint: 'Distinct layout',
    src: '/samples/sushi.jpg',
  },
  {
    id: 'apple_pie',
    label: 'Apple Pie',
    hint: 'Lattice crust',
    src: '/samples/apple_pie.jpg',
  },
  {
    id: 'coffee_mug',
    label: 'Ceramic Mug',
    hint: 'Non-food test',
    src: '/samples/coffee_mug.jpg',
  },
] as const;

interface SelectedImageState {
  previewUrl: string;
  fileName: string;
  file: File | null;
  sampleSrc: string | null;
  isObjectUrl: boolean;
}

interface InferenceWorkbenchProps {
  fileInputRef: React.RefObject<HTMLInputElement | null>;
}

export function InferenceWorkbench({ fileInputRef }: InferenceWorkbenchProps) {
  const cameraInputRef = useRef<HTMLInputElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const [selected, setSelected] = useState<SelectedImageState | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);

  const revokePreviousUrl = useCallback((prev: SelectedImageState | null) => {
    if (prev?.isObjectUrl) {
      URL.revokeObjectURL(prev.previewUrl);
    }
  }, []);

  const cancelPendingRequest = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setIsLoading(false);
  }, []);

  const handleFileChosen = useCallback(
    (file: File | null) => {
      if (!file) return;
      if (!file.type.startsWith('image/')) {
        setErrorMessage('Please choose a valid JPEG, PNG, or WebP photo.');
        return;
      }
      if (file.size > 8 * 1024 * 1024) {
        setErrorMessage('Image is larger than 8 MB. Please upload a smaller photo.');
        return;
      }

      cancelPendingRequest();
      const objectUrl = URL.createObjectURL(file);
      setSelected((prev) => {
        revokePreviousUrl(prev);
        return {
          previewUrl: objectUrl,
          fileName: file.name,
          file,
          sampleSrc: null,
          isObjectUrl: true,
        };
      });
      setPrediction(null);
      setErrorMessage(null);
    },
    [cancelPendingRequest, revokePreviousUrl]
  );

  const handleSelectSample = useCallback(
    (sample: SamplePhoto) => {
      cancelPendingRequest();
      setSelected((prev) => {
        revokePreviousUrl(prev);
        return {
          previewUrl: sample.src,
          fileName: `${sample.id}.jpg`,
          file: null,
          sampleSrc: sample.src,
          isObjectUrl: false,
        };
      });
      setPrediction(null);
      setErrorMessage(null);
    },
    [cancelPendingRequest, revokePreviousUrl]
  );

  const handleReset = useCallback(() => {
    cancelPendingRequest();
    setSelected((prev) => {
      revokePreviousUrl(prev);
      return null;
    });
    setPrediction(null);
    setErrorMessage(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
    if (cameraInputRef.current) cameraInputRef.current.value = '';
  }, [cancelPendingRequest, fileInputRef, revokePreviousUrl]);

  const handleClassify = async () => {
    if (!selected) {
      setErrorMessage('Upload a food photo or select one of the sample images below first.');
      return;
    }

    cancelPendingRequest();
    const controller = new AbortController();
    abortRef.current = controller;
    setIsLoading(true);
    setErrorMessage(null);

    try {
      let fileToSend = selected.file;
      if (!fileToSend && selected.sampleSrc) {
        const imgRes = await fetch(selected.sampleSrc, { signal: controller.signal });
        if (!imgRes.ok) {
          throw new Error('Could not load the selected sample image.');
        }
        const blob = await imgRes.blob();
        fileToSend = new File([blob], selected.fileName, {
          type: blob.type || 'image/jpeg',
        });
      }

      if (!fileToSend) {
        throw new Error('No image file available to classify.');
      }

      const formData = new FormData();
      formData.append('file', fileToSend);

      const response = await fetch('/api/predict', {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });

      const payload = (await response.json()) as PredictionResponse & { error?: string };
      if (!response.ok) {
        throw new Error(payload.error || 'Classification request failed.');
      }

      if (abortRef.current === controller) {
        setPrediction(payload);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      setErrorMessage(
        err instanceof Error ? err.message : 'Unable to classify this image. Please try again.'
      );
    } finally {
      if (abortRef.current === controller) {
        setIsLoading(false);
        abortRef.current = null;
      }
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const dropped = e.dataTransfer.files?.[0] ?? null;
    handleFileChosen(dropped);
  };

  const winningModel = prediction?.models.find((m) => m.isHighestConfidence) ?? null;

  return (
    <section
      id="try-it"
      className="mx-auto max-w-[1240px] px-4 pt-10 pb-16 sm:px-6 lg:px-8"
    >
      {/* Compact Hero Header */}
      <div className="max-w-3xl">
        <p className="text-xs font-medium text-[var(--ink-muted)]">
          Food-101 · 101 Classes · Four Architectures Side by Side
        </p>
        <h1 className="mt-2 font-display text-[clamp(2rem,3.4vw,2.85rem)] font-semibold leading-[1.12] tracking-tight text-[var(--ink-primary)] [text-wrap:balance]">
          Compare four food classifiers from scratch to hybrid fusion
        </h1>
        <p className="mt-3 max-w-[65ch] text-base leading-relaxed text-[var(--ink-secondary)]">
          Upload a dish photo or use a test sample to see how a basic CNN, a custom ResNet, a
          pre-trained EfficientNet-B0, and an EfficientNet + Swin-Tiny hybrid behave on the exact
          same image.
        </p>
      </div>

      {/* Main Split Stage: Upload Controls + Consensus Verdict */}
      <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12 items-stretch">
        {/* Left 5 cols: Dropzone, Camera, Preview, Actions */}
        <div className="lg:col-span-5 flex flex-col justify-between rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-5">
          <div>
            <input
              ref={fileInputRef}
              id="food-image-upload"
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="sr-only"
              onChange={(e) => handleFileChosen(e.target.files?.[0] ?? null)}
            />
            <input
              ref={cameraInputRef}
              id="food-camera-capture"
              type="file"
              accept="image/*"
              capture="environment"
              className="sr-only"
              onChange={(e) => handleFileChosen(e.target.files?.[0] ?? null)}
            />

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              className={`relative overflow-hidden rounded-[var(--radius-md)] border border-dashed transition-colors ${
                isDragging
                  ? 'border-[var(--accent-primary)] bg-[var(--accent-soft)]'
                  : 'border-[var(--border-strong)] bg-[var(--surface-canvas)]'
              }`}
            >
              {selected ? (
                <div className="relative aspect-[4/3] w-full bg-[var(--surface-subtle)]">
                  {selected.isObjectUrl ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      src={selected.previewUrl}
                      alt={`Uploaded preview: ${selected.fileName}`}
                      referrerPolicy="no-referrer"
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <Image
                      src={selected.previewUrl}
                      alt={`Sample dish: ${selected.fileName}`}
                      fill
                      sizes="(max-width: 1024px) 100vw, 480px"
                      referrerPolicy="no-referrer"
                      className="object-cover"
                    />
                  )}
                  <div className="absolute inset-x-0 bottom-0 flex items-center justify-between gap-2 bg-gradient-to-t from-black/75 via-black/40 to-transparent px-3.5 py-2.5 text-xs text-white">
                    <span className="font-mono truncate">{selected.fileName}</span>
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="font-medium underline underline-offset-2 whitespace-nowrap shrink-0 hover:text-white/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white rounded-[var(--radius-sm)] cursor-pointer"
                    >
                      Change photo
                    </button>
                  </div>
                </div>
              ) : (
                <div className="flex aspect-[4/3] flex-col items-center justify-center px-5 text-center">
                  <Upload
                    className="h-7 w-7 text-[var(--ink-muted)]"
                    aria-hidden="true"
                  />
                  <p className="mt-3 text-sm font-medium text-[var(--ink-primary)]">
                    Drop a food photo here, or browse from device
                  </p>
                  <p className="mt-1 text-xs text-[var(--ink-muted)]">
                    JPEG, PNG, or WebP up to 8 MB · Works with phone camera
                  </p>
                  <div className="mt-4 flex flex-wrap items-center justify-center gap-2.5">
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="inline-flex min-h-[40px] items-center gap-2 rounded-[var(--radius-md)] border border-[var(--border-strong)] bg-[var(--surface-panel)] px-4 py-2 text-sm font-medium text-[var(--ink-primary)] whitespace-nowrap shrink-0 transition-colors hover:bg-[var(--surface-subtle)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] cursor-pointer"
                    >
                      <Upload className="h-4 w-4" aria-hidden="true" />
                      <span>Browse File</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => cameraInputRef.current?.click()}
                      className="inline-flex min-h-[40px] items-center gap-2 rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] px-4 py-2 text-sm font-medium text-[var(--ink-secondary)] whitespace-nowrap shrink-0 transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] cursor-pointer"
                    >
                      <Camera className="h-4 w-4" aria-hidden="true" />
                      <span>Use Camera</span>
                    </button>
                  </div>
                </div>
              )}
            </div>

            {errorMessage && (
              <div
                role="alert"
                className="mt-3 flex items-start gap-2 rounded-[var(--radius-md)] border border-[var(--signal-danger)]/40 bg-[var(--signal-danger-bg)] px-3 py-2.5 text-xs text-[var(--signal-danger)]"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{errorMessage}</span>
              </div>
            )}
          </div>

          {/* Primary Classify Action Bar */}
          <div className="mt-4 flex items-center gap-2.5">
            <button
              type="button"
              onClick={handleClassify}
              disabled={!selected || isLoading}
              className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-[var(--radius-md)] bg-[var(--accent-primary)] px-5 py-2.5 text-sm font-medium text-white whitespace-nowrap transition-colors hover:bg-[var(--accent-primary-hover)] disabled:cursor-not-allowed disabled:opacity-45 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] focus-visible:ring-offset-2 cursor-pointer"
            >
              {isLoading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  <span>Running 4 Models...</span>
                </>
              ) : (
                <>
                  <Play className="h-4 w-4" aria-hidden="true" />
                  <span>Classify Image</span>
                </>
              )}
            </button>
            <button
              type="button"
              onClick={handleReset}
              disabled={!selected && !prediction}
              aria-label="Clear selected image and results"
              className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] px-3.5 py-2.5 text-sm font-medium text-[var(--ink-secondary)] whitespace-nowrap shrink-0 transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink-primary)] disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] cursor-pointer"
            >
              <RotateCcw className="h-4 w-4" aria-hidden="true" />
              <span>Reset</span>
            </button>
          </div>
        </div>

        {/* Right 7 cols: Quick Sample Strip + Live Consensus / Disagreement / Guardrail Panel */}
        <div className="lg:col-span-7 flex flex-col justify-between gap-5 rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-5">
          {/* Quick Sample Test Strip */}
          <div>
            <div className="flex items-baseline justify-between gap-2">
              <h2 className="font-display text-base font-semibold text-[var(--ink-primary)]">
                Quick test samples
              </h2>
              <span className="text-xs text-[var(--ink-muted)]">
                Includes fine-grained and non-food checks
              </span>
            </div>
            <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-5">
              {SAMPLE_PHOTOS.map((sample) => {
                const isActive = selected?.sampleSrc === sample.src;
                return (
                  <button
                    key={sample.id}
                    type="button"
                    onClick={() => handleSelectSample(sample)}
                    className={`group flex flex-col overflow-hidden rounded-[var(--radius-md)] border text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] cursor-pointer ${
                      isActive
                        ? 'border-[var(--accent-primary)] bg-[var(--accent-soft)]'
                        : 'border-[var(--border-hairline)] bg-[var(--surface-canvas)] hover:border-[var(--border-strong)]'
                    }`}
                  >
                    <div className="relative aspect-[4/3] w-full overflow-hidden bg-[var(--surface-subtle)]">
                      <Image
                        src={sample.src}
                        alt={sample.label}
                        fill
                        sizes="160px"
                        referrerPolicy="no-referrer"
                        className="object-cover transition-transform duration-200 group-hover:scale-[1.03]"
                      />
                    </div>
                    <div className="px-2.5 py-2">
                      <p className="text-xs font-semibold text-[var(--ink-primary)] truncate">
                        {sample.label}
                      </p>
                      <p className="text-[11px] text-[var(--ink-muted)] truncate">
                        {sample.hint}
                      </p>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Consensus & Guardrail Readout */}
          <div className="border-t border-[var(--border-hairline)] pt-5">
            {isLoading ? (
              <div className="space-y-2.5" aria-live="polite">
                <p className="text-xs font-medium text-[var(--ink-muted)]">
                  Evaluating across 128×128 and 224×224 pipelines
                </p>
                <div className="h-6 w-2/3 animate-pulse rounded-[var(--radius-sm)] bg-[var(--surface-subtle)]" />
                <div className="h-4 w-5/6 animate-pulse rounded-[var(--radius-sm)] bg-[var(--surface-subtle)]" />
              </div>
            ) : prediction ? (
              <div data-testid="prediction-summary" aria-live="polite">
                {prediction.allUncertain ? (
                  <div className="rounded-[var(--radius-md)] border border-[var(--signal-warn)] bg-[var(--signal-warn-bg)] p-4">
                    <div className="flex items-center gap-2 text-sm font-semibold text-[var(--signal-warn)]">
                      <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
                      <span>Not sure — may not be one of the 101 foods</span>
                    </div>
                    <p className="mt-1.5 text-sm leading-relaxed text-[var(--ink-secondary)]">
                      Every model scored below the 40% confidence guardrail. {prediction.visualSummary}{' '}
                      Showing an explicit uncertainty warning prevents the site from forcing a
                      confident food label onto non-food photos.
                    </p>
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 text-xs font-medium">
                        {prediction.hasDisagreement ? (
                          <span className="inline-flex items-center gap-1.5 text-[var(--signal-warn)]">
                            <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                            <span>
                              Models disagree · {prediction.agreementCount}/4 chose{' '}
                              {prediction.consensusLabel}
                            </span>
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1.5 text-[var(--signal-nominal)]">
                            <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                            <span>All 4 models agree on {prediction.consensusLabel}</span>
                          </span>
                        )}
                      </div>
                      {winningModel && (
                        <span className="font-mono text-xs tabular-nums text-[var(--ink-muted)]">
                          Top call: {winningModel.name} ({formatPercent(winningModel.top1.confidence)})
                        </span>
                      )}
                    </div>

                    <p className="text-sm leading-relaxed text-[var(--ink-secondary)]">
                      {prediction.visualSummary}
                    </p>
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-4">
                <div>
                  <p className="text-xs font-medium text-[var(--ink-muted)]">
                    How this side-by-side comparison works
                  </p>
                  <p className="mt-1.5 text-sm leading-relaxed text-[var(--ink-secondary)]">
                    Pick a dish above or upload your own photo, then click{' '}
                    <strong className="font-semibold text-[var(--ink-primary)]">Classify Image</strong>.
                    All four architectures predict the top-5 Food-101 classes simultaneously. Try{' '}
                    <strong className="font-semibold text-[var(--ink-primary)]">Filet Mignon</strong>{' '}
                    to inspect fine-grained model disagreement, or{' '}
                    <strong className="font-semibold text-[var(--ink-primary)]">Ceramic Mug</strong>{' '}
                    to test the 40% out-of-distribution guardrail.
                  </p>
                </div>

                <dl className="grid grid-cols-2 gap-3 border-t border-[var(--border-hairline)] pt-4 sm:grid-cols-4 text-xs">
                  <div>
                    <dt className="font-mono text-[var(--ink-muted)]">Input sizes</dt>
                    <dd className="mt-0.5 font-medium text-[var(--ink-primary)]">128px &amp; 224px</dd>
                  </div>
                  <div>
                    <dt className="font-mono text-[var(--ink-muted)]">Classes</dt>
                    <dd className="mt-0.5 font-medium text-[var(--ink-primary)]">101 Food-101</dd>
                  </div>
                  <div>
                    <dt className="font-mono text-[var(--ink-muted)]">Guardrail</dt>
                    <dd className="mt-0.5 font-medium text-[var(--ink-primary)]">&lt; 40% flags unsure</dd>
                  </div>
                  <div>
                    <dt className="font-mono text-[var(--ink-muted)]">Local API</dt>
                    <dd className="mt-0.5 font-medium text-[var(--ink-primary)]">FastAPI compatible</dd>
                  </div>
                </dl>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Four Model Cards Side by Side (Stack on Mobile) */}
      <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
        {MODEL_DESCRIPTORS.map((descriptor) => {
          const result =
            prediction?.models.find((item) => item.modelId === descriptor.id) ?? null;
          return (
            <ModelPredictionCard
              key={descriptor.id}
              descriptor={descriptor}
              result={result}
              isLoading={isLoading}
              hasDisagreement={prediction?.hasDisagreement ?? false}
              consensusClassId={prediction?.consensusClassId ?? null}
            />
          );
        })}
      </div>
    </section>
  );
}
