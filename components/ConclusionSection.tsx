'use client';

export function ConclusionSection() {
  return (
    <section
      aria-labelledby="conclusion-heading"
      className="mx-auto max-w-[1240px] border-t border-[var(--border-hairline)] px-4 py-16 sm:px-6 lg:px-8"
    >
      <div className="max-w-2xl">
        <p className="text-xs font-medium text-[var(--ink-muted)]">
          Practical Verdict · Plain-English Summary
        </p>
        <h2
          id="conclusion-heading"
          className="mt-1.5 font-display text-2xl sm:text-3xl font-semibold tracking-tight text-[var(--ink-primary)] [text-wrap:balance]"
        >
          Which model should you choose — and can it actually detect your food?
        </h2>
      </div>

      {/* Asymmetric editorial layout (not 3 generic equal icon cards) */}
      <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-5 flex flex-col justify-between gap-6 rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-6">
          <div>
            <p className="text-xs font-medium text-[var(--ink-muted)]">
              01. Best overall accuracy
            </p>
            <h3 className="mt-1 font-display text-xl font-semibold text-[var(--ink-primary)]">
              Model 4: EfficientNet-B0 + Swin-Tiny Hybrid
            </h3>
            <p className="mt-2 text-sm leading-relaxed text-[var(--ink-secondary)]">
              Combining a local CNN texture branch with a Vision Transformer global-context branch
              yields the strongest estimated Top-1 accuracy (~87.9%) and the fewest errors on
              fine-grained dishes like filet mignon vs. steak. Use it on a server or GPU where a
              126 MB checkpoint and ~96 ms CPU latency are acceptable.
            </p>
          </div>

          <div className="border-t border-[var(--border-hairline)] pt-5">
            <p className="text-xs font-medium text-[var(--ink-muted)]">
              02. Best for mobile and low-power laptops
            </p>
            <h3 className="mt-1 font-display text-xl font-semibold text-[var(--ink-primary)]">
              Model 3: Pre-trained EfficientNet-B0
            </h3>
            <p className="mt-2 text-sm leading-relaxed text-[var(--ink-secondary)]">
              At just 16.4 MB and 4.1M parameters, EfficientNet-B0 delivers ~82.6% estimated Top-1
              accuracy—nearly 35 percentage points above Model 1—while staying light enough for
              mobile apps, browser ONNX exports, and fast laptop CPU inference (~41.5 ms).
            </p>
          </div>
        </div>

        <div className="lg:col-span-7 rounded-[var(--radius-lg)] border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-6">
          <p className="text-xs font-medium text-[var(--ink-muted)]">
            03. Honest limitations
          </p>
          <h3 className="mt-1 font-display text-xl font-semibold text-[var(--ink-primary)]">
            Can it detect or not? Where each model succeeds and fails
          </h3>

          <dl className="mt-5 divide-y divide-[var(--border-hairline)] text-sm">
            <div className="pb-4">
              <dt className="font-semibold text-[var(--ink-primary)]">
                Where all models succeed
              </dt>
              <dd className="mt-1 leading-relaxed text-[var(--ink-secondary)]">
                Well-lit, single-dish photos with distinct shapes or colors—such as{' '}
                <span className="font-mono text-xs text-[var(--ink-primary)]">edamame</span>,{' '}
                <span className="font-mono text-xs text-[var(--ink-primary)]">macarons</span>,{' '}
                <span className="font-mono text-xs text-[var(--ink-primary)]">ramen</span>,{' '}
                <span className="font-mono text-xs text-[var(--ink-primary)]">sushi</span>, and{' '}
                <span className="font-mono text-xs text-[var(--ink-primary)]">pizza</span>.
                Even the 128×128 Baseline CNN reaches 70%+ on these classes.
              </dd>
            </div>

            <div className="py-4">
              <dt className="font-semibold text-[var(--ink-primary)]">
                Where visually similar dishes trip them up
              </dt>
              <dd className="mt-1 leading-relaxed text-[var(--ink-secondary)]">
                Food-101 includes lookalike pairs such as{' '}
                <span className="font-mono text-xs text-[var(--ink-primary)]">
                  steak vs. filet_mignon vs. prime_rib
                </span>
                ,{' '}
                <span className="font-mono text-xs text-[var(--ink-primary)]">
                  ice_cream vs. frozen_yogurt
                </span>
                , and{' '}
                <span className="font-mono text-xs text-[var(--ink-primary)]">
                  apple_pie vs. bread_pudding
                </span>
                . Models 1 and 2 frequently confuse these because 128×128 crops lose fine texture.
                Models 3 and 4 cut these errors sharply but still miss in dim lighting or heavy
                sauces.
              </dd>
            </div>

            <div className="pt-4">
              <dt className="font-semibold text-[var(--ink-primary)]">
                Non-food photos and dishes outside the 101 classes
              </dt>
              <dd className="mt-1 leading-relaxed text-[var(--ink-secondary)]">
                A standard 101-class softmax layer must always assign 100% probability across its
                101 labels—even if you upload a coffee mug or a dish like biryani that is not in
                Food-101. That is why this site enforces a{' '}
                <strong className="font-semibold text-[var(--ink-primary)]">
                  40% confidence threshold
                </strong>
                : when top confidence stays below 40%, the UI warns{' '}
                <em>&ldquo;Not sure / may not be one of the 101 foods&rdquo;</em> instead of
                guessing blindly.
              </dd>
            </div>
          </dl>
        </div>
      </div>
    </section>
  );
}
