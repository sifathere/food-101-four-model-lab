'use client';

import { Upload } from 'lucide-react';

interface TopHeaderProps {
  onUploadAction: () => void;
}

export function TopHeader({ onUploadAction }: TopHeaderProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-[var(--border-hairline)] bg-[var(--surface-canvas)]/95 backdrop-blur-sm">
      <div className="mx-auto flex h-16 max-w-[1240px] items-center justify-between gap-8 px-4 sm:px-6 lg:px-8">
        <a
          href="#try-it"
          className="font-display text-lg font-semibold tracking-tight text-[var(--ink-primary)] whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] focus-visible:ring-offset-2 rounded-[var(--radius-sm)]"
        >
          Food-101 Model Lab
        </a>

        <nav
          aria-label="Primary sections"
          className="hidden md:flex items-center gap-7 text-sm font-medium text-[var(--ink-secondary)]"
        >
          <a
            href="#try-it"
            className="py-1 whitespace-nowrap shrink-0 transition-colors hover:text-[var(--ink-primary)] hover:underline underline-offset-4 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] rounded-[var(--radius-sm)]"
          >
            Try It
          </a>
          <a
            href="#benchmarks"
            className="py-1 whitespace-nowrap shrink-0 transition-colors hover:text-[var(--ink-primary)] hover:underline underline-offset-4 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] rounded-[var(--radius-sm)]"
          >
            Benchmarks
          </a>
          <a
            href="#error-analysis"
            className="py-1 whitespace-nowrap shrink-0 transition-colors hover:text-[var(--ink-primary)] hover:underline underline-offset-4 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] rounded-[var(--radius-sm)]"
          >
            Error Analysis
          </a>
          <a
            href="#pytorch-code"
            className="py-1 whitespace-nowrap shrink-0 transition-colors hover:text-[var(--ink-primary)] hover:underline underline-offset-4 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] rounded-[var(--radius-sm)]"
          >
            PyTorch Code
          </a>
        </nav>

        <button
          type="button"
          onClick={onUploadAction}
          className="inline-flex min-h-[40px] items-center gap-2 rounded-[var(--radius-md)] bg-[var(--accent-primary)] px-4 py-2 text-sm font-medium text-white whitespace-nowrap shrink-0 transition-colors hover:bg-[var(--accent-primary-hover)] active:translate-y-px focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent-primary)] focus-visible:ring-offset-2 cursor-pointer"
        >
          <Upload className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>Upload Photo</span>
        </button>
      </div>
    </header>
  );
}
