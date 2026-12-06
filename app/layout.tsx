import type { Metadata } from 'next';
import {
  Bricolage_Grotesque,
  Plus_Jakarta_Sans,
  IBM_Plex_Mono,
} from 'next/font/google';
import './globals.css';

const bricolage = Bricolage_Grotesque({
  subsets: ['latin'],
  weight: ['500', '600', '700'],
  variable: '--font-display',
  display: 'swap',
});

const plusJakarta = Plus_Jakarta_Sans({
  subsets: ['latin'],
  weight: ['400', '500', '600', '700'],
  variable: '--font-sans',
  display: 'swap',
});

const ibmPlexMono = IBM_Plex_Mono({
  subsets: ['latin'],
  weight: ['400', '500', '600'],
  variable: '--font-mono',
  display: 'swap',
});

export const metadata: Metadata = {
  title: 'Food-101 Four-Model Lab',
  description:
    'Compare four progressively sophisticated Food-101 image classifiers side by side, inspect benchmark curves and Grad-CAM attention, and run the complete PyTorch + FastAPI pipeline.',
  openGraph: {
    title: 'Food-101 Four-Model Lab',
    description:
      'Compare four progressively sophisticated Food-101 image classifiers side by side, inspect benchmark curves and Grad-CAM attention, and run the complete PyTorch + FastAPI pipeline.',
    type: 'website',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'Food-101 Four-Model Lab',
    description:
      'Compare four progressively sophisticated Food-101 image classifiers side by side, inspect benchmark curves and Grad-CAM attention, and run the complete PyTorch + FastAPI pipeline.',
  },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html
      lang="en"
      className={`${bricolage.variable} ${plusJakarta.variable} ${ibmPlexMono.variable}`}
    >
      <body
        suppressHydrationWarning
        className="font-sans antialiased bg-[var(--surface-canvas)] text-[var(--ink-primary)] selection:bg-[var(--accent-soft)] selection:text-[var(--ink-primary)]"
      >
        {children}
      </body>
    </html>
  );
}
