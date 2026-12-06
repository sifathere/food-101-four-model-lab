import { NextResponse } from 'next/server';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { REFERENCE_BENCHMARKS } from '@/lib/benchmark-data';

export async function GET() {
  const fastApiBase = process.env.FASTAPI_BACKEND_URL?.trim();
  if (fastApiBase) {
    try {
      const upstream = await fetch(`${fastApiBase.replace(/\/$/, '')}/metrics`, {
        cache: 'no-store',
      });
      if (upstream.ok) {
        const data = await upstream.json();
        return NextResponse.json(data, { status: 200 });
      }
    } catch {
      // Fall through to local results/metrics.json or reference estimates
    }
  }

  try {
    const localMetricsPath = path.join(process.cwd(), 'ml_project', 'results', 'metrics.json');
    const raw = await readFile(localMetricsPath, 'utf-8');
    const parsed = JSON.parse(raw);
    return NextResponse.json(parsed, { status: 200 });
  } catch {
    return NextResponse.json(REFERENCE_BENCHMARKS, { status: 200 });
  }
}
