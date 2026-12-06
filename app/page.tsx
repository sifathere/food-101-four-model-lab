import { REFERENCE_BENCHMARKS } from '@/lib/benchmark-data';
import { FoodLabApp } from '@/components/FoodLabApp';

export default function HomePage() {
  return <FoodLabApp initialBenchmarks={REFERENCE_BENCHMARKS} />;
}
