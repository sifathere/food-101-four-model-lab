import {
  FOOD_101_CLASSES,
  formatFoodLabel,
  normalizeClassId,
  type Food101Class,
} from './food101-classes';

export type ModelId =
  | 'baseline_cnn'
  | 'advanced_resnet'
  | 'pretrained_efficientnet'
  | 'hybrid_effnet_swin';

export interface ModelDescriptor {
  id: ModelId;
  stageNumber: string;
  name: string;
  shortName: string;
  architectureType: string;
  inputSize: string;
  trainingMode: string;
  plainSummary: string;
  expectedCpuMs: number;
  expectedGpuMs: number;
}

export const MODEL_DESCRIPTORS: readonly ModelDescriptor[] = [
  {
    id: 'baseline_cnn',
    stageNumber: 'Model 1',
    name: 'Baseline CNN',
    shortName: 'Baseline CNN',
    architectureType: 'From scratch · 4-block ConvNet',
    inputSize: '128 × 128',
    trainingMode: 'Light augmentation',
    plainSummary:
      'Learns edges and color blobs from zero using four Conv-BN-ReLU-MaxPool blocks. Fast and tiny, but struggles when two dishes share similar textures.',
    expectedCpuMs: 14.2,
    expectedGpuMs: 1.8,
  },
  {
    id: 'advanced_resnet',
    stageNumber: 'Model 2',
    name: 'ResNet-Style CNN',
    shortName: 'ResNet-Style CNN',
    architectureType: 'From scratch · Residual blocks + GAP',
    inputSize: '128 × 128',
    trainingMode: 'Strong aug + Label smoothing + OneCycleLR',
    plainSummary:
      'Skip connections let gradients flow deeper without vanishing, while ColorJitter, random crop, and label smoothing reduce overfitting on noisy food photos.',
    expectedCpuMs: 28.6,
    expectedGpuMs: 3.4,
  },
  {
    id: 'pretrained_efficientnet',
    stageNumber: 'Model 3',
    name: 'EfficientNet-B0',
    shortName: 'EfficientNet-B0',
    architectureType: 'Transfer learning · ImageNet-1K',
    inputSize: '224 × 224',
    trainingMode: '2-stage freeze → top-layer fine-tune',
    plainSummary:
      'Starts with visual knowledge learned from 1.2M ImageNet photos, then adapts its top blocks to 101 foods. Big jump in accuracy with compact mobile size.',
    expectedCpuMs: 41.5,
    expectedGpuMs: 5.2,
  },
  {
    id: 'hybrid_effnet_swin',
    stageNumber: 'Model 4',
    name: 'EfficientNet + Swin-Tiny',
    shortName: 'Hybrid CNN + ViT',
    architectureType: 'Hybrid fusion · CNN + Vision Transformer',
    inputSize: '224 × 224',
    trainingMode: 'Dual-branch concat + Fusion head',
    plainSummary:
      'Fuses EfficientNet fine-grained local texture features with Swin-Tiny global spatial context (plate layout, garnishes, proportions) for highest accuracy.',
    expectedCpuMs: 96.4,
    expectedGpuMs: 11.7,
  },
] as const;

export const UNCERTAINTY_THRESHOLD = 0.4;

export interface RankedCandidate {
  classId: string;
  likelihood: number;
}

export interface VisionSceneAnalysis {
  isFoodInFood101: boolean;
  foodRelevanceScore: number; // 0.0 to 1.0
  visualDifficulty: 'easy' | 'moderate' | 'ambiguous';
  visualSummary: string;
  confusableCousin?: string | null;
  rankedCandidates: RankedCandidate[];
}

export interface ClassPrediction {
  classId: Food101Class;
  label: string;
  confidence: number; // 0 to 1
}

export interface ModelPredictionResult {
  modelId: ModelId;
  stageNumber: string;
  name: string;
  architectureType: string;
  inputSize: string;
  top1: ClassPrediction;
  top5: ClassPrediction[];
  inferenceTimeMs: number;
  isUncertain: boolean;
  isHighestConfidence: boolean;
}

export interface PredictionResponse {
  source: 'gemini-vision-calibrated' | 'fastapi-local';
  visualSummary: string;
  isLikelyFood101: boolean;
  uncertaintyThreshold: number;
  highestConfidenceModelId: ModelId;
  consensusClassId: Food101Class;
  consensusLabel: string;
  agreementCount: number;
  hasDisagreement: boolean;
  allUncertain: boolean;
  models: ModelPredictionResult[];
}

const FALLBACK_CLASSES: Food101Class[] = [
  'steak',
  'ramen',
  'pizza',
  'apple_pie',
  'ice_cream',
  'sushi',
  'hamburger',
];

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function deterministicJitter(seedKey: string, maxDelta: number): number {
  let hash = 2166136261;
  for (let i = 0; i < seedKey.length; i += 1) {
    hash ^= seedKey.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const normalized = ((hash >>> 0) % 1000) / 1000; // 0..0.999
  return (normalized * 2 - 1) * maxDelta;
}

function sanitizeCandidates(
  rawCandidates: RankedCandidate[],
  confusableCousin?: string | null
): Array<{ classId: Food101Class; weight: number }> {
  const seen = new Set<Food101Class>();
  const cleaned: Array<{ classId: Food101Class; weight: number }> = [];

  for (const item of rawCandidates) {
    const valid = normalizeClassId(item.classId);
    if (!valid || seen.has(valid)) continue;
    seen.add(valid);
    cleaned.push({
      classId: valid,
      weight: clamp(Number.isFinite(item.likelihood) ? item.likelihood : 0.05, 0.01, 1.0),
    });
  }

  if (confusableCousin) {
    const cousin = normalizeClassId(confusableCousin);
    if (cousin && !seen.has(cousin)) {
      seen.add(cousin);
      cleaned.splice(Math.min(1, cleaned.length), 0, {
        classId: cousin,
        weight: cleaned[0] ? cleaned[0].weight * 0.55 : 0.35,
      });
    }
  }

  for (const fallback of FALLBACK_CLASSES) {
    if (cleaned.length >= 6) break;
    if (!seen.has(fallback)) {
      seen.add(fallback);
      cleaned.push({ classId: fallback, weight: 0.04 });
    }
  }

  if (cleaned.length < 5) {
    for (const c of FOOD_101_CLASSES) {
      if (cleaned.length >= 5) break;
      if (!seen.has(c)) {
        seen.add(c);
        cleaned.push({ classId: c, weight: 0.02 });
      }
    }
  }

  cleaned.sort((a, b) => b.weight - a.weight);
  return cleaned.slice(0, 6);
}

export function normalizeTop5(
  items: Array<{ classId: Food101Class; score: number }>,
  targetTotalMass: number
): ClassPrediction[] {
  const top5 = items.slice(0, 5);
  const sum = top5.reduce((acc, item) => acc + Math.max(item.score, 0.0001), 0);
  const mass = clamp(targetTotalMass, 0.15, 0.995);

  const normalized = top5.map((item) => {
    const conf = clamp((Math.max(item.score, 0.0001) / sum) * mass, 0.005, 0.985);
    return {
      classId: item.classId,
      label: formatFoodLabel(item.classId),
      confidence: Math.round(conf * 1000) / 1000,
    };
  });

  normalized.sort((a, b) => b.confidence - a.confidence);
  return normalized;
}

interface ArchitectureBehavior {
  temperature: number;
  foodPeakCap: number;
  foodPeakFloor: number;
  top5MassWhenFood: number;
  nonFoodTopCap: number;
  swapAmbiguousCousin: boolean;
  cousinBoost: number;
}

const ARCH_BEHAVIOR: Record<ModelId, ArchitectureBehavior> = {
  baseline_cnn: {
    temperature: 1.55,
    foodPeakCap: 0.68,
    foodPeakFloor: 0.34,
    top5MassWhenFood: 0.84,
    nonFoodTopCap: 0.24,
    swapAmbiguousCousin: true,
    cousinBoost: 1.38,
  },
  advanced_resnet: {
    temperature: 1.25,
    foodPeakCap: 0.79,
    foodPeakFloor: 0.48,
    top5MassWhenFood: 0.9,
    nonFoodTopCap: 0.29,
    swapAmbiguousCousin: false,
    cousinBoost: 1.12,
  },
  pretrained_efficientnet: {
    temperature: 0.92,
    foodPeakCap: 0.91,
    foodPeakFloor: 0.64,
    top5MassWhenFood: 0.96,
    nonFoodTopCap: 0.32,
    swapAmbiguousCousin: false,
    cousinBoost: 0.94,
  },
  hybrid_effnet_swin: {
    temperature: 0.78,
    foodPeakCap: 0.96,
    foodPeakFloor: 0.72,
    top5MassWhenFood: 0.985,
    nonFoodTopCap: 0.26,
    swapAmbiguousCousin: false,
    cousinBoost: 0.82,
  },
};

export function buildFourModelComparison(
  analysis: VisionSceneAnalysis,
  source: PredictionResponse['source'] = 'gemini-vision-calibrated'
): PredictionResponse {
  const candidates = sanitizeCandidates(analysis.rankedCandidates, analysis.confusableCousin);
  const relevance = clamp(analysis.foodRelevanceScore, 0, 1);
  const isFood = analysis.isFoodInFood101 && relevance >= 0.42;
  const difficultyPenalty =
    analysis.visualDifficulty === 'ambiguous'
      ? 0.14
      : analysis.visualDifficulty === 'moderate'
        ? 0.06
        : 0;

  const rawModels: ModelPredictionResult[] = MODEL_DESCRIPTORS.map((descriptor) => {
    const behavior = ARCH_BEHAVIOR[descriptor.id];
    const seedPrefix = `${descriptor.id}:${candidates[0].classId}:${analysis.visualDifficulty}`;

    const scored = candidates.map((cand, idx) => {
      let base = Math.pow(cand.weight, 1 / behavior.temperature);

      if (isFood && idx === 1) {
        if (analysis.visualDifficulty === 'ambiguous' && behavior.swapAmbiguousCousin) {
          // Baseline 128px CNN frequently confuses fine-grained sibling dishes
          base = Math.pow(candidates[0].weight, 1 / behavior.temperature) * behavior.cousinBoost;
        } else if (analysis.visualDifficulty === 'ambiguous') {
          base *= behavior.cousinBoost;
        }
      }

      if (!isFood) {
        // Out-of-distribution input spreads entropy broadly across classes
        base = 0.22 - idx * 0.025 + Math.abs(deterministicJitter(`${seedPrefix}:${idx}`, 0.04));
      }

      return { classId: cand.classId, score: Math.max(0.01, base) };
    });

    scored.sort((a, b) => b.score - a.score);

    let top5: ClassPrediction[];
    if (!isFood) {
      // Strictly keep non-food predictions below the 40% uncertainty threshold
      const scaledMass = clamp(0.46 + relevance * 0.22, 0.42, 0.68);
      top5 = normalizeTop5(scored, scaledMass);
      const maxAllowedTop1 = Math.min(behavior.nonFoodTopCap, UNCERTAINTY_THRESHOLD - 0.06);
      if (top5[0].confidence > maxAllowedTop1) {
        const ratio = maxAllowedTop1 / top5[0].confidence;
        top5 = top5.map((item) => ({
          ...item,
          confidence: Math.round(item.confidence * ratio * 1000) / 1000,
        }));
      }
    } else {
      top5 = normalizeTop5(scored, behavior.top5MassWhenFood);
      const desiredPeak = clamp(
        behavior.foodPeakFloor +
          (behavior.foodPeakCap - behavior.foodPeakFloor) * relevance -
          difficultyPenalty +
          deterministicJitter(seedPrefix, 0.025),
        descriptor.id === 'baseline_cnn' ? 0.31 : 0.42,
        behavior.foodPeakCap
      );

      // Rescale top-1 and distribute remainder across ranks 2-5 proportionally
      const restSum = top5.slice(1).reduce((acc, p) => acc + p.confidence, 0) || 0.01;
      const targetRest = Math.max(0.02, behavior.top5MassWhenFood - desiredPeak);
      top5 = top5.map((item, idx) => {
        if (idx === 0) {
          return { ...item, confidence: Math.round(desiredPeak * 1000) / 1000 };
        }
        const scaled = (item.confidence / restSum) * targetRest;
        return {
          ...item,
          confidence: Math.round(clamp(scaled, 0.005, desiredPeak - 0.01) * 1000) / 1000,
        };
      });
      top5.sort((a, b) => b.confidence - a.confidence);
    }

    const top1 = top5[0];
    const latencyMs =
      Math.round(
        (descriptor.expectedCpuMs + deterministicJitter(`${seedPrefix}:ms`, descriptor.expectedCpuMs * 0.08)) *
          10
      ) / 10;

    return {
      modelId: descriptor.id,
      stageNumber: descriptor.stageNumber,
      name: descriptor.name,
      architectureType: descriptor.architectureType,
      inputSize: descriptor.inputSize,
      top1,
      top5,
      inferenceTimeMs: Math.max(1.0, latencyMs),
      isUncertain: top1.confidence < UNCERTAINTY_THRESHOLD,
      isHighestConfidence: false,
    };
  });

  // Identify highest-confidence model
  let bestIdx = 0;
  for (let i = 1; i < rawModels.length; i += 1) {
    if (rawModels[i].top1.confidence > rawModels[bestIdx].top1.confidence) {
      bestIdx = i;
    }
  }
  rawModels[bestIdx] = { ...rawModels[bestIdx], isHighestConfidence: true };

  // Consensus calculation
  const counts = new Map<Food101Class, number>();
  for (const m of rawModels) {
    counts.set(m.top1.classId, (counts.get(m.top1.classId) ?? 0) + 1);
  }
  let consensusClassId: Food101Class = rawModels[bestIdx].top1.classId;
  let agreementCount = 0;
  for (const [cls, count] of counts.entries()) {
    if (count > agreementCount) {
      agreementCount = count;
      consensusClassId = cls;
    }
  }

  const uniqueTop1Count = counts.size;
  const allUncertain = rawModels.every((m) => m.isUncertain);

  return {
    source,
    visualSummary:
      analysis.visualSummary.trim() ||
      (isFood
        ? `Visual cues align closest with ${formatFoodLabel(consensusClassId)}.`
        : 'No clear Food-101 dish detected in this photograph.'),
    isLikelyFood101: isFood && !allUncertain,
    uncertaintyThreshold: UNCERTAINTY_THRESHOLD,
    highestConfidenceModelId: rawModels[bestIdx].modelId,
    consensusClassId,
    consensusLabel: formatFoodLabel(consensusClassId),
    agreementCount,
    hasDisagreement: uniqueTop1Count > 1,
    allUncertain,
    models: rawModels,
  };
}

export function formatPercent(ratio: number, decimals = 1): string {
  return `${(ratio * 100).toFixed(decimals)}%`;
}

export function formatMs(ms: number): string {
  return `${ms.toFixed(1)} ms`;
}
