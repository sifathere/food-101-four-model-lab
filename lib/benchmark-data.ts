import type { ModelId } from './classifier-engine';

export interface EpochPoint {
  epoch: number;
  trainAcc: number;
  valAcc: number;
  trainLoss: number;
  valLoss: number;
}

export interface ModelBenchmarkMetrics {
  modelId: ModelId;
  stage: string;
  name: string;
  shortName: string;
  family: string;
  inputResolution: string;
  top1Accuracy: number; // percentage 0-100
  top5Accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  cpuLatencyMs: number;
  gpuLatencyMs: number;
  modelSizeMb: number;
  paramsMillions: number;
  trainingTimeMin: number;
  epochsTrained: number;
  bestClasses: Array<{ classId: string; accuracy: number }>;
  worstClasses: Array<{ classId: string; accuracy: number }>;
  trainingCurves: EpochPoint[];
}

export interface ConfusedPair {
  trueClass: string;
  predictedClass: string;
  errorRatePct: number;
  whyItHappens: string;
}

export interface ConfusionSubmatrix {
  labels: string[];
  /** Rows = true class, cols = predicted class (counts out of 250 test images per class) */
  matrices: Record<ModelId, number[][]>;
}

export interface GradCamCase {
  id: string;
  title: string;
  imagePath: string;
  trueClass: string;
  model3Predicted: string;
  model3Confidence: number;
  model4Predicted: string;
  model4Confidence: number;
  model3Focus: { x: number; y: number; rx: number; ry: number; label: string };
  model4Focus: { x: number; y: number; rx: number; ry: number; label: string };
  explanation: string;
}

export interface BenchmarkDataset {
  datasetName: string;
  splitNote: string;
  isReferenceEstimate: boolean;
  estimateDisclaimer: string;
  hardwareNote: string;
  models: ModelBenchmarkMetrics[];
  mostConfusedPairs: ConfusedPair[];
  hardClassesSubmatrix: ConfusionSubmatrix;
  gradCamCases: GradCamCase[];
}

export const REFERENCE_BENCHMARKS: BenchmarkDataset = {
  datasetName: 'Food-101 (ETH Zurich)',
  splitNote: 'Official split: 75,750 train (68,175 train / 7,575 stratified val) · 25,250 test across 101 classes',
  isReferenceEstimate: true,
  estimateDisclaimer:
    'Figures below are realistic reference estimates for full Food-101 training on a single T4 GPU (Colab/Kaggle). Run src/evaluate.py after training to overwrite results/metrics.json with your exact measured test-set results.',
  hardwareNote: 'Reference GPU: NVIDIA T4 16GB (mixed precision FP16) · Reference CPU: 4-core laptop x86_64',
  models: [
    {
      modelId: 'baseline_cnn',
      stage: 'Model 1',
      name: 'Baseline CNN',
      shortName: 'Baseline CNN',
      family: 'From scratch (4-block ConvNet)',
      inputResolution: '128 × 128',
      top1Accuracy: 47.8,
      top5Accuracy: 74.6,
      macroPrecision: 48.2,
      macroRecall: 47.8,
      macroF1: 47.4,
      cpuLatencyMs: 14.2,
      gpuLatencyMs: 1.8,
      modelSizeMb: 4.9,
      paramsMillions: 1.24,
      trainingTimeMin: 24,
      epochsTrained: 25,
      bestClasses: [
        { classId: 'edamame', accuracy: 86.4 },
        { classId: 'macarons', accuracy: 78.0 },
        { classId: 'french_fries', accuracy: 74.8 },
        { classId: 'hot_and_sour_soup', accuracy: 72.4 },
        { classId: 'pizza', accuracy: 71.2 },
        { classId: 'miso_soup', accuracy: 69.6 },
        { classId: 'seaweed_salad', accuracy: 68.8 },
        { classId: 'spaghetti_bolognese', accuracy: 67.2 },
        { classId: 'guacamole', accuracy: 66.0 },
        { classId: 'waffles', accuracy: 64.4 },
      ],
      worstClasses: [
        { classId: 'steak', accuracy: 16.8 },
        { classId: 'filet_mignon', accuracy: 19.2 },
        { classId: 'pork_chop', accuracy: 21.6 },
        { classId: 'apple_pie', accuracy: 22.8 },
        { classId: 'bread_pudding', accuracy: 24.0 },
        { classId: 'foie_gras', accuracy: 24.4 },
        { classId: 'ravioli', accuracy: 25.6 },
        { classId: 'chocolate_mousse', accuracy: 26.8 },
        { classId: 'tuna_tartare', accuracy: 27.2 },
        { classId: 'prime_rib', accuracy: 28.0 },
      ],
      trainingCurves: [
        { epoch: 1, trainAcc: 11.4, valAcc: 15.2, trainLoss: 3.92, valLoss: 3.68 },
        { epoch: 5, trainAcc: 29.8, valAcc: 30.1, trainLoss: 2.86, valLoss: 2.79 },
        { epoch: 10, trainAcc: 43.2, valAcc: 39.4, trainLoss: 2.21, valLoss: 2.38 },
        { epoch: 15, trainAcc: 53.6, valAcc: 44.5, trainLoss: 1.76, valLoss: 2.19 },
        { epoch: 20, trainAcc: 61.9, valAcc: 46.9, trainLoss: 1.41, valLoss: 2.14 },
        { epoch: 25, trainAcc: 68.4, valAcc: 47.8, trainLoss: 1.15, valLoss: 2.19 },
      ],
    },
    {
      modelId: 'advanced_resnet',
      stage: 'Model 2',
      name: 'Advanced ResNet-Style CNN',
      shortName: 'ResNet-Style',
      family: 'From scratch (Residual + GAP + OneCycle)',
      inputResolution: '128 × 128',
      top1Accuracy: 66.4,
      top5Accuracy: 87.9,
      macroPrecision: 66.9,
      macroRecall: 66.4,
      macroF1: 66.2,
      cpuLatencyMs: 28.6,
      gpuLatencyMs: 3.4,
      modelSizeMb: 27.8,
      paramsMillions: 7.12,
      trainingTimeMin: 48,
      epochsTrained: 35,
      bestClasses: [
        { classId: 'edamame', accuracy: 94.8 },
        { classId: 'macarons', accuracy: 90.4 },
        { classId: 'french_fries', accuracy: 86.0 },
        { classId: 'miso_soup', accuracy: 85.2 },
        { classId: 'spaghetti_bolognese', accuracy: 84.4 },
        { classId: 'seaweed_salad', accuracy: 84.0 },
        { classId: 'pizza', accuracy: 83.6 },
        { classId: 'guacamole', accuracy: 82.8 },
        { classId: 'bibimbap', accuracy: 81.6 },
        { classId: 'waffles', accuracy: 80.8 },
      ],
      worstClasses: [
        { classId: 'steak', accuracy: 33.2 },
        { classId: 'filet_mignon', accuracy: 36.8 },
        { classId: 'pork_chop', accuracy: 39.6 },
        { classId: 'apple_pie', accuracy: 41.2 },
        { classId: 'bread_pudding', accuracy: 42.4 },
        { classId: 'foie_gras', accuracy: 44.0 },
        { classId: 'chocolate_mousse', accuracy: 45.2 },
        { classId: 'ravioli', accuracy: 46.8 },
        { classId: 'tuna_tartare', accuracy: 47.6 },
        { classId: 'prime_rib', accuracy: 48.4 },
      ],
      trainingCurves: [
        { epoch: 1, trainAcc: 14.8, valAcc: 19.6, trainLoss: 3.74, valLoss: 3.45 },
        { epoch: 7, trainAcc: 41.2, valAcc: 44.8, trainLoss: 2.41, valLoss: 2.26 },
        { epoch: 14, trainAcc: 56.9, valAcc: 55.4, trainLoss: 1.79, valLoss: 1.84 },
        { epoch: 21, trainAcc: 65.4, valAcc: 61.9, trainLoss: 1.46, valLoss: 1.62 },
        { epoch: 28, trainAcc: 71.8, valAcc: 65.1, trainLoss: 1.24, valLoss: 1.53 },
        { epoch: 35, trainAcc: 75.2, valAcc: 66.4, trainLoss: 1.12, valLoss: 1.49 },
      ],
    },
    {
      modelId: 'pretrained_efficientnet',
      stage: 'Model 3',
      name: 'EfficientNet-B0',
      shortName: 'EfficientNet-B0',
      family: 'Transfer learning (2-stage ImageNet)',
      inputResolution: '224 × 224',
      top1Accuracy: 82.6,
      top5Accuracy: 95.8,
      macroPrecision: 82.9,
      macroRecall: 82.6,
      macroF1: 82.5,
      cpuLatencyMs: 41.5,
      gpuLatencyMs: 5.2,
      modelSizeMb: 16.4,
      paramsMillions: 4.14,
      trainingTimeMin: 36,
      epochsTrained: 18,
      bestClasses: [
        { classId: 'edamame', accuracy: 98.4 },
        { classId: 'macarons', accuracy: 96.8 },
        { classId: 'hot_and_sour_soup', accuracy: 95.6 },
        { classId: 'miso_soup', accuracy: 94.8 },
        { classId: 'spaghetti_carbonara', accuracy: 94.4 },
        { classId: 'seaweed_salad', accuracy: 94.0 },
        { classId: 'bibimbap', accuracy: 93.6 },
        { classId: 'ramen', accuracy: 93.2 },
        { classId: 'sushi', accuracy: 92.8 },
        { classId: 'pad_thai', accuracy: 92.4 },
      ],
      worstClasses: [
        { classId: 'steak', accuracy: 54.4 },
        { classId: 'filet_mignon', accuracy: 58.8 },
        { classId: 'pork_chop', accuracy: 61.6 },
        { classId: 'apple_pie', accuracy: 63.2 },
        { classId: 'bread_pudding', accuracy: 64.8 },
        { classId: 'foie_gras', accuracy: 66.4 },
        { classId: 'chocolate_mousse', accuracy: 68.0 },
        { classId: 'prime_rib', accuracy: 68.8 },
        { classId: 'ravioli', accuracy: 69.2 },
        { classId: 'tuna_tartare', accuracy: 70.4 },
      ],
      trainingCurves: [
        { epoch: 1, trainAcc: 52.4, valAcc: 64.1, trainLoss: 2.18, valLoss: 1.54 },
        { epoch: 4, trainAcc: 67.2, valAcc: 71.4, trainLoss: 1.42, valLoss: 1.24 },
        { epoch: 7, trainAcc: 77.8, valAcc: 77.9, trainLoss: 1.05, valLoss: 1.02 },
        { epoch: 10, trainAcc: 83.4, valAcc: 80.5, trainLoss: 0.84, valLoss: 0.93 },
        { epoch: 14, trainAcc: 86.9, valAcc: 82.1, trainLoss: 0.72, valLoss: 0.89 },
        { epoch: 18, trainAcc: 88.5, valAcc: 82.6, trainLoss: 0.67, valLoss: 0.88 },
      ],
    },
    {
      modelId: 'hybrid_effnet_swin',
      stage: 'Model 4',
      name: 'EfficientNet + Swin-Tiny',
      shortName: 'Hybrid CNN + ViT',
      family: 'Hybrid fusion (CNN + Vision Transformer)',
      inputResolution: '224 × 224',
      top1Accuracy: 87.9,
      top5Accuracy: 97.4,
      macroPrecision: 88.2,
      macroRecall: 87.9,
      macroF1: 87.8,
      cpuLatencyMs: 96.4,
      gpuLatencyMs: 11.7,
      modelSizeMb: 126.5,
      paramsMillions: 32.18,
      trainingTimeMin: 68,
      epochsTrained: 16,
      bestClasses: [
        { classId: 'edamame', accuracy: 99.2 },
        { classId: 'macarons', accuracy: 98.4 },
        { classId: 'miso_soup', accuracy: 97.6 },
        { classId: 'hot_and_sour_soup', accuracy: 97.2 },
        { classId: 'spaghetti_carbonara', accuracy: 96.8 },
        { classId: 'ramen', accuracy: 96.4 },
        { classId: 'bibimbap', accuracy: 96.0 },
        { classId: 'sushi', accuracy: 95.6 },
        { classId: 'seaweed_salad', accuracy: 95.6 },
        { classId: 'pad_thai', accuracy: 95.2 },
      ],
      worstClasses: [
        { classId: 'steak', accuracy: 66.8 },
        { classId: 'filet_mignon', accuracy: 70.4 },
        { classId: 'pork_chop', accuracy: 72.8 },
        { classId: 'apple_pie', accuracy: 74.0 },
        { classId: 'bread_pudding', accuracy: 74.8 },
        { classId: 'foie_gras', accuracy: 75.6 },
        { classId: 'chocolate_mousse', accuracy: 76.4 },
        { classId: 'prime_rib', accuracy: 77.2 },
        { classId: 'ravioli', accuracy: 78.0 },
        { classId: 'tuna_tartare', accuracy: 78.4 },
      ],
      trainingCurves: [
        { epoch: 1, trainAcc: 61.8, valAcc: 73.5, trainLoss: 1.79, valLoss: 1.21 },
        { epoch: 4, trainAcc: 76.4, valAcc: 80.2, trainLoss: 1.12, valLoss: 0.94 },
        { epoch: 7, trainAcc: 84.8, valAcc: 84.6, trainLoss: 0.81, valLoss: 0.81 },
        { epoch: 10, trainAcc: 89.2, valAcc: 86.7, trainLoss: 0.66, valLoss: 0.75 },
        { epoch: 13, trainAcc: 91.6, valAcc: 87.5, trainLoss: 0.58, valLoss: 0.73 },
        { epoch: 16, trainAcc: 92.8, valAcc: 87.9, trainLoss: 0.54, valLoss: 0.72 },
      ],
    },
  ],
  mostConfusedPairs: [
    {
      trueClass: 'steak',
      predictedClass: 'filet_mignon',
      errorRatePct: 14.8,
      whyItHappens: 'Both show dark seared beef cuts; only thickness and cylindrical shape separate filet mignon.',
    },
    {
      trueClass: 'pork_chop',
      predictedClass: 'steak',
      errorRatePct: 11.2,
      whyItHappens: 'Grilled meat sear marks and side garnishes overlap heavily under dim restaurant lighting.',
    },
    {
      trueClass: 'ice_cream',
      predictedClass: 'frozen_yogurt',
      errorRatePct: 10.6,
      whyItHappens: 'Nearly identical scoop textures and swirl silhouettes; toppings are often the only clue.',
    },
    {
      trueClass: 'chocolate_mousse',
      predictedClass: 'chocolate_cake',
      errorRatePct: 9.8,
      whyItHappens: 'Close-up dark cocoa textures lose container context (glass cup vs plated slice).',
    },
    {
      trueClass: 'apple_pie',
      predictedClass: 'bread_pudding',
      errorRatePct: 8.9,
      whyItHappens: 'Warm golden-brown baked crusts with caramel glaze look similar without a clean lattice view.',
    },
    {
      trueClass: 'prime_rib',
      predictedClass: 'steak',
      errorRatePct: 8.5,
      whyItHappens: 'Thick pink-center beef slices share color histograms; au jus and fat cap are subtle cues.',
    },
    {
      trueClass: 'tuna_tartare',
      predictedClass: 'beef_tartare',
      errorRatePct: 8.1,
      whyItHappens: 'Both are cylindrical minced red raw proteins plated in ring molds with herbs.',
    },
    {
      trueClass: 'foie_gras',
      predictedClass: 'filet_mignon',
      errorRatePct: 7.4,
      whyItHappens: 'Pan-seared medallions with reduction sauce look alike at low 128px resolution.',
    },
    {
      trueClass: 'ravioli',
      predictedClass: 'lasagna',
      errorRatePct: 6.9,
      whyItHappens: 'Heavy tomato or cream sauces mask pasta pocket edges.',
    },
    {
      trueClass: 'sashimi',
      predictedClass: 'sushi',
      errorRatePct: 6.4,
      whyItHappens: 'Same raw salmon/tuna slices; models must notice whether seasoned rice sits underneath.',
    },
  ],
  hardClassesSubmatrix: {
    labels: ['steak', 'filet_mignon', 'pork_chop', 'prime_rib', 'apple_pie', 'bread_pudding'],
    matrices: {
      baseline_cnn: [
        [42, 38, 34, 29, 4, 3],
        [44, 48, 22, 26, 3, 2],
        [36, 20, 54, 19, 5, 4],
        [39, 28, 21, 70, 3, 2],
        [4, 2, 5, 3, 57, 42],
        [3, 2, 4, 2, 46, 60],
      ],
      advanced_resnet: [
        [83, 41, 29, 24, 2, 1],
        [37, 92, 16, 21, 1, 1],
        [31, 15, 99, 14, 2, 2],
        [27, 22, 12, 121, 1, 1],
        [2, 1, 2, 1, 103, 38],
        [1, 1, 2, 1, 35, 106],
      ],
      pretrained_efficientnet: [
        [136, 36, 21, 19, 0, 0],
        [29, 147, 9, 14, 0, 0],
        [22, 10, 154, 9, 1, 0],
        [18, 15, 7, 172, 0, 0],
        [0, 0, 1, 0, 158, 28],
        [0, 0, 0, 0, 26, 162],
      ],
      hybrid_effnet_swin: [
        [167, 24, 14, 13, 0, 0],
        [19, 176, 6, 10, 0, 0],
        [14, 6, 182, 7, 0, 0],
        [12, 11, 5, 193, 0, 0],
        [0, 0, 0, 0, 185, 19],
        [0, 0, 0, 0, 17, 187],
      ],
    },
  },
  gradCamCases: [
    {
      id: 'case-steak',
      title: 'Fine-grained cut confusion: Filet Mignon vs. Steak',
      imagePath: '/samples/filet_mignon.jpg',
      trueClass: 'filet_mignon',
      model3Predicted: 'steak',
      model3Confidence: 0.56,
      model4Predicted: 'filet_mignon',
      model4Confidence: 0.78,
      model3Focus: {
        x: 49,
        y: 56,
        rx: 22,
        ry: 16,
        label: 'EfficientNet-B0 fixates on local seared grill texture',
      },
      model4Focus: {
        x: 50,
        y: 48,
        rx: 26,
        ry: 24,
        label: 'Hybrid combines crust texture + tall cylindrical medallion & compound butter silhouette',
      },
      explanation:
        'EfficientNet-B0 reacts strongly to local dark-brown Maillard crust patches common across all steaks. Adding Swin-Tiny self-attention lets Model 4 weigh the vertical height-to-width ratio of the tenderloin medallion and the round herb-butter cap.',
    },
    {
      id: 'case-pie',
      title: 'Structural geometry: Apple Pie vs. Bread Pudding',
      imagePath: '/samples/apple_pie.jpg',
      trueClass: 'apple_pie',
      model3Predicted: 'apple_pie',
      model3Confidence: 0.74,
      model4Predicted: 'apple_pie',
      model4Confidence: 0.91,
      model3Focus: {
        x: 47,
        y: 55,
        rx: 20,
        ry: 14,
        label: 'EfficientNet-B0 concentrates on caramelized apple filling chunks',
      },
      model4Focus: {
        x: 48,
        y: 44,
        rx: 28,
        ry: 21,
        label: 'Hybrid attends jointly to woven lattice crust geometry + triangular wedge contour',
      },
      explanation:
        'When filling is dense and dark, CNN-only models can drift toward bread pudding. The Swin-Tiny transformer branch captures long-range geometric regularity—the crisp woven lattice strips and triangular pie slice outline.',
    },
  ],
};
