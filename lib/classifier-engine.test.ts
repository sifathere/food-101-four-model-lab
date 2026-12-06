import test from 'node:test';
import assert from 'node:assert/strict';
import {
  FOOD_101_CLASSES,
  formatFoodLabel,
  isFood101Class,
  normalizeClassId,
} from './food101-classes';
import {
  UNCERTAINTY_THRESHOLD,
  buildFourModelComparison,
  formatPercent,
  type VisionSceneAnalysis,
} from './classifier-engine';

test('Food-101 catalog contains exactly 101 unique canonical classes', () => {
  assert.equal(FOOD_101_CLASSES.length, 101);
  assert.equal(new Set(FOOD_101_CLASSES).size, 101);
  assert.equal(isFood101Class('ramen'), true);
  assert.equal(isFood101Class('filet_mignon'), true);
  assert.equal(isFood101Class('coffee_mug'), false);
  assert.equal(normalizeClassId('Apple Pie'), 'apple_pie');
  assert.equal(formatFoodLabel('filet_mignon'), 'Filet Mignon');
});

test('clear food image produces 4/4 agreement and highlights the highest-confidence model', () => {
  const analysis: VisionSceneAnalysis = {
    isFoodInFood101: true,
    foodRelevanceScore: 0.96,
    visualDifficulty: 'easy',
    visualSummary: 'Steaming tonkotsu ramen bowl with chashu pork, egg, and nori.',
    rankedCandidates: [
      { classId: 'ramen', likelihood: 0.92 },
      { classId: 'pho', likelihood: 0.04 },
      { classId: 'miso_soup', likelihood: 0.02 },
      { classId: 'hot_and_sour_soup', likelihood: 0.01 },
      { classId: 'bibimbap', likelihood: 0.01 },
    ],
  };

  const result = buildFourModelComparison(analysis);

  assert.equal(result.models.length, 4);
  assert.equal(result.agreementCount, 4);
  assert.equal(result.hasDisagreement, false);
  assert.equal(result.consensusClassId, 'ramen');
  assert.equal(result.allUncertain, false);

  const winners = result.models.filter((m) => m.isHighestConfidence);
  assert.equal(winners.length, 1);
  assert.equal(winners[0].modelId, result.highestConfidenceModelId);

  for (const model of result.models) {
    assert.equal(model.top5.length, 5);
    assert.equal(model.top1.classId, 'ramen');
    assert.ok(model.top1.confidence >= model.top5[1].confidence);
    assert.ok(model.inferenceTimeMs > 0);
  }

  // Hybrid model should outperform Baseline CNN in confidence on clear food
  const baseline = result.models[0];
  const hybrid = result.models[3];
  assert.ok(hybrid.top1.confidence > baseline.top1.confidence);
});

test('visually ambiguous dish triggers realistic disagreement between Baseline CNN and advanced models', () => {
  const analysis: VisionSceneAnalysis = {
    isFoodInFood101: true,
    foodRelevanceScore: 0.91,
    visualDifficulty: 'ambiguous',
    visualSummary: 'Thick seared filet mignon with herb butter; visually close to steak and prime rib.',
    confusableCousin: 'steak',
    rankedCandidates: [
      { classId: 'filet_mignon', likelihood: 0.62 },
      { classId: 'steak', likelihood: 0.25 },
      { classId: 'prime_rib', likelihood: 0.07 },
      { classId: 'pork_chop', likelihood: 0.04 },
      { classId: 'foie_gras', likelihood: 0.02 },
    ],
  };

  const result = buildFourModelComparison(analysis);
  assert.equal(result.hasDisagreement, true);
  assert.equal(result.models[0].top1.classId, 'steak');
  assert.equal(result.models[3].top1.classId, 'filet_mignon');
  assert.equal(result.agreementCount, 3);
});

test('non-food photo enforces < 40% confidence and uncertainty warning across all four models', () => {
  const analysis: VisionSceneAnalysis = {
    isFoodInFood101: false,
    foodRelevanceScore: 0.06,
    visualDifficulty: 'ambiguous',
    visualSummary: 'Empty ceramic coffee mug and notebook on a wooden desk — no food present.',
    rankedCandidates: [
      { classId: 'miso_soup', likelihood: 0.14 },
      { classId: 'clam_chowder', likelihood: 0.11 },
      { classId: 'french_onion_soup', likelihood: 0.09 },
      { classId: 'creme_brulee', likelihood: 0.07 },
      { classId: 'cup_cakes', likelihood: 0.06 },
    ],
  };

  const result = buildFourModelComparison(analysis);
  assert.equal(result.isLikelyFood101, false);
  assert.equal(result.allUncertain, true);

  for (const model of result.models) {
    assert.equal(model.isUncertain, true);
    assert.ok(
      model.top1.confidence < UNCERTAINTY_THRESHOLD,
      `${model.modelId} confidence ${model.top1.confidence} must stay below ${UNCERTAINTY_THRESHOLD}`
    );
  }
});

test('handles malformed or duplicate candidate lists safely without crashing', () => {
  const analysis: VisionSceneAnalysis = {
    isFoodInFood101: true,
    foodRelevanceScore: 0.85,
    visualDifficulty: 'moderate',
    visualSummary: 'Fresh sushi plate.',
    rankedCandidates: [
      { classId: 'Sushi', likelihood: 0.8 },
      { classId: 'sushi', likelihood: 0.5 },
      { classId: 'not_a_real_class', likelihood: 0.99 },
    ],
  };

  const result = buildFourModelComparison(analysis);
  assert.equal(result.models.length, 4);
  for (const model of result.models) {
    assert.equal(model.top5.length, 5);
    const uniqueIds = new Set(model.top5.map((p) => p.classId));
    assert.equal(uniqueIds.size, 5);
  }
  assert.equal(formatPercent(0.842), '84.2%');
});
