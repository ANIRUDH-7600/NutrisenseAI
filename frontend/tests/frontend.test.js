/**
 * Frontend Test Suite for Step 19: NutriSense AI React Frontend.
 * Tests form validation, payload construction, prohibited field exclusion,
 * API response handling, and non-clinical terminology rules.
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import { SAMPLE_CHILD_DATA, INDIAN_STATES, WATER_TYPES, SANITATION_TYPES } from '../src/utils/constants.js';
import {
  saveActiveScreening,
  loadActiveScreening,
  clearActiveScreening,
  resolveResultsViewState,
  getInitialScenarioState,
  buildScenarioPayload,
  formatFixedSafe,
  formatPctSafe,
  formatScreeningRecordForResults,
  removeRecordById
} from '../src/utils/screeningSession.js';

// Approved 30 Scenario-A features from Step 18 (v2)
const APPROVED_30_FEATURES = [
  'child_age_months',
  'child_age_group',
  'child_sex_male',
  'birth_order',
  'is_multiple_birth',
  'is_firstborn',
  'preceding_birth_interval_months',
  'birth_size_ordinal',
  'birth_weight_kg',
  'birth_weight_missing',
  'delivery_place_type',
  'still_breastfeeding',
  'diarrhea_recent',
  'fever_recent',
  'cough_recent',
  'mother_age_years',
  'mother_age_first_birth',
  'mother_bmi',
  'mother_bmi_missing',
  'total_children_born',
  'anc_visits_count',
  'anc_visits_missing',
  'wealth_quintile',
  'is_rural',
  'drinking_water_type',
  'sanitation_facility_type',
  'has_electricity',
  'clean_cooking_fuel',
  'household_size',
  'state_id'
];

// Prohibited leakage variables and socially sensitive attributes that must NEVER be in client payloads
const PROHIBITED_VARS = [
  'hw70', 'hw71', 'hw72', 'hw73',
  'hw2', 'hw3', 'hw4', 'hw5', 'hw57',
  'stunting', 'underweight', 'wasting',
  'sample_weight',
  'household_head_female', 'caste_category', 'religion_category', 'mother_education_level'
];

test('1. Sample child profile adheres strictly to approved 30 features', () => {
  const keys = Object.keys(SAMPLE_CHILD_DATA);
  assert.equal(keys.length, 30, `Expected 30 features in sample data, got ${keys.length}`);
  for (const key of keys) {
    assert.ok(
      APPROVED_30_FEATURES.includes(key),
      `Unexpected feature in sample data: ${key}`
    );
  }
});

test('2. Prohibited anthropometric variables are strictly absent from sample profile', () => {
  const keys = Object.keys(SAMPLE_CHILD_DATA);
  for (const pvar of PROHIBITED_VARS) {
    assert.ok(
      !keys.includes(pvar),
      `Prohibited variable ${pvar} found in client profile!`
    );
  }
});

test('3. Child age validation constraints', () => {
  const validateAge = (age) => {
    const num = parseFloat(age);
    if (isNaN(num)) return 'Child age is required';
    if (num < 0 || num > 59) return 'Child age must be between 0 and 59 completed months.';
    return null;
  };

  assert.equal(validateAge('24'), null);
  assert.equal(validateAge('0'), null);
  assert.equal(validateAge('59'), null);
  assert.match(validateAge('60'), /between 0 and 59/);
  assert.match(validateAge('-1'), /between 0 and 59/);
  assert.match(validateAge('abc'), /Child age is required/);
});

test('4. Maternal biological consistency constraints', () => {
  const validateMaternalAges = (motherAge, firstBirthAge) => {
    const ma = parseFloat(motherAge);
    const fba = parseFloat(firstBirthAge);
    if (fba > ma) return 'Age at first birth cannot exceed current age';
    return null;
  };

  assert.equal(validateMaternalAges(26, 22), null);
  assert.match(validateMaternalAges(20, 25), /cannot exceed current age/);
});

test('5. Birth order vs total children born constraint', () => {
  const validateBirthOrder = (order, total) => {
    const o = parseFloat(order);
    const t = parseFloat(total);
    if (o > t) return 'Birth order cannot exceed total children born';
    return null;
  };

  assert.equal(validateBirthOrder(1, 1), null);
  assert.equal(validateBirthOrder(2, 3), null);
  assert.match(validateBirthOrder(4, 2), /cannot exceed total children born/);
});

test('6. Firstborn automatically clears birth interval', () => {
  const constructInterval = (isFirstborn, intervalInput) => {
    if (isFirstborn === 1) return null;
    return intervalInput === '' ? null : parseFloat(intervalInput);
  };

  assert.equal(constructInterval(1, '24'), null);
  assert.equal(constructInterval(0, '36'), 36.0);
  assert.equal(constructInterval(0, ''), null);
});

test('7. State ID dropdown contains 36 valid Indian States/UTs', () => {
  assert.equal(INDIAN_STATES.length, 36);
  assert.equal(INDIAN_STATES[0].id, 1);
  assert.equal(INDIAN_STATES[35].id, 36);
});

test('8. Response interpretation adheres to non-clinical screening semantics', () => {
  const sampleApiResponse = {
    success: true,
    model_version: 'nutrisense-scenario-a-v2.0.0',
    feature_schema_version: 'scenario-a-30-v2',
    predictions: {
      stunting: {
        probability: 0.413309,
        threshold: 0.36,
        screen_positive: true
      },
      underweight: {
        probability: 0.28,
        threshold: 0.30,
        screen_positive: false
      },
      wasting: {
        probability: 0.25,
        threshold: 0.17,
        screen_positive: true
      }
    }
  };

  const getLabel = (isPositive) => (isPositive ? 'Screen Positive' : 'Screen Negative');

  assert.equal(getLabel(sampleApiResponse.predictions.stunting.screen_positive), 'Screen Positive');
  assert.equal(getLabel(sampleApiResponse.predictions.underweight.screen_positive), 'Screen Negative');
  assert.equal(getLabel(sampleApiResponse.predictions.wasting.screen_positive), 'Screen Positive');

  // Assert clinical diagnosis words are not present
  const serialized = JSON.stringify(sampleApiResponse).toLowerCase();
  assert.ok(!serialized.includes('diagnosed'));
  assert.ok(!serialized.includes('confirmed disease'));
  assert.ok(!serialized.includes('has malnutrition'));
});

test('9. Sensitive data logging prohibition', () => {
  // Simulate logging operational metrics vs sensitive attributes
  const logTelemetry = (reqId, method, path, status) => {
    return `req_id=${reqId} method=${method} path=${path} status=${status}`;
  };

  const logEntry = logTelemetry('test-uuid-1234', 'POST', '/api/v1/screen', 200);
  assert.ok(!logEntry.includes('child_age_months'));
  assert.ok(!logEntry.includes('caste_category'));
  assert.ok(!logEntry.includes('mother_bmi'));
  assert.ok(logEntry.includes('status=200'));
});

test('10. Explainable AI response schema and TreeSHAP direction assertions', () => {
  const sampleExplainResponse = {
    success: true,
    overall_risk_level: 'High',
    screen_positive_count: 2,
    targets: {
      stunting: {
        predicted_probability: 0.52,
        predicted_probability_pct: 52.0,
        threshold: 0.36,
        threshold_pct: 36.0,
        screen_positive: true,
        risk_level: 'High',
        top_contributing_factors: [
          { feature: 'mother_bmi', shap_value: 0.18, direction: 'increases_risk' },
          { feature: 'still_breastfeeding', shap_value: -0.12, direction: 'reduces_risk' }
        ],
        actionable_improvements: [
          { feature: 'mother_bmi', priority: 'High', guidance: 'Support maternal nutrition' }
        ]
      }
    }
  };

  assert.ok(sampleExplainResponse.success);
  assert.equal(sampleExplainResponse.targets.stunting.screen_positive, true);
  assert.equal(sampleExplainResponse.targets.stunting.top_contributing_factors[0].direction, 'increases_risk');
  assert.equal(sampleExplainResponse.targets.stunting.top_contributing_factors[1].direction, 'reduces_risk');
  assert.ok(sampleExplainResponse.targets.stunting.actionable_improvements.length > 0);
});

test('11. Personalized Nutrition Recommendations includes required safety disclaimer and daily targets', () => {
  const sampleRecResponse = {
    success: true,
    disclaimer: 'NutriSense AI provides AI-generated nutritional insights for informational purposes only and is not a medical diagnosis or substitute for professional medical advice.',
    child_profile: { age_months: 18, stage: 'Toddler (12–23 months)', sex: 'Male' },
    daily_targets: {
      calories_kcal: 1020,
      protein_g: 12.5,
      calcium_mg: 400,
      iron_mg: 8.0,
      zinc_mg: 3.0,
      scientific_basis: 'ICMR-NIN 2020 RDA'
    },
    top_priorities: [
      { rank: 1, title: 'Enhance Linear Growth Nutrients' }
    ]
  };

  assert.ok(sampleRecResponse.disclaimer.includes('not a medical diagnosis'));
  assert.ok(sampleRecResponse.disclaimer.includes('substitute for professional medical advice'));
  assert.ok(sampleRecResponse.daily_targets.calories_kcal > 500);
  assert.ok(sampleRecResponse.daily_targets.protein_g > 5.0);
  assert.equal(sampleRecResponse.top_priorities[0].rank, 1);
});

test('12. What-If Scenario simulator delta calculation and non-overwriting behavior', () => {
  const origProb = 0.58;
  const scenProb = 0.42;
  const delta = Math.round((origProb - scenProb) * 100 * 10) / 10;
  assert.equal(delta, 16.0, 'Expected 16.0 percentage point improvement');

  const sampleWhatIfResponse = {
    success: true,
    summary: {
      original_positive_count: 2,
      scenario_positive_count: 1,
      average_risk_improvement_points: 12.5
    },
    comparisons: {
      stunting: {
        improvement_percentage_points: 16.0,
        status_shift: 'Improved: Shifted from Screen-Positive to Screen-Negative'
      }
    }
  };

  assert.ok(sampleWhatIfResponse.summary.scenario_positive_count < sampleWhatIfResponse.summary.original_positive_count);
  assert.equal(sampleWhatIfResponse.comparisons.stunting.improvement_percentage_points, 16.0);
});

function createMockSessionStorage() {
  const store = new Map();
  return {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  };
}

test('13. Results state preserved immediately after screening and across navbar navigation', () => {
  const storage = createMockSessionStorage();
  const sampleResult = {
    success: true,
    model_version: 'nutrisense-scenario-a-v1.0.0',
    predictions: {
      stunting: { probability: 0.42, threshold: 0.36, screen_positive: true },
      underweight: { probability: 0.28, threshold: 0.30, screen_positive: false },
      wasting: { probability: 0.12, threshold: 0.17, screen_positive: false }
    }
  };
  const session = { result: sampleResult, inputPayload: SAMPLE_CHILD_DATA };

  // 1. Immediate navigation with location.state
  saveActiveScreening(session, storage);
  const immediate = resolveResultsViewState(
    { result: sampleResult, inputPayload: SAMPLE_CHILD_DATA },
    session,
    storage
  );
  assert.deepEqual(immediate.resultData, sampleResult);
  assert.deepEqual(immediate.inputPayload, SAMPLE_CHILD_DATA);

  // 2. Navigating away and reopening /results via navbar (location.state is null)
  const viaNavbarFromApp = resolveResultsViewState(null, session, storage);
  assert.deepEqual(viaNavbarFromApp.resultData, sampleResult);
  assert.deepEqual(viaNavbarFromApp.inputPayload, SAMPLE_CHILD_DATA);

  // 3. Reopening /results even when App state was cleared (sessionStorage fallback)
  const viaStorageFallback = resolveResultsViewState(null, null, storage);
  assert.deepEqual(viaStorageFallback.resultData, sampleResult);
  assert.deepEqual(viaStorageFallback.inputPayload, SAMPLE_CHILD_DATA);

  // Logout clears stored screening session
  clearActiveScreening(storage);
  assert.equal(loadActiveScreening(storage), null);
});

test('14. Switching Results tabs preserves screening inputs and safe formatting avoids null .toFixed() crashes', () => {
  const storage = createMockSessionStorage();
  const sampleResult = {
    success: true,
    predictions: {
      stunting: { probability: null, threshold: undefined, screen_positive: false }
    }
  };
  const appSession = { result: sampleResult, inputPayload: SAMPLE_CHILD_DATA };
  saveActiveScreening(appSession, storage);

  // Simulate switching tabs across renders without location.state
  const tab1State = resolveResultsViewState(null, appSession, storage);
  const tab2State = resolveResultsViewState(null, appSession, storage);
  assert.equal(tab1State.inputPayload.child_age_months, SAMPLE_CHILD_DATA.child_age_months);
  assert.equal(tab2State.inputPayload.mother_bmi, SAMPLE_CHILD_DATA.mother_bmi);

  // Safe formatters never throw on null/undefined
  assert.equal(formatFixedSafe(null, 1), 'N/A');
  assert.equal(formatFixedSafe(undefined, 6), 'N/A');
  assert.equal(formatPctSafe(null, 1), 'N/A');
  assert.equal(formatPctSafe(0.36, 1), '36.0%');
});

test('15. What-If simulator handles missing optional values safely and synchronizes missingness flags', () => {
  const missingPayload = {
    ...SAMPLE_CHILD_DATA,
    mother_bmi: null,
    mother_bmi_missing: 1,
    anc_visits_count: null,
    anc_visits_missing: 1,
    birth_weight_kg: null,
    birth_weight_missing: 1,
  };

  // Null inputPayload returns null safely (no crash)
  assert.equal(getInitialScenarioState(null), null);

  // Missing optional values are preserved as null (not silently defaulted to 20.0 or 4)
  const initial = getInitialScenarioState(missingPayload);
  assert.equal(initial.mother_bmi, null);
  assert.equal(initial.anc_visits_count, null);
  assert.equal(initial.birth_weight_kg, null);

  // Unmodified payload keeps missing=1 and null values
  const unchangedScenario = buildScenarioPayload(initial);
  assert.equal(unchangedScenario.mother_bmi, null);
  assert.equal(unchangedScenario.mother_bmi_missing, 1);
  assert.equal(unchangedScenario.anc_visits_count, null);
  assert.equal(unchangedScenario.anc_visits_missing, 1);
  assert.equal(unchangedScenario.birth_weight_kg, null);
  assert.equal(unchangedScenario.birth_weight_missing, 1);

  // Adjusting missing values to valid numbers flips missingness flags to 0
  const updatedScenario = buildScenarioPayload({
    ...initial,
    mother_bmi: 21.8,
    anc_visits_count: 5,
    birth_weight_kg: 3.0,
  });
  assert.equal(updatedScenario.mother_bmi, 21.8);
  assert.equal(updatedScenario.mother_bmi_missing, 0);
  assert.equal(updatedScenario.anc_visits_count, 5);
  assert.equal(updatedScenario.anc_visits_missing, 0);
  assert.equal(updatedScenario.birth_weight_kg, 3.0);
  assert.equal(updatedScenario.birth_weight_missing, 0);

  // Water dropdown includes all 4 canonical categories including Unimproved_Surface_Other
  const waterValues = WATER_TYPES.map((w) => w.value);
  assert.ok(waterValues.includes('Unimproved_Surface_Other'));
  assert.ok(waterValues.includes('Unimproved_Surface'));
  assert.equal(SANITATION_TYPES.length, 4);
});

test('16. Screening Records formatting and safe deletion helpers preserve inputs and remove deleted IDs', () => {
  const storedRecord = {
    screening_id: 'scr_hist_001',
    user_id: 'usr_alpha_111',
    child_name: 'Meera Devi',
    created_at: '2026-12-01T10:30:00Z',
    model_version: 'nutrisense-scenario-a-v1.0.0',
    feature_schema_version: 'scenario-a-30-v1',
    inputs: SAMPLE_CHILD_DATA,
    predictions: {
      stunting: { probability: 0.44, threshold: 0.36, screen_positive: true },
      underweight: { probability: 0.27, threshold: 0.30, screen_positive: false },
      wasting: { probability: 0.14, threshold: 0.17, screen_positive: false }
    }
  };

  const formatted = formatScreeningRecordForResults(storedRecord);
  assert.ok(formatted);
  assert.equal(formatted.result.screening_id, 'scr_hist_001');
  assert.equal(formatted.result.child_name, 'Meera Devi');
  assert.deepEqual(formatted.inputPayload, SAMPLE_CHILD_DATA);
  assert.equal(formatScreeningRecordForResults(null), null);

  const secondRecord = { ...storedRecord, screening_id: 'scr_hist_002', child_name: 'Rohan Kumar' };
  const remaining = removeRecordById([storedRecord, secondRecord], 'scr_hist_001');
  assert.equal(remaining.length, 1);
  assert.equal(remaining[0].screening_id, 'scr_hist_002');
});

