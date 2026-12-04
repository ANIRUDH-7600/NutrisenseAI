/**
 * Pure helpers for preserving active screening state across navigation/tabs
 * and building safe What-If counterfactual payloads without silent input mutation.
 */

export const ACTIVE_SCREENING_STORAGE_KEY = 'nutrisense_active_screening';

function getSessionStorageSafe(storage) {
  if (storage) return storage;
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      return window.sessionStorage;
    }
  } catch {
    return null;
  }
  return null;
}

export function saveActiveScreening(sessionData, storage = null) {
  const store = getSessionStorageSafe(storage);
  if (!store || !sessionData || !sessionData.result) return;
  try {
    store.setItem(
      ACTIVE_SCREENING_STORAGE_KEY,
      JSON.stringify({
        result: sessionData.result,
        inputPayload: sessionData.inputPayload || null,
      })
    );
  } catch {
    // Ignore storage quota or serialization errors
  }
}

export function loadActiveScreening(storage = null) {
  const store = getSessionStorageSafe(storage);
  if (!store) return null;
  try {
    const raw = store.getItem(ACTIVE_SCREENING_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (parsed && parsed.result && parsed.result.predictions) {
      return {
        result: parsed.result,
        inputPayload: parsed.inputPayload || null,
      };
    }
    return null;
  } catch {
    return null;
  }
}

export function clearActiveScreening(storage = null) {
  const store = getSessionStorageSafe(storage);
  if (!store) return;
  try {
    store.removeItem(ACTIVE_SCREENING_STORAGE_KEY);
  } catch {
    // Ignore storage errors
  }
}

/**
 * Resolves the active screening result and original input payload from
 * router location.state, React app state, or sessionStorage fallback.
 */
export function resolveResultsViewState(locationState, appSession, storage = null) {
  const stored = loadActiveScreening(storage);

  const resultData =
    locationState?.result ||
    appSession?.result ||
    stored?.result ||
    null;

  const inputPayload =
    locationState?.inputPayload ||
    locationState?.result?.inputs ||
    appSession?.inputPayload ||
    resultData?.inputs ||
    stored?.inputPayload ||
    null;

  return { resultData, inputPayload };
}

/**
 * Safely formats a numeric value without calling .toFixed() on null/undefined/NaN.
 */
export function formatFixedSafe(value, decimals = 1, fallback = 'N/A') {
  if (value === null || value === undefined || value === '') return fallback;
  const num = Number(value);
  if (!Number.isFinite(num)) return fallback;
  return num.toFixed(decimals);
}

export function formatPctSafe(value, decimals = 1, fallback = 'N/A') {
  if (value === null || value === undefined || value === '') return fallback;
  const num = Number(value);
  if (!Number.isFinite(num)) return fallback;
  return `${(num * 100).toFixed(decimals)}%`;
}

function parseOptionalNumber(value, integer = false) {
  if (value === null || value === undefined || value === '') return null;
  const num = integer ? parseInt(value, 10) : parseFloat(value);
  return Number.isFinite(num) ? num : null;
}

/**
 * Initializes What-If simulator control state from the original screening payload.
 * Preserves missing optional values (mother_bmi, anc_visits_count, birth_weight_kg) as null
 * instead of silently injecting synthetic defaults into model inputs.
 */
export function getInitialScenarioState(inputPayload) {
  if (!inputPayload || typeof inputPayload !== 'object') {
    return null;
  }

  return {
    mother_bmi: parseOptionalNumber(inputPayload.mother_bmi, false),
    birth_weight_kg: parseOptionalNumber(inputPayload.birth_weight_kg, false),
    anc_visits_count: parseOptionalNumber(inputPayload.anc_visits_count, true),
    still_breastfeeding:
      inputPayload.still_breastfeeding !== undefined && inputPayload.still_breastfeeding !== null
        ? parseInt(inputPayload.still_breastfeeding, 10)
        : 0,
    diarrhea_recent:
      inputPayload.diarrhea_recent !== undefined && inputPayload.diarrhea_recent !== null
        ? parseInt(inputPayload.diarrhea_recent, 10)
        : 0,
    fever_recent:
      inputPayload.fever_recent !== undefined && inputPayload.fever_recent !== null
        ? parseInt(inputPayload.fever_recent, 10)
        : 0,
    cough_recent:
      inputPayload.cough_recent !== undefined && inputPayload.cough_recent !== null
        ? parseInt(inputPayload.cough_recent, 10)
        : 0,
    drinking_water_type: inputPayload.drinking_water_type || 'Improved_Piped',
    sanitation_facility_type: inputPayload.sanitation_facility_type || 'Flush_Toilet',
    clean_cooking_fuel:
      inputPayload.clean_cooking_fuel !== undefined && inputPayload.clean_cooking_fuel !== null
        ? parseInt(inputPayload.clean_cooking_fuel, 10)
        : 1,
  };
}

/**
 * Builds the scenario_inputs payload for POST /api/v1/what-if, keeping missingness flags
 * synchronized with optional values so stale flags never leak into simulation.
 */
export function buildScenarioPayload(scenarioInputs) {
  if (!scenarioInputs || typeof scenarioInputs !== 'object') {
    return {};
  }

  const payload = {
    still_breastfeeding: scenarioInputs.still_breastfeeding,
    diarrhea_recent: scenarioInputs.diarrhea_recent,
    fever_recent: scenarioInputs.fever_recent,
    cough_recent: scenarioInputs.cough_recent,
    drinking_water_type: scenarioInputs.drinking_water_type,
    sanitation_facility_type: scenarioInputs.sanitation_facility_type,
    clean_cooking_fuel: scenarioInputs.clean_cooking_fuel,
  };

  const bmi = parseOptionalNumber(scenarioInputs.mother_bmi, false);
  payload.mother_bmi = bmi;
  payload.mother_bmi_missing = bmi === null ? 1 : 0;

  const anc = parseOptionalNumber(scenarioInputs.anc_visits_count, true);
  payload.anc_visits_count = anc;
  payload.anc_visits_missing = anc === null ? 1 : 0;

  const bw = parseOptionalNumber(scenarioInputs.birth_weight_kg, false);
  payload.birth_weight_kg = bw;
  payload.birth_weight_missing = bw === null ? 1 : 0;

  return payload;
}

/**
 * Converts a stored ScreeningRecord from GET /api/v1/screenings into the
 * { result, inputPayload } shape expected by ResultsPage and its sub-tabs.
 */
export function formatScreeningRecordForResults(record) {
  if (!record || !record.predictions) {
    return null;
  }

  return {
    result: {
      success: true,
      screening_id: record.screening_id || null,
      child_name: record.child_name || 'Anonymous Child',
      created_at: record.created_at || null,
      model_version: record.model_version || 'nutrisense-scenario-a-v1.0.0',
      feature_schema_version: record.feature_schema_version || 'scenario-a-30-v1',
      predictions: record.predictions,
    },
    inputPayload: record.inputs || null,
  };
}

/**
 * Removes a deleted screening record from local state by screening_id.
 */
export function removeRecordById(records, screeningId) {
  if (!Array.isArray(records)) return [];
  return records.filter((rec) => rec && rec.screening_id !== screeningId);
}

