import React, { useState, useEffect } from 'react';
import {
  Sliders,
  Play,
  RotateCcw,
  ArrowRight,
  TrendingDown,
  TrendingUp,
  CheckCircle,
  AlertTriangle,
  RefreshCw,
  Info,
  ShieldCheck,
  ShieldAlert,
  Sparkles
} from 'lucide-react';
import { apiService } from '../services/api';
import { WATER_TYPES, SANITATION_TYPES } from '../utils/constants';
import {
  getInitialScenarioState,
  buildScenarioPayload,
  formatFixedSafe
} from '../utils/screeningSession';

export default function WhatIfSimulator({ inputPayload, screeningResult }) {
  const [scenarioInputs, setScenarioInputs] = useState(() => getInitialScenarioState(inputPayload));
  const [simulationResult, setSimulationResult] = useState(null);
  const [isSimulating, setIsSimulating] = useState(false);
  const [simError, setSimError] = useState(null);

  // Sync if inputPayload changes
  useEffect(() => {
    setScenarioInputs(getInitialScenarioState(inputPayload));
    setSimulationResult(null);
  }, [inputPayload]);

  if (!inputPayload || !scenarioInputs) {
    return (
      <div className="card" style={{ padding: '2rem', marginTop: '2rem', border: '1px solid var(--border-color)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', color: 'var(--color-primary)' }}>
          <Info size={24} />
          <h3 style={{ margin: 0, fontSize: '1.15rem' }}>What-If Simulator Unavailable</h3>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', marginTop: '0.5rem', marginBottom: 0 }}>
          Original screening input features are required to run counterfactual simulations. Please complete a child screening first.
        </p>
      </div>
    );
  }

  const handleInputChange = (field, value) => {
    setScenarioInputs((prev) => ({
      ...prev,
      [field]: value
    }));
  };

  const handleReset = () => {
    setScenarioInputs(getInitialScenarioState(inputPayload));
    setSimulationResult(null);
    setSimError(null);
  };

  const handleSimulate = async () => {
    if (!inputPayload) return;
    setIsSimulating(true);
    setSimError(null);

    try {
      const scenarioPayload = buildScenarioPayload(scenarioInputs);
      const response = await apiService.simulateWhatIf(inputPayload, scenarioPayload);
      setSimulationResult(response);
    } catch (err) {
      setSimError(err.message || 'Simulation execution failed.');
    } finally {
      setIsSimulating(false);
    }
  };

  return (
    <div style={{ marginTop: '2rem' }}>
      {/* Header */}
      <div style={{ marginBottom: '1.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.25rem' }}>
          <Sliders size={22} style={{ color: 'var(--color-primary)' }} />
          <h2 style={{ fontSize: '1.5rem', margin: 0 }}>What-If / Scenario Simulator</h2>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
          Adjust modifiable healthcare and household factors to simulate counterfactual risk changes.
          <em> The child's original assessment remains unchanged.</em>
        </p>
      </div>

      {/* Simulator Controls Card */}
      <div className="card" style={{ padding: '1.75rem', marginBottom: '1.75rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.25rem', flexWrap: 'wrap', gap: '0.75rem' }}>
          <h3 style={{ fontSize: '1.15rem', margin: 0 }}>Intervention Parameters</h3>
          <button
            type="button"
            onClick={handleReset}
            className="btn btn-secondary btn-sm"
            style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}
          >
            <RotateCcw size={14} />
            Reset to Original Values
          </button>
        </div>

        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
          gap: '1.5rem'
        }}>
          {/* Maternal BMI Slider */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem' }}>
              <label style={{ fontWeight: 600, color: 'var(--text-main)' }}>
                Maternal BMI (kg/m²)
              </label>
              <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 700, color: 'var(--color-primary)' }}>
                {scenarioInputs.mother_bmi !== null && scenarioInputs.mother_bmi !== undefined
                  ? `${formatFixedSafe(scenarioInputs.mother_bmi, 1)} kg/m²`
                  : 'Unrecorded'}
              </span>
            </div>
            <input
              type="range"
              min="14.0"
              max="35.0"
              step="0.1"
              value={Number.isFinite(Number(scenarioInputs.mother_bmi)) && scenarioInputs.mother_bmi !== null ? scenarioInputs.mother_bmi : 20.0}
              onChange={(e) => handleInputChange('mother_bmi', parseFloat(e.target.value))}
              style={{ width: '100%', cursor: 'pointer', accentColor: 'var(--color-primary)' }}
            />
            <span style={{ fontSize: '0.75rem', color: 'var(--text-subtle)' }}>
              {scenarioInputs.mother_bmi === null
                ? 'Currently unrecorded (missing). Adjust slider to simulate a recorded BMI.'
                : 'Healthy reference range: 18.5 – 24.9 kg/m²'}
            </span>
          </div>

          {/* Antenatal Care (ANC) Visits Slider */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem' }}>
              <label style={{ fontWeight: 600, color: 'var(--text-main)' }}>
                Antenatal Care (ANC) Visits
              </label>
              <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 700, color: 'var(--color-primary)' }}>
                {scenarioInputs.anc_visits_count !== null && scenarioInputs.anc_visits_count !== undefined
                  ? `${scenarioInputs.anc_visits_count} visits`
                  : 'Unrecorded'}
              </span>
            </div>
            <input
              type="range"
              min="0"
              max="10"
              step="1"
              value={Number.isFinite(Number(scenarioInputs.anc_visits_count)) && scenarioInputs.anc_visits_count !== null ? scenarioInputs.anc_visits_count : 4}
              onChange={(e) => handleInputChange('anc_visits_count', parseInt(e.target.value, 10))}
              style={{ width: '100%', cursor: 'pointer', accentColor: 'var(--color-primary)' }}
            />
            <span style={{ fontSize: '0.75rem', color: 'var(--text-subtle)' }}>
              {scenarioInputs.anc_visits_count === null
                ? 'Currently unrecorded (missing). Adjust slider to simulate recorded ANC visits.'
                : 'WHO minimum guideline: ≥ 4 visits'}
            </span>
          </div>

          {/* Drinking Water Source */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
            <label style={{ fontSize: '0.85rem', fontWeight: 600, color: 'var(--text-main)' }}>
              Drinking Water Source
            </label>
            <select
              value={scenarioInputs.drinking_water_type || 'Improved_Piped'}
              onChange={(e) => handleInputChange('drinking_water_type', e.target.value)}
              className="form-select"
              style={{
                width: '100%',
                padding: '0.55rem',
                backgroundColor: 'var(--bg-input)',
                color: 'var(--text-main)',
                border: '1px solid var(--border-color)',
                borderRadius: 'var(--radius-sm)',
                fontSize: '0.85rem'
              }}
            >
              {WATER_TYPES.map((w) => (
                <option key={w.value} value={w.value}>
                  {w.label}
                </option>
              ))}
            </select>
          </div>

          {/* Sanitation Facility Type */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
            <label style={{ fontSize: '0.85rem', fontWeight: 600, color: 'var(--text-main)' }}>
              Sanitation / Toilet Facility
            </label>
            <select
              value={scenarioInputs.sanitation_facility_type || 'Flush_Toilet'}
              onChange={(e) => handleInputChange('sanitation_facility_type', e.target.value)}
              className="form-select"
              style={{
                width: '100%',
                padding: '0.55rem',
                backgroundColor: 'var(--bg-input)',
                color: 'var(--text-main)',
                border: '1px solid var(--border-color)',
                borderRadius: 'var(--radius-sm)',
                fontSize: '0.85rem'
              }}
            >
              {SANITATION_TYPES.map((s) => (
                <option key={s.value} value={s.value}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Binary Toggles Row */}
        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
          gap: '1rem',
          marginTop: '1.5rem',
          paddingTop: '1.25rem',
          borderTop: '1px solid var(--border-color)'
        }}>
          {/* Breastfeeding Current */}
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ fontSize: '0.85rem', color: 'var(--text-main)' }}>Currently Breastfed</span>
            <button
              type="button"
              onClick={() => handleInputChange('still_breastfeeding', scenarioInputs.still_breastfeeding === 1 ? 0 : 1)}
              style={{
                padding: '0.25rem 0.75rem',
                borderRadius: 'var(--radius-full)',
                fontSize: '0.8rem',
                fontWeight: 600,
                border: 'none',
                cursor: 'pointer',
                backgroundColor: scenarioInputs.still_breastfeeding === 1 ? 'var(--color-success)' : 'var(--bg-subtle)',
                color: scenarioInputs.still_breastfeeding === 1 ? 'var(--text-inverse)' : 'var(--text-muted)'
              }}
            >
              {scenarioInputs.still_breastfeeding === 1 ? 'Yes' : 'No'}
            </button>
          </div>

          {/* Diarrhea Recent */}
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ fontSize: '0.85rem', color: 'var(--text-main)' }}>Recent Diarrhea (2 wks)</span>
            <button
              type="button"
              onClick={() => handleInputChange('diarrhea_recent', scenarioInputs.diarrhea_recent === 1 ? 0 : 1)}
              style={{
                padding: '0.25rem 0.75rem',
                borderRadius: 'var(--radius-full)',
                fontSize: '0.8rem',
                fontWeight: 600,
                border: 'none',
                cursor: 'pointer',
                backgroundColor: scenarioInputs.diarrhea_recent === 1 ? 'var(--color-danger)' : 'var(--color-success-light)',
                color: scenarioInputs.diarrhea_recent === 1 ? '#ffffff' : 'var(--color-success)'
              }}
            >
              {scenarioInputs.diarrhea_recent === 1 ? 'Yes (Ill)' : 'No (Healthy)'}
            </button>
          </div>

          {/* Fever Recent */}
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ fontSize: '0.85rem', color: 'var(--text-main)' }}>Recent Fever (2 wks)</span>
            <button
              type="button"
              onClick={() => handleInputChange('fever_recent', scenarioInputs.fever_recent === 1 ? 0 : 1)}
              style={{
                padding: '0.25rem 0.75rem',
                borderRadius: 'var(--radius-full)',
                fontSize: '0.8rem',
                fontWeight: 600,
                border: 'none',
                cursor: 'pointer',
                backgroundColor: scenarioInputs.fever_recent === 1 ? 'var(--color-danger)' : 'var(--color-success-light)',
                color: scenarioInputs.fever_recent === 1 ? '#ffffff' : 'var(--color-success)'
              }}
            >
              {scenarioInputs.fever_recent === 1 ? 'Yes (Ill)' : 'No (Healthy)'}
            </button>
          </div>

          {/* Clean Cooking Fuel */}
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span style={{ fontSize: '0.85rem', color: 'var(--text-main)' }}>Clean Cooking Fuel (LPG)</span>
            <button
              type="button"
              onClick={() => handleInputChange('clean_cooking_fuel', scenarioInputs.clean_cooking_fuel === 1 ? 0 : 1)}
              style={{
                padding: '0.25rem 0.75rem',
                borderRadius: 'var(--radius-full)',
                fontSize: '0.8rem',
                fontWeight: 600,
                border: 'none',
                cursor: 'pointer',
                backgroundColor: scenarioInputs.clean_cooking_fuel === 1 ? 'var(--color-success)' : 'var(--bg-subtle)',
                color: scenarioInputs.clean_cooking_fuel === 1 ? 'var(--text-inverse)' : 'var(--text-muted)'
              }}
            >
              {scenarioInputs.clean_cooking_fuel === 1 ? 'Clean' : 'Solid / Biomass'}
            </button>
          </div>
        </div>

        {/* Run Simulation Action Button */}
        <div style={{ marginTop: '1.75rem', display: 'flex', justifyContent: 'center' }}>
          <button
            type="button"
            onClick={handleSimulate}
            disabled={isSimulating}
            className="btn btn-primary"
            style={{
              padding: '0.75rem 2rem',
              fontSize: '1rem',
              display: 'flex',
              alignItems: 'center',
              gap: '0.5rem',
              cursor: isSimulating ? 'not-allowed' : 'pointer'
            }}
          >
            {isSimulating ? (
              <>
                <RefreshCw size={18} className="spin" />
                Executing Scenario Simulation...
              </>
            ) : (
              <>
                <Play size={18} />
                Simulate Scenario
              </>
            )}
          </button>
        </div>

        {simError && (
          <div style={{ marginTop: '1rem', padding: '0.75rem', backgroundColor: 'var(--color-danger-light)', borderRadius: 'var(--radius-sm)', color: 'var(--color-danger)', fontSize: '0.85rem', textAlign: 'center' }}>
            {simError}
          </div>
        )}
      </div>

      {/* Simulation Results Display */}
      {simulationResult && (
        <div style={{ animation: 'fadeIn 0.3s ease' }}>
          {/* Summary Banner */}
          <div style={{
            padding: '1.25rem 1.5rem',
            backgroundColor: simulationResult.summary.average_risk_improvement_points >= 0
              ? 'var(--color-success-light)'
              : 'var(--color-danger-light)',
            border: `1px solid ${simulationResult.summary.average_risk_improvement_points >= 0 ? 'var(--color-success-border)' : 'var(--color-danger-border)'}`,
            borderRadius: 'var(--radius-md)',
            marginBottom: '1.75rem',
            display: 'flex',
            alignItems: 'center',
            gap: '1rem',
            flexWrap: 'wrap'
          }}>
            <div style={{
              width: '2.75rem',
              height: '2.75rem',
              borderRadius: 'var(--radius-full)',
              backgroundColor: simulationResult.summary.average_risk_improvement_points >= 0
                ? 'rgba(16, 185, 129, 0.2)'
                : 'rgba(244, 63, 94, 0.2)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: simulationResult.summary.average_risk_improvement_points >= 0
                ? 'var(--color-success)'
                : 'var(--color-danger)',
              flexShrink: 0
            }}>
              {simulationResult.summary.average_risk_improvement_points >= 0 ? (
                <TrendingDown size={24} />
              ) : (
                <TrendingUp size={24} />
              )}
            </div>
            <div>
              <strong style={{ fontSize: '1.1rem', color: simulationResult.summary.average_risk_improvement_points >= 0 ? '#34d399' : '#fb7185' }}>
                {simulationResult.summary.overall_verdict}
              </strong>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-main)', marginTop: '0.2rem', margin: 0 }}>
                Screen-positive conditions changed from <strong>{simulationResult.summary.original_positive_count}</strong> to <strong>{simulationResult.summary.scenario_positive_count}</strong>.
              </p>
            </div>
          </div>

          {/* Condition Comparisons Grid */}
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
            gap: '1.25rem',
            marginBottom: '1.75rem'
          }}>
            {['stunting', 'underweight', 'wasting'].map((targetKey) => {
              const comp = simulationResult.comparisons[targetKey];
              if (!comp) return null;

              const isImproved = comp.improvement_percentage_points > 0;
              const isWorsened = comp.improvement_percentage_points < 0;

              return (
                <div key={targetKey} className="card" style={{ padding: '1.5rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
                    <h3 style={{ fontSize: '1.15rem', margin: 0 }}>{comp.target_title}</h3>
                    <span style={{
                      fontSize: '0.725rem',
                      fontWeight: 700,
                      padding: '0.2rem 0.5rem',
                      borderRadius: 'var(--radius-full)',
                      backgroundColor: comp.badge === 'success'
                        ? 'var(--color-success-light)'
                        : comp.badge === 'danger'
                        ? 'var(--color-danger-light)'
                        : 'var(--bg-subtle)',
                      color: comp.badge === 'success'
                        ? 'var(--color-success)'
                        : comp.badge === 'danger'
                        ? 'var(--color-danger)'
                        : 'var(--text-muted)'
                    }}>
                      {comp.status_shift}
                    </span>
                  </div>

                  {/* Side by side probabilities */}
                  <div style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '0.85rem 1rem',
                    backgroundColor: 'var(--bg-subtle)',
                    borderRadius: 'var(--radius-md)',
                    border: '1px solid var(--border-color)',
                    marginBottom: '1rem'
                  }}>
                    {/* Current */}
                    <div>
                      <span style={{ fontSize: '0.725rem', color: 'var(--text-subtle)', textTransform: 'uppercase' }}>Current</span>
                      <div style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--text-main)' }}>
                        {comp.original.probability_pct}%
                      </div>
                      <span style={{ fontSize: '0.7rem', color: comp.original.screen_positive ? 'var(--color-danger)' : 'var(--color-success)' }}>
                        {comp.original.screen_positive ? 'Screen Positive' : 'Below Threshold'}
                      </span>
                    </div>

                    <ArrowRight size={20} style={{ color: 'var(--text-subtle)' }} />

                    {/* Scenario */}
                    <div style={{ textAlign: 'right' }}>
                      <span style={{ fontSize: '0.725rem', color: 'var(--text-subtle)', textTransform: 'uppercase' }}>Scenario</span>
                      <div style={{
                        fontSize: '1.25rem',
                        fontWeight: 700,
                        color: isImproved ? 'var(--color-success)' : isWorsened ? 'var(--color-danger)' : 'var(--text-main)'
                      }}>
                        {comp.scenario.probability_pct}%
                      </div>
                      <span style={{ fontSize: '0.7rem', color: comp.scenario.screen_positive ? 'var(--color-danger)' : 'var(--color-success)' }}>
                        {comp.scenario.screen_positive ? 'Screen Positive' : 'Below Threshold'}
                      </span>
                    </div>
                  </div>

                  {/* Risk Delta Metric */}
                  <div style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    marginBottom: '1rem',
                    fontSize: '0.85rem'
                  }}>
                    <span style={{ color: 'var(--text-muted)' }}>Net Risk Delta:</span>
                    <strong style={{
                      color: isImproved ? 'var(--color-success)' : isWorsened ? 'var(--color-danger)' : 'var(--text-muted)'
                    }}>
                      {isImproved
                        ? `▼ ${comp.improvement_percentage_points} percentage points improvement`
                        : isWorsened
                        ? `▲ ${Math.abs(comp.improvement_percentage_points)} percentage points increase`
                        : '0.0 percentage points (Unchanged)'}
                    </strong>
                  </div>

                  {/* Scenario Explanation for this condition */}
                  <div style={{ borderTop: '1px solid var(--border-color)', paddingTop: '0.85rem' }}>
                    <span style={{ fontSize: '0.75rem', fontWeight: 700, color: 'var(--text-subtle)', textTransform: 'uppercase' }}>
                      Why did this prediction change?
                    </span>
                    <ul style={{ listStyle: 'none', padding: 0, margin: '0.4rem 0 0 0', display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
                      {comp.target_reasons.map((reason, rIdx) => (
                        <li key={rIdx} style={{ fontSize: '0.8rem', color: 'var(--text-muted)', lineHeight: '1.4' }}>
                          ✓ {reason}
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
