import React, { useState, useEffect } from 'react';
import {
  Sparkles,
  HelpCircle,
  TrendingUp,
  TrendingDown,
  CheckCircle,
  AlertTriangle,
  Lightbulb,
  Info,
  RefreshCw,
  HeartPulse,
  BarChart3,
  ShieldAlert,
  ArrowUpRight,
  ArrowDownRight,
  Sliders
} from 'lucide-react';
import { apiService } from '../services/api';

export default function ExplainableDashboard({ inputPayload, screeningResult }) {
  const [activeTarget, setActiveTarget] = useState('stunting');
  const [explainData, setExplainData] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!inputPayload) {
      setIsLoading(false);
      return;
    }

    let isMounted = true;
    async function fetchExplanation() {
      setIsLoading(true);
      setError(null);
      try {
        const response = await apiService.explainScreening(inputPayload);
        if (isMounted) {
          setExplainData(response);
        }
      } catch (err) {
        if (isMounted) {
          setError(err.message || 'Unable to compute model explanation.');
        }
      } finally {
        if (isMounted) {
          setIsLoading(false);
        }
      }
    }

    fetchExplanation();
    return () => {
      isMounted = false;
    };
  }, [inputPayload]);

  if (isLoading) {
    return (
      <div className="card" style={{ padding: '3rem', textAlign: 'center' }}>
        <RefreshCw size={32} className="spin" style={{ color: 'var(--color-primary)', margin: '0 auto 1rem' }} />
        <h3 style={{ fontSize: '1.25rem', marginBottom: '0.5rem' }}>Computing TreeSHAP Explanations...</h3>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
          Evaluating real-time Shapley attributions across the 30 non-invasive features on LightGBM models.
        </p>
      </div>
    );
  }

  if (error || !explainData || !explainData.targets) {
    return (
      <div className="card" style={{ padding: '2rem', border: '1px solid var(--color-danger-border)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', color: 'var(--color-danger)' }}>
          <AlertTriangle size={24} />
          <h4 style={{ margin: 0 }}>Explanation Unavailable</h4>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', marginTop: '0.5rem' }}>
          {error || 'Could not retrieve TreeSHAP feature attributions for this screening record.'}
        </p>
      </div>
    );
  }

  const currentExplanation = explainData.targets[activeTarget];
  const targetTabs = [
    { key: 'stunting', label: 'Stunting', icon: <HeartPulse size={16} />, desc: 'Chronic Undernutrition' },
    { key: 'underweight', label: 'Underweight', icon: <BarChart3 size={16} />, desc: 'Composite Growth Deficit' },
    { key: 'wasting', label: 'Wasting', icon: <ShieldAlert size={16} />, desc: 'Acute Malnutrition' }
  ];

  const maxAbsShap = currentExplanation.top_contributing_factors.reduce(
    (max, item) => Math.max(max, item.abs_shap_value),
    0.001
  );

  return (
    <div style={{ marginTop: '2rem' }}>
      {/* Dashboard Section Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '1.5rem', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.25rem' }}>
            <Sparkles size={20} style={{ color: 'var(--color-primary)' }} />
            <h2 style={{ fontSize: '1.5rem', margin: 0 }}>Explainable AI Dashboard</h2>
          </div>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
            Direct observation-level TreeSHAP attributions answering: <em>"Why did the AI make this prediction?"</em>
          </p>
        </div>

        {/* Target Condition Switcher */}
        <div style={{
          display: 'flex',
          backgroundColor: 'var(--bg-card)',
          borderRadius: 'var(--radius-md)',
          padding: '0.3rem',
          border: '1px solid var(--border-color)',
          gap: '0.25rem'
        }}>
          {targetTabs.map((tab) => {
            const isActive = activeTarget === tab.key;
            const isPos = explainData.targets[tab.key]?.screen_positive;
            return (
              <button
                key={tab.key}
                type="button"
                onClick={() => setActiveTarget(tab.key)}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.4rem',
                  padding: '0.45rem 0.85rem',
                  borderRadius: 'var(--radius-sm)',
                  fontSize: '0.85rem',
                  fontWeight: 600,
                  border: 'none',
                  cursor: 'pointer',
                  backgroundColor: isActive ? 'var(--color-primary)' : 'transparent',
                  color: isActive ? 'var(--text-inverse)' : 'var(--text-main)',
                  transition: 'all var(--transition-fast)'
                }}
              >
                {tab.icon}
                <span>{tab.label}</span>
                <span style={{
                  fontSize: '0.7rem',
                  padding: '0.1rem 0.35rem',
                  borderRadius: 'var(--radius-full)',
                  backgroundColor: isActive
                    ? 'rgba(0,0,0,0.2)'
                    : isPos ? 'var(--color-danger-light)' : 'var(--color-success-light)',
                  color: isActive
                    ? 'inherit'
                    : isPos ? 'var(--color-danger)' : 'var(--color-success)'
                }}>
                  {isPos ? 'Risk' : 'Norm'}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* 1. Prediction Summary Cards */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
        gap: '1rem',
        marginBottom: '1.5rem'
      }}>
        <div className="card" style={{ padding: '1.25rem' }}>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Risk Level Assessment
          </span>
          <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem', marginTop: '0.35rem' }}>
            <span style={{
              fontSize: '1.35rem',
              fontWeight: 700,
              color: currentExplanation.screen_positive ? 'var(--color-danger)' : 'var(--color-success)'
            }}>
              {currentExplanation.risk_level.toUpperCase()}
            </span>
            <span className={`result-card-badge ${currentExplanation.screen_positive ? 'badge-positive' : 'badge-negative'}`} style={{ padding: '0.2rem 0.5rem' }}>
              {currentExplanation.screen_positive ? 'Screen Positive' : 'Screen Negative'}
            </span>
          </div>
          <p style={{ fontSize: '0.8rem', color: 'var(--text-subtle)', marginTop: '0.4rem' }}>
            Condition: {currentExplanation.target_title}
          </p>
        </div>

        <div className="card" style={{ padding: '1.25rem' }}>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Estimated Risk Score
          </span>
          <div style={{ fontSize: '1.75rem', fontWeight: 800, marginTop: '0.2rem', color: currentExplanation.screen_positive ? 'var(--color-danger)' : 'var(--color-success)' }}>
            {currentExplanation.predicted_probability_pct}%
          </div>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-subtle)' }}>
            Operational Threshold: {currentExplanation.threshold_pct}%
          </span>
        </div>

        <div className="card" style={{ padding: '1.25rem' }}>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Model Operational Certainty
          </span>
          <div style={{ fontSize: '1.75rem', fontWeight: 800, marginTop: '0.2rem', color: 'var(--color-primary)' }}>
            {currentExplanation.model_confidence_pct}%
          </div>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-subtle)' }}>
            Based on threshold margin
          </span>
        </div>

        <div className="card" style={{ padding: '1.25rem' }}>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Baseline Model Bias (E[f(x)])
          </span>
          <div style={{ fontSize: '1.35rem', fontWeight: 700, marginTop: '0.45rem', color: 'var(--text-main)', fontFamily: 'var(--font-mono)' }}>
            {currentExplanation.base_log_odds} <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>log-odds</span>
          </div>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-subtle)' }}>
            Shapley reference prior
          </span>
        </div>
      </div>

      {/* Grid: Feature Importance Chart & Dynamic Verbal Explanation */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(460px, 1fr))',
        gap: '1.5rem',
        marginBottom: '1.5rem'
      }}>
        {/* 2 & 4. SHAP Feature Contribution Visualization */}
        <div className="card" style={{ padding: '1.5rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.25rem' }}>
            <div>
              <h3 style={{ fontSize: '1.15rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <BarChart3 size={18} style={{ color: 'var(--color-primary)' }} />
                SHAP Feature Importance
              </h3>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                Relative impact on model log-odds prediction
              </span>
            </div>
            <div style={{ display: 'flex', gap: '0.75rem', fontSize: '0.75rem' }}>
              <span style={{ display: 'flex', alignItems: 'center', gap: '0.3rem', color: 'var(--color-danger)' }}>
                <span style={{ width: 8, height: 8, borderRadius: 2, backgroundColor: 'var(--color-danger)' }} />
                Increases Risk
              </span>
              <span style={{ display: 'flex', alignItems: 'center', gap: '0.3rem', color: 'var(--color-success)' }}>
                <span style={{ width: 8, height: 8, borderRadius: 2, backgroundColor: 'var(--color-success)' }} />
                Reduces Risk
              </span>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
            {currentExplanation.top_contributing_factors.slice(0, 8).map((factor) => {
              const isPositive = factor.direction === 'increases_risk';
              const isZero = factor.direction === 'neutral';
              const barWidthPct = Math.min(100, Math.max(8, (factor.abs_shap_value / maxAbsShap) * 100));

              return (
                <div key={factor.feature} style={{ fontSize: '0.85rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.3rem' }}>
                    <span style={{ fontWeight: 600, color: 'var(--text-main)' }}>
                      {factor.label}
                      <span style={{ color: 'var(--text-subtle)', fontWeight: 400, marginLeft: '0.4rem', fontSize: '0.78rem' }}>
                        ({factor.formatted_value})
                      </span>
                    </span>
                    <span style={{
                      fontWeight: 700,
                      fontFamily: 'var(--font-mono)',
                      color: isPositive ? 'var(--color-danger)' : isZero ? 'var(--text-muted)' : 'var(--color-success)'
                    }}>
                      {factor.shap_value > 0 ? `+${factor.shap_value.toFixed(4)}` : factor.shap_value.toFixed(4)}
                    </span>
                  </div>

                  {/* Horizontal Bar with center-aligned concept */}
                  <div style={{
                    width: '100%',
                    height: '8px',
                    backgroundColor: 'var(--bg-subtle)',
                    borderRadius: 'var(--radius-full)',
                    overflow: 'hidden'
                  }}>
                    <div
                      style={{
                        height: '100%',
                        width: `${barWidthPct}%`,
                        backgroundColor: isPositive ? 'var(--color-danger)' : 'var(--color-success)',
                        borderRadius: 'var(--radius-full)',
                        transition: 'width 0.4s ease'
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* 3. Individual Prediction Dynamic Verbal Explanation */}
        <div className="card" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.3rem' }}>
              <HelpCircle size={18} style={{ color: 'var(--color-primary)' }} />
              <h3 style={{ fontSize: '1.15rem' }}>Why did the AI make this prediction?</h3>
            </div>
            <p style={{ fontSize: '0.825rem', color: 'var(--text-muted)', marginBottom: '1.25rem' }}>
              Dynamically synthesized from individual TreeSHAP attributions for this child's observation vector.
            </p>

            {/* Risk Increasing Factors List */}
            {currentExplanation.risk_increasing_factors.length > 0 && (
              <div style={{ marginBottom: '1.25rem' }}>
                <span style={{
                  fontSize: '0.75rem',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.04em',
                  color: 'var(--color-danger)',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.35rem',
                  marginBottom: '0.5rem'
                }}>
                  <ArrowUpRight size={14} /> Factors Increasing Predicted Risk
                </span>
                <ul style={{ listStyle: 'none', padding: 0, margin: 0, display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
                  {currentExplanation.risk_increasing_factors.slice(0, 4).map((f) => (
                    <li key={f.feature} style={{
                      fontSize: '0.85rem',
                      display: 'flex',
                      alignItems: 'flex-start',
                      gap: '0.5rem',
                      color: 'var(--text-main)',
                      lineHeight: '1.4'
                    }}>
                      <span style={{ color: 'var(--color-danger)', fontWeight: 700 }}>↑</span>
                      <span>
                        <strong>{f.label}</strong> ({f.formatted_value}) contributed <span style={{ color: 'var(--color-danger)', fontWeight: 600 }}>+{f.shap_value.toFixed(3)}</span> to risk log-odds.
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {/* Risk Reducing Factors List */}
            {currentExplanation.risk_reducing_factors.length > 0 && (
              <div>
                <span style={{
                  fontSize: '0.75rem',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  letterSpacing: '0.04em',
                  color: 'var(--color-success)',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.35rem',
                  marginBottom: '0.5rem'
                }}>
                  <ArrowDownRight size={14} /> Protective Factors Reducing Risk
                </span>
                <ul style={{ listStyle: 'none', padding: 0, margin: 0, display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
                  {currentExplanation.risk_reducing_factors.slice(0, 4).map((f) => (
                    <li key={f.feature} style={{
                      fontSize: '0.85rem',
                      display: 'flex',
                      alignItems: 'flex-start',
                      gap: '0.5rem',
                      color: 'var(--text-main)',
                      lineHeight: '1.4'
                    }}>
                      <span style={{ color: 'var(--color-success)', fontWeight: 700 }}>↓</span>
                      <span>
                        <strong>{f.label}</strong> ({f.formatted_value}) reduced risk log-odds by <span style={{ color: 'var(--color-success)', fontWeight: 600 }}>{Math.abs(f.shap_value).toFixed(3)}</span>.
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          <div style={{
            marginTop: '1.25rem',
            padding: '0.75rem 1rem',
            backgroundColor: 'var(--bg-subtle)',
            borderRadius: 'var(--radius-md)',
            border: '1px solid var(--border-color)',
            fontSize: '0.8rem',
            color: 'var(--text-muted)'
          }}>
            <strong style={{ color: 'var(--text-main)' }}>Summary: </strong>
            {currentExplanation.assessment}
          </div>
        </div>
      </div>

      {/* 6. "What Should I Improve?" Actionable Factors */}
      <div className="card" style={{ padding: '1.5rem', marginBottom: '1.5rem', border: '1px solid var(--color-primary-border)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.35rem' }}>
          <Lightbulb size={20} style={{ color: 'var(--color-warning)' }} />
          <h3 style={{ fontSize: '1.2rem', margin: 0 }}>What Should I Improve? (Actionable Risk Drivers)</h3>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: '1.25rem' }}>
          Modifiable household, feeding, and maternal health factors identified by the model where intervention can lower future malnutrition probability.
        </p>

        {currentExplanation.actionable_improvements.length === 0 ? (
          <div style={{ padding: '1.5rem', textAlign: 'center', color: 'var(--text-muted)' }}>
            <CheckCircle size={24} style={{ color: 'var(--color-success)', margin: '0 auto 0.5rem' }} />
            <p>No high-risk modifiable behavioral factors identified for this condition.</p>
          </div>
        ) : (
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
            gap: '1rem'
          }}>
            {currentExplanation.actionable_improvements.map((item, idx) => (
              <div
                key={item.feature}
                style={{
                  padding: '1rem',
                  backgroundColor: 'var(--bg-card)',
                  borderRadius: 'var(--radius-md)',
                  border: '1px solid var(--border-color)',
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'space-between'
                }}
              >
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '0.5rem' }}>
                    <span style={{ fontWeight: 700, fontSize: '0.95rem', color: 'var(--text-main)' }}>
                      {idx + 1}. {item.label}
                    </span>
                    <span style={{
                      fontSize: '0.7rem',
                      fontWeight: 700,
                      padding: '0.15rem 0.45rem',
                      borderRadius: 'var(--radius-full)',
                      backgroundColor: item.priority === 'High' ? 'var(--color-danger-light)' : 'var(--color-warning-light)',
                      color: item.priority === 'High' ? 'var(--color-danger)' : 'var(--color-warning)'
                    }}>
                      {item.priority} Priority
                    </span>
                  </div>
                  <div style={{ fontSize: '0.8rem', color: 'var(--text-subtle)', marginBottom: '0.5rem' }}>
                    Current status: <strong>{item.current_value}</strong> (+{item.shap_contribution.toFixed(3)} log-odds)
                  </div>
                  <p style={{ fontSize: '0.825rem', color: 'var(--text-muted)', lineHeight: '1.45', margin: 0 }}>
                    {item.guidance}
                  </p>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 5. User Input Summary Table */}
      <div className="card" style={{ padding: '1.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
          <Sliders size={18} style={{ color: 'var(--color-primary)' }} />
          <h3 style={{ fontSize: '1.15rem', margin: 0 }}>Verified Screening Input Variables</h3>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: '1.25rem' }}>
          The exact non-invasive Scenario-A feature values supplied to the machine learning inference engine.
        </p>

        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
          gap: '0.75rem'
        }}>
          {currentExplanation.all_features.map((feat) => (
            <div
              key={feat.feature}
              style={{
                padding: '0.65rem 0.85rem',
                backgroundColor: 'var(--bg-subtle)',
                borderRadius: 'var(--radius-sm)',
                border: '1px solid var(--border-color)',
                fontSize: '0.8rem'
              }}
            >
              <div style={{ color: 'var(--text-subtle)', fontSize: '0.725rem', textTransform: 'uppercase' }}>
                {feat.category}
              </div>
              <div style={{ fontWeight: 600, color: 'var(--text-main)', marginTop: '0.15rem' }}>
                {feat.label}
              </div>
              <div style={{ color: 'var(--color-primary)', marginTop: '0.15rem', fontWeight: 500 }}>
                {feat.formatted_value}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
