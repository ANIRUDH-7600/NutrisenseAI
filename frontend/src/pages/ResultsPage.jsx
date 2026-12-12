import React, { useState } from 'react';
import { useLocation, Link, useNavigate } from 'react-router-dom';
import {
  ShieldAlert,
  ShieldCheck,
  ArrowLeft,
  Printer,
  Info,
  AlertTriangle,
  CheckCircle,
  HeartPulse,
  BarChart3,
  Sparkles,
  Apple,
  Sliders,
  ChevronRight,
  Award
} from 'lucide-react';
import ExplainableDashboard from '../components/ExplainableDashboard';
import PersonalizedRecommendations from '../components/PersonalizedRecommendations';
import WhatIfSimulator from '../components/WhatIfSimulator';
import ModelPerformanceView from '../components/ModelPerformanceView';
import {
  resolveResultsViewState,
  saveActiveScreening,
  formatFixedSafe,
  formatPctSafe
} from '../utils/screeningSession';

export default function ResultsPage({ screeningSession, screeningResult }) {
  const location = useLocation();
  const navigate = useNavigate();
  const [activeTab, setActiveTab] = useState('overview');

  const fallbackSession =
    screeningSession ||
    (screeningResult ? { result: screeningResult, inputPayload: screeningResult?.inputs || null } : null);

  // Retrieve result and original input payload from location state, app state, or sessionStorage
  const { resultData, inputPayload } = resolveResultsViewState(location.state, fallbackSession);

  if (location.state?.result) {
    saveActiveScreening({ result: location.state.result, inputPayload });
  }

  if (!resultData || !resultData.predictions) {
    return (
      <div className="container" style={{ paddingTop: '4rem', textAlign: 'center', maxWidth: '600px' }}>
        <div className="card" style={{ padding: '3rem 2rem' }}>
          <div style={{
            width: '3.5rem',
            height: '3.5rem',
            borderRadius: 'var(--radius-full)',
            backgroundColor: 'var(--color-primary-light)',
            color: 'var(--color-primary)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            margin: '0 auto 1.5rem'
          }}>
            <Sparkles size={28} />
          </div>
          <h2 style={{ fontSize: '1.5rem', marginBottom: '0.75rem' }}>No Active Screening Results</h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.95rem', marginBottom: '1.75rem' }}>
            To view childhood undernutrition risk intelligence, please complete the Scenario-A child screening form.
          </p>
          <Link to="/screen" className="btn btn-primary">
            Start Child Screening
          </Link>
        </div>
      </div>
    );
  }

  const { predictions, model_version, feature_schema_version } = resultData;
  const childName = resultData.child_name || location.state?.inputPayload?.child_name || 'Anonymous Child';

  const handlePrint = () => {
    window.print();
  };

  const renderTargetCard = (targetKey, title, subtitle, iconComponent) => {
    const data = predictions[targetKey];
    if (!data) return null;

    const probPct = formatPctSafe(data.probability, 1);
    const threshPct = formatPctSafe(data.threshold, 1);
    const probWidthPct = Number.isFinite(Number(data.probability))
      ? Math.min(Number(data.probability) * 100, 100)
      : 0;
    const threshLeftPct = Number.isFinite(Number(data.threshold))
      ? Math.min(Math.max(Number(data.threshold) * 100, 0), 100)
      : 0;
    const isPositive = Boolean(data.screen_positive);

    return (
      <div key={targetKey} className={`result-card ${isPositive ? 'positive' : 'negative'}`}>
        <div>
          {/* Card Header */}
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', minWidth: 0, flex: '1 1 140px' }}>
              <div style={{
                width: '2.5rem',
                height: '2.5rem',
                flexShrink: 0,
                borderRadius: 'var(--radius-md)',
                backgroundColor: isPositive ? 'var(--color-danger-light)' : 'var(--color-success-light)',
                color: isPositive ? 'var(--color-danger)' : 'var(--color-success)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center'
              }}>
                {iconComponent}
              </div>
              <div>
                <h3 style={{ fontSize: '1.25rem', textTransform: 'capitalize' }}>{title}</h3>
                <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{subtitle}</span>
              </div>
            </div>

            <span className={`result-card-badge ${isPositive ? 'badge-positive' : 'badge-negative'}`}>
              {isPositive ? <ShieldAlert size={14} /> : <ShieldCheck size={14} />}
              {isPositive ? 'Screen Positive' : 'Screen Negative'}
            </span>
          </div>

          {/* Probability Metric */}
          <div className="metric-row">
            <div>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                Predicted Probability
              </span>
              <div className="metric-value" style={{ color: isPositive ? 'var(--color-danger)' : 'var(--color-success)' }}>
                {probPct}
              </div>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-subtle)' }}>
                Unrounded: {formatFixedSafe(data.probability, 6)}
              </span>
            </div>
            <div style={{ textAlign: 'right' }}>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                Decision Threshold
              </span>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, color: 'var(--text-main)' }}>
                {threshPct}
              </div>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-subtle)' }}>
                Rule: Prob &gt;= {data.threshold ?? 'N/A'}
              </span>
            </div>
          </div>

          {/* Visual Comparison Progress Bar */}
          <div className="progress-bar-wrap" title={`Probability: ${probPct}, Threshold: ${threshPct}`}>
            <div
              className={`progress-bar-fill ${isPositive ? 'fill-positive' : 'fill-negative'}`}
              style={{ width: `${probWidthPct}%` }}
            />
            {/* Threshold Line Marker */}
            <div
              className="threshold-marker"
              style={{ left: `${threshLeftPct}%` }}
              title={`Decision Threshold: ${threshPct}`}
            />
          </div>
        </div>

        {/* Interpretation & Model Info */}
        <div style={{ marginTop: '1.25rem', paddingTop: '1rem', borderTop: '1px solid var(--border-color)' }}>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', lineHeight: '1.45', marginBottom: '0.75rem' }}>
            {isPositive
              ? 'The predicted probability is above the validation-derived operational decision threshold, indicating elevated statistical risk for risk-based screening support.'
              : 'The predicted probability is below the validation-derived operational decision threshold. This screening-support result does not rule out undernutrition.'}
          </p>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem', color: 'var(--text-subtle)' }}>
            <span>Model: {data.model_family} ({data.condition})</span>
            <span>Scenario A Screening Support</span>
          </div>
        </div>
      </div>
    );
  };

  const positiveCount = Object.values(predictions).filter((p) => p.screen_positive).length;

  const tabs = [
    { id: 'overview', label: 'Screening Overview', icon: <HeartPulse size={16} /> },
    { id: 'explain', label: 'Explainable AI Dashboard', icon: <Sparkles size={16} /> },
    { id: 'recommendations', label: 'Nutrition Plan', icon: <Apple size={16} /> },
    { id: 'whatif', label: 'What-If Simulator', icon: <Sliders size={16} /> },
    { id: 'performance', label: 'Model Performance & Evidence', icon: <Award size={16} /> }
  ];

  return (
    <div className="container" style={{ paddingTop: '2rem', maxWidth: '1120px' }}>
      {/* Results Header */}
      <div className="page-header-row">
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.25rem', flexWrap: 'wrap' }}>
            <h1>
              {childName && childName !== 'Anonymous Child' ? `Screening for ${childName}` : 'Screening Risk Dashboard'}
            </h1>
            <span style={{
              fontSize: '0.75rem',
              fontWeight: 700,
              padding: '0.2rem 0.6rem',
              borderRadius: 'var(--radius-full)',
              backgroundColor: 'var(--bg-subtle)',
              color: 'var(--text-muted)'
            }}>
              {model_version}
            </span>
          </div>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.925rem' }}>
            {childName && childName !== 'Anonymous Child' && (
              <strong style={{ color: 'var(--color-primary)' }}>Child: {childName} • </strong>
            )}
            Non-invasive Scenario-A community risk evaluation across three pediatric undernutrition conditions.
          </p>
        </div>

        <div className="action-btn-group">
          <button onClick={handlePrint} className="btn btn-secondary btn-sm" title="Print results dashboard">
            <Printer size={15} />
            Print Summary
          </button>
          <Link to="/screen" className="btn btn-primary btn-sm">
            <ArrowLeft size={15} />
            New Screening
          </Link>
        </div>
      </div>

      {/* Navigation Tabs Pill Bar */}
      <div style={{
        display: 'flex',
        flexWrap: 'wrap',
        gap: '0.4rem',
        padding: '0.4rem',
        backgroundColor: 'var(--bg-card)',
        borderRadius: 'var(--radius-md)',
        border: '1px solid var(--border-color)',
        marginBottom: '2rem'
      }}>
        {tabs.map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '0.45rem',
                padding: '0.55rem 0.9rem',
                borderRadius: 'var(--radius-sm)',
                fontSize: '0.85rem',
                fontWeight: 600,
                border: 'none',
                cursor: 'pointer',
                backgroundColor: isActive ? 'var(--color-primary)' : 'transparent',
                color: isActive ? 'var(--text-inverse)' : 'var(--text-main)',
                transition: 'all var(--transition-fast)',
                whiteSpace: 'nowrap',
                flexShrink: 0
              }}
            >
              {tab.icon}
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Tab 1: Overview */}
      {activeTab === 'overview' && (
        <>
          {/* Summary Status Banner */}
          <div
            className="results-summary-banner"
            style={{
              backgroundColor: positiveCount > 0 ? 'var(--color-danger-light)' : 'var(--color-success-light)',
              border: `1px solid ${positiveCount > 0 ? 'var(--color-danger-border)' : 'var(--color-success-border)'}`,
              marginBottom: '2rem'
            }}
          >
            <div style={{
              width: '3rem',
              height: '3rem',
              borderRadius: 'var(--radius-full)',
              backgroundColor: positiveCount > 0 ? 'rgba(244, 63, 94, 0.2)' : 'rgba(16, 185, 129, 0.2)',
              border: `1px solid ${positiveCount > 0 ? 'rgba(244, 63, 94, 0.4)' : 'rgba(16, 185, 129, 0.4)'}`,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: positiveCount > 0 ? 'var(--color-danger)' : 'var(--color-success)',
              flexShrink: 0
            }}>
              {positiveCount > 0 ? <AlertTriangle size={24} /> : <CheckCircle size={24} />}
            </div>
            <div>
              <strong style={{ fontSize: '1.1rem', color: positiveCount > 0 ? '#fb7185' : '#34d399' }}>
                {positiveCount > 0
                  ? `${positiveCount} of 3 Undernutrition Indicators Flagged Screen-Positive`
                  : 'All 3 Undernutrition Indicators Below Screening Threshold'}
              </strong>
              <p style={{ fontSize: '0.875rem', color: 'var(--text-main)', marginTop: '0.2rem' }}>
                {positiveCount > 0
                  ? 'This screening-support result indicates elevated estimated risk for risk-based prioritization. It is not a diagnosis or a treatment recommendation.'
                  : 'All three estimates are below their validation-derived operational decision thresholds. A below-threshold result does not rule out undernutrition.'}
              </p>
            </div>
          </div>

          {/* Results Cards Grid */}
          <div className="results-grid" style={{ marginBottom: '2rem' }}>
            {renderTargetCard('stunting', 'Stunting', 'Chronic Undernutrition (HAZ < -2 SD)', <HeartPulse size={22} />)}
            {renderTargetCard('underweight', 'Underweight', 'Composite Growth Deficit (WAZ < -2 SD)', <BarChart3 size={22} />)}
            {renderTargetCard('wasting', 'Wasting', 'Acute Malnutrition (WHZ < -2 SD)', <ShieldAlert size={22} />)}
          </div>

          {/* Quick Action Navigation Cards leading to new features */}
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
            gap: '1rem',
            marginBottom: '2.5rem'
          }}>
            <div
              onClick={() => setActiveTab('explain')}
              className="card"
              style={{
                padding: '1.25rem',
                cursor: 'pointer',
                border: '1px solid var(--border-color)',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                transition: 'border-color var(--transition-fast)'
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                <div style={{
                  width: '2.5rem',
                  height: '2.5rem',
                  borderRadius: 'var(--radius-md)',
                  backgroundColor: 'var(--color-primary-light)',
                  color: 'var(--color-primary)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center'
                }}>
                  <Sparkles size={20} />
                </div>
                <div>
                  <h4 style={{ fontSize: '1rem', margin: 0 }}>Why This Prediction?</h4>
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Explore SHAP feature attribution</span>
                </div>
              </div>
              <ChevronRight size={18} style={{ color: 'var(--text-subtle)' }} />
            </div>

            <div
              onClick={() => setActiveTab('recommendations')}
              className="card"
              style={{
                padding: '1.25rem',
                cursor: 'pointer',
                border: '1px solid var(--border-color)',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                transition: 'border-color var(--transition-fast)'
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                <div style={{
                  width: '2.5rem',
                  height: '2.5rem',
                  borderRadius: 'var(--radius-md)',
                  backgroundColor: 'var(--color-success-light)',
                  color: 'var(--color-success)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center'
                }}>
                  <Apple size={20} />
                </div>
                <div>
                  <h4 style={{ fontSize: '1rem', margin: 0 }}>Personalized Nutrition Plan</h4>
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Daily targets & foods</span>
                </div>
              </div>
              <ChevronRight size={18} style={{ color: 'var(--text-subtle)' }} />
            </div>

            <div
              onClick={() => setActiveTab('whatif')}
              className="card"
              style={{
                padding: '1.25rem',
                cursor: 'pointer',
                border: '1px solid var(--border-color)',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                transition: 'border-color var(--transition-fast)'
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                <div style={{
                  width: '2.5rem',
                  height: '2.5rem',
                  borderRadius: 'var(--radius-md)',
                  backgroundColor: 'rgba(245, 158, 11, 0.1)',
                  color: 'var(--color-warning)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center'
                }}>
                  <Sliders size={20} />
                </div>
                <div>
                  <h4 style={{ fontSize: '1rem', margin: 0 }}>What-If Scenario Simulator</h4>
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Simulate lifestyle & care interventions</span>
                </div>
              </div>
              <ChevronRight size={18} style={{ color: 'var(--text-subtle)' }} />
            </div>

            <div
              onClick={() => setActiveTab('performance')}
              className="card"
              style={{
                padding: '1.25rem',
                cursor: 'pointer',
                border: '1px solid var(--border-color)',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                transition: 'border-color var(--transition-fast)'
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                <div style={{
                  width: '2.5rem',
                  height: '2.5rem',
                  borderRadius: 'var(--radius-md)',
                  backgroundColor: 'rgba(99, 102, 241, 0.1)',
                  color: '#6366f1',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center'
                }}>
                  <Award size={20} />
                </div>
                <div>
                  <h4 style={{ fontSize: '1rem', margin: 0 }}>Model Performance & Evidence</h4>
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>5-family benchmark & CIs</span>
                </div>
              </div>
              <ChevronRight size={18} style={{ color: 'var(--text-subtle)' }} />
            </div>
          </div>

          {/* Screening-Support Interpretation */}
          <div className="card" style={{ marginBottom: '2.5rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
              <Info size={20} color="var(--color-primary)" />
              <h3 style={{ fontSize: '1.15rem' }}>Screening-Support Interpretation</h3>
            </div>
            <p style={{ fontSize: '0.875rem', color: 'var(--text-muted)', lineHeight: '1.5', marginBottom: '0' }}>
              NutriSense AI provides community pre-screening support only. Results are statistical risk estimates, not a clinical diagnosis,
              clinical triage, treatment recommendation, or replacement for professional assessment and established public-health procedures.
            </p>
          </div>
        </>
      )}

      {/* Tab 2: Explainable AI Dashboard */}
      {activeTab === 'explain' && (
        <ExplainableDashboard inputPayload={inputPayload} screeningResult={resultData} />
      )}

      {/* Tab 3: Personalized Nutrition Recommendations */}
      {activeTab === 'recommendations' && (
        <PersonalizedRecommendations inputPayload={inputPayload} screeningResult={resultData} />
      )}

      {/* Tab 4: What-If Scenario Simulator */}
      {activeTab === 'whatif' && (
        <WhatIfSimulator inputPayload={inputPayload} screeningResult={resultData} />
      )}

      {/* Tab 5: Model Performance & Benchmark Evidence */}
      {activeTab === 'performance' && (
        <ModelPerformanceView />
      )}

      {/* Navigation Footer */}
      <div className="results-footer-nav" style={{ marginTop: '3rem' }}>
        <Link to="/screen" className="btn btn-secondary">
          <ArrowLeft size={16} />
          Screen Another Child
        </Link>
        <Link to="/about" className="btn btn-outline-primary">
          Learn More About Methodology
        </Link>
      </div>
    </div>
  );
}
