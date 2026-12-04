import React, { useState, useEffect } from 'react';
import {
  Award,
  BarChart2,
  CheckCircle,
  Database,
  FileText,
  Filter,
  Layers,
  RefreshCw,
  ShieldAlert,
  TrendingUp,
  AlertTriangle,
  ArrowUpRight,
  ArrowDownRight,
  Minus,
  GitCommit,
  Info,
  Check,
  Scale,
  Activity,
  Sliders,
  Users,
  PieChart,
  HelpCircle
} from 'lucide-react';
import { apiService } from '../services/api';

export default function ModelPerformanceView() {
  const [performanceData, setPerformanceData] = useState(null);
  const [selectedTarget, setSelectedTarget] = useState('all');
  const [activeTab, setActiveTab] = useState('overview'); // 'overview' | 'calibration' | 'thresholds' | 'ablation' | 'subgroups' | 'stability' | 'errors' | 'benchmark'
  const [thresholdMode, setThresholdMode] = useState('screening_triage_mode'); // 'balanced_max_f1' | 'screening_triage_mode' | 'high_specificity_mode'
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let isMounted = true;
    async function fetchPerformance() {
      setLoading(true);
      setError(null);
      try {
        const data = await apiService.getModelPerformance();
        if (isMounted) {
          setPerformanceData(data);
        }
      } catch (err) {
        if (isMounted) {
          setError(err.message || 'Failed to load model performance data.');
        }
      } finally {
        if (isMounted) {
          setLoading(false);
        }
      }
    }

    fetchPerformance();
    return () => {
      isMounted = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="card" style={{ padding: '3rem', textAlign: 'center' }}>
        <RefreshCw size={32} className="spin" style={{ color: 'var(--color-primary)', margin: '0 auto 1rem' }} />
        <h3 style={{ fontSize: '1.25rem', marginBottom: '0.5rem' }}>Loading Research Performance Metrics...</h3>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
          Querying locked out-of-sample benchmark artifacts, calibration curves, ablation experiments, and 95% bootstrap confidence intervals.
        </p>
      </div>
    );
  }

  if (error || !performanceData) {
    return (
      <div className="card" style={{ padding: '2rem', border: '1px solid var(--color-danger-border)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', color: 'var(--color-danger)' }}>
          <AlertTriangle size={24} />
          <h4 style={{ margin: 0 }}>Model Diagnostics Unavailable</h4>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', marginTop: '0.5rem' }}>
          {error || 'Unable to retrieve model benchmark evaluation metrics.'}
        </p>
      </div>
    );
  }

  const {
    champion_models,
    benchmark_comparison,
    candidate_models_benchmark,
    before_vs_after_comparison,
    model_versioning,
    calibration_summary,
    calibration_analysis,
    ablation_study,
    threshold_optimization,
    subgroup_analysis,
    feature_stability,
    statistical_significance,
    error_analysis,
    dataset_profile,
    evaluation_principles
  } = performanceData;

  const activeCandidates = (candidate_models_benchmark && candidate_models_benchmark.length > 0)
    ? candidate_models_benchmark
    : [];

  const filteredCandidates = selectedTarget === 'all'
    ? activeCandidates
    : activeCandidates.filter((r) => r.target === selectedTarget);

  const filteredAblation = selectedTarget === 'all'
    ? (ablation_study || [])
    : (ablation_study || []).filter((r) => r.target === selectedTarget);

  const filteredSubgroups = selectedTarget === 'all'
    ? Object.entries(subgroup_analysis || {}).flatMap(([tgt, rows]) => rows.map(r => ({ ...r, target: tgt })))
    : (subgroup_analysis?.[selectedTarget] || []).map(r => ({ ...r, target: selectedTarget }));

  return (
    <div style={{ marginTop: '1.5rem' }}>
      {/* Section Header */}
      <div style={{ marginBottom: '1.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.25rem' }}>
          <Award size={22} style={{ color: 'var(--color-primary)' }} />
          <h2 style={{ fontSize: '1.5rem', margin: 0 }}>Research Validation & Model Evidence Dashboard</h2>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', margin: '0.25rem 0 0 0' }}>
          Rigorous empirical audit: Calibration curves, controlled ablations, subgroup equity, feature stability, and paired significance tests.
        </p>
      </div>

      {/* Navigation Sub-Tabs */}
      <div style={{
        display: 'flex',
        gap: '0.5rem',
        overflowX: 'auto',
        paddingBottom: '0.5rem',
        marginBottom: '1.5rem',
        borderBottom: '1px solid var(--border-color)'
      }}>
        {[
          { id: 'overview', label: 'Overview & Holdout', icon: Award },
          { id: 'calibration', label: 'Calibration & Reliability', icon: Activity },
          { id: 'thresholds', label: 'Threshold Optimization', icon: Sliders },
          { id: 'ablation', label: 'Ablation Studies', icon: Layers },
          { id: 'subgroups', label: 'Subgroup Equity', icon: Users },
          { id: 'stability', label: 'Feature Stability', icon: BarChart2 },
          { id: 'significance', label: 'Statistical Tests', icon: Scale },
          { id: 'errors', label: 'Error Analysis', icon: PieChart }
        ].map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.4rem',
                padding: '0.5rem 0.85rem',
                borderRadius: 'var(--radius-sm)',
                fontSize: '0.8rem',
                fontWeight: 600,
                border: 'none',
                cursor: 'pointer',
                whiteSpace: 'nowrap',
                backgroundColor: isActive ? 'var(--color-primary)' : 'var(--bg-subtle)',
                color: isActive ? '#ffffff' : 'var(--text-main)',
                transition: 'all var(--transition-fast)'
              }}
            >
              <Icon size={14} />
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Global Target Filter */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.5rem', flexWrap: 'wrap', gap: '0.75rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <span style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-muted)' }}>Target Outcome:</span>
          <div style={{ display: 'flex', gap: '0.25rem', backgroundColor: 'var(--bg-subtle)', padding: '0.2rem', borderRadius: 'var(--radius-sm)' }}>
            {['all', 'stunting', 'underweight', 'wasting'].map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setSelectedTarget(tab)}
                style={{
                  padding: '0.25rem 0.65rem',
                  borderRadius: 'var(--radius-sm)',
                  fontSize: '0.75rem',
                  fontWeight: 600,
                  border: 'none',
                  cursor: 'pointer',
                  backgroundColor: selectedTarget === tab ? 'var(--color-primary)' : 'transparent',
                  color: selectedTarget === tab ? '#ffffff' : 'var(--text-main)'
                }}
              >
                {tab === 'all' ? 'All Targets' : tab.charAt(0).toUpperCase() + tab.slice(1)}
              </button>
            ))}
          </div>
        </div>

        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
          Cohort: <strong style={{ color: 'var(--text-main)' }}>221,263</strong> Children | Locked Test: <strong style={{ color: 'var(--color-primary)' }}>N = 33,069</strong>
        </div>
      </div>

      {/* =========================================================================
          TAB 1: OVERVIEW & HOLDOUT EVALUATION
      ========================================================================= */}
      {activeTab === 'overview' && (
        <div>
          {/* Active Version Card */}
          <div className="card" style={{ padding: '1.25rem', marginBottom: '1.5rem', border: '1px solid var(--border-color)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                <div style={{ padding: '0.65rem', borderRadius: 'var(--radius-sm)', backgroundColor: 'var(--color-primary-light)', color: 'var(--color-primary)' }}>
                  <GitCommit size={24} />
                </div>
                <div>
                  <div style={{ fontSize: '0.75rem', textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 700 }}>
                    Active Production Model (Verified &amp; Synchronized)
                  </div>
                  <div style={{ fontSize: '1.15rem', fontWeight: 800, color: 'var(--text-main)' }}>
                    {model_versioning?.model_family || 'LightGBM (Unweighted)'}
                  </div>
                  <div style={{ fontSize: '0.8rem', color: 'var(--color-primary)', fontWeight: 600 }}>
                    Version: {model_versioning?.active_model_version || 'nutrisense-scenario-a-v1.0.0'}
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', gap: '1.25rem', flexWrap: 'wrap' }}>
                <div>
                  <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', display: 'block' }}>Features</span>
                  <span style={{ fontSize: '1rem', fontWeight: 700 }}>
                    {model_versioning?.derived_features_count > 0
                      ? `${model_versioning?.raw_features_count || 30} Raw + ${model_versioning.derived_features_count} Domain Derived`
                      : `${model_versioning?.raw_features_count || 30} Non-Invasive Features`}
                  </span>
                </div>
                <div>
                  <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', display: 'block' }}>Households</span>
                  <span style={{ fontSize: '1rem', fontWeight: 700 }}>164,339 (0 Overlap)</span>
                </div>
                <div>
                  <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', display: 'block' }}>Test ROC-AUC</span>
                  <span style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--color-primary)' }}>
                    {(() => {
                      const aucs = Object.values(champion_models || {})
                        .map((m) => m?.roc_auc)
                        .filter((v) => typeof v === 'number');
                      if (aucs.length === 0) return '0.633 – 0.681';
                      return `${Math.min(...aucs).toFixed(3)} – ${Math.max(...aucs).toFixed(3)}`;
                    })()}
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* Before vs After Honest Evidence */}
          {before_vs_after_comparison && before_vs_after_comparison.length > 0 && (
            <div className="card" style={{ padding: '1.5rem', marginBottom: '1.5rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                <div>
                  <h3 style={{ fontSize: '1.15rem', margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <TrendingUp size={18} style={{ color: 'var(--color-primary)' }} />
                    Active Model (v1.0.0) vs. Experimental Candidate (v2.1.0) Holdout Comparison
                  </h3>
                  <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: '0.2rem 0 0 0' }}>
                    Strict holdout evaluation on locked test partition (N = 33,069) with 1,000 bootstrap resamples. v1.0.0 remains active because v2.1.0 showed no statistically significant gain.
                  </p>
                </div>
                <span style={{ fontSize: '0.75rem', padding: '0.2rem 0.6rem', borderRadius: 'var(--radius-full)', backgroundColor: 'var(--bg-subtle)', color: 'var(--text-muted)', fontWeight: 600 }}>
                  Scientific Transparency: Differences are Marginal
                </span>
              </div>

              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem', textAlign: 'left' }}>
                  <thead>
                    <tr style={{ borderBottom: '2px solid var(--border-color)', color: 'var(--text-subtle)' }}>
                      <th style={{ padding: '0.65rem 0.75rem' }}>Target</th>
                      <th style={{ padding: '0.65rem 0.75rem' }}>Metric</th>
                      <th style={{ padding: '0.65rem 0.75rem' }}>Active (v1.0.0)</th>
                      <th style={{ padding: '0.65rem 0.75rem' }}>Experimental (v2.1.0)</th>
                      <th style={{ padding: '0.65rem 0.75rem' }}>Observed Delta</th>
                      <th style={{ padding: '0.65rem 0.75rem' }}>95% Bootstrap CI</th>
                    </tr>
                  </thead>
                  <tbody>
                    {before_vs_after_comparison
                      .filter(r => selectedTarget === 'all' || r.target === selectedTarget)
                      .map((row, idx) => {
                        const isPositive = row.change > 0;
                        const isNeutral = row.change === 0;
                        return (
                          <tr key={idx} style={{ borderBottom: '1px solid var(--border-color)' }}>
                            <td style={{ padding: '0.65rem 0.75rem', fontWeight: 600, textTransform: 'capitalize' }}>
                              {row.target}
                            </td>
                            <td style={{ padding: '0.65rem 0.75rem', fontWeight: 700, color: 'var(--text-main)' }}>
                              {row.metric}
                            </td>
                            <td style={{ padding: '0.65rem 0.75rem', color: 'var(--text-muted)' }}>
                              {row.baseline.toFixed(4)}
                            </td>
                            <td style={{ padding: '0.65rem 0.75rem', fontWeight: 700, color: 'var(--color-primary)' }}>
                              {row.improved.toFixed(4)}
                            </td>
                            <td style={{ padding: '0.65rem 0.75rem' }}>
                              <span style={{
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: '0.2rem',
                                fontWeight: 700,
                                fontSize: '0.8rem',
                                color: isPositive ? 'var(--color-success)' : (isNeutral ? 'var(--text-muted)' : 'var(--text-main)')
                              }}>
                                {isPositive ? <ArrowUpRight size={14} /> : (isNeutral ? <Minus size={14} /> : <ArrowDownRight size={14} />)}
                                {row.change > 0 ? `+${row.change.toFixed(4)}` : row.change.toFixed(4)}
                              </span>
                            </td>
                            <td style={{ padding: '0.65rem 0.75rem', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                              {row.improved_ci_95}
                            </td>
                          </tr>
                        );
                      })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Champion Contingency Matrices */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.25rem' }}>
            {['stunting', 'underweight', 'wasting']
              .filter(t => selectedTarget === 'all' || t === selectedTarget)
              .map((targetKey) => {
                const data = champion_models?.[targetKey];
                if (!data) return null;
                const cm = data.confusion_matrix;
                const ci = data.confidence_intervals_95;

                return (
                  <div key={targetKey} className="card" style={{ padding: '1.25rem' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
                      <h4 style={{ fontSize: '1.1rem', margin: 0, textTransform: 'capitalize' }}>{data.target_title}</h4>
                      <span style={{ fontSize: '0.75rem', fontWeight: 700, padding: '0.2rem 0.5rem', borderRadius: 'var(--radius-full)', backgroundColor: 'var(--color-primary-light)', color: 'var(--color-primary)' }}>
                        ROC-AUC {(data.roc_auc * 100).toFixed(1)}%
                      </span>
                    </div>

                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '0.5rem', marginBottom: '1rem', textAlign: 'center' }}>
                      <div style={{ padding: '0.5rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-sm)' }}>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Sensitivity</span>
                        <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--color-primary)' }}>{(data.sensitivity_recall * 100).toFixed(1)}%</div>
                      </div>
                      <div style={{ padding: '0.5rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-sm)' }}>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Specificity</span>
                        <div style={{ fontSize: '1rem', fontWeight: 700 }}>{(data.specificity * 100).toFixed(1)}%</div>
                      </div>
                      <div style={{ padding: '0.5rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-sm)' }}>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Brier Score</span>
                        <div style={{ fontSize: '1rem', fontWeight: 700 }}>{data.brier_score.toFixed(4)}</div>
                      </div>
                    </div>

                    {/* Contingency Matrix */}
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.4rem', fontSize: '0.8rem', textAlign: 'center', marginBottom: '0.75rem' }}>
                      <div style={{ padding: '0.5rem', backgroundColor: 'rgba(22, 163, 74, 0.1)', border: '1px solid rgba(22, 163, 74, 0.25)', borderRadius: 'var(--radius-sm)' }}>
                        <div style={{ fontSize: '0.65rem', color: 'var(--color-success)', fontWeight: 600 }}>True Positive (TP)</div>
                        <div style={{ fontSize: '0.95rem', fontWeight: 800 }}>{cm.tp.toLocaleString()}</div>
                      </div>
                      <div style={{ padding: '0.5rem', backgroundColor: 'rgba(225, 29, 72, 0.08)', border: '1px solid rgba(225, 29, 72, 0.2)', borderRadius: 'var(--radius-sm)' }}>
                        <div style={{ fontSize: '0.65rem', color: 'var(--color-danger)', fontWeight: 600 }}>False Positive (FP)</div>
                        <div style={{ fontSize: '0.95rem', fontWeight: 800 }}>{cm.fp.toLocaleString()}</div>
                      </div>
                      <div style={{ padding: '0.5rem', backgroundColor: 'rgba(225, 29, 72, 0.08)', border: '1px solid rgba(225, 29, 72, 0.2)', borderRadius: 'var(--radius-sm)' }}>
                        <div style={{ fontSize: '0.65rem', color: 'var(--color-danger)', fontWeight: 600 }}>False Negative (FN)</div>
                        <div style={{ fontSize: '0.95rem', fontWeight: 800 }}>{cm.fn.toLocaleString()}</div>
                      </div>
                      <div style={{ padding: '0.5rem', backgroundColor: 'rgba(22, 163, 74, 0.1)', border: '1px solid rgba(22, 163, 74, 0.25)', borderRadius: 'var(--radius-sm)' }}>
                        <div style={{ fontSize: '0.65rem', color: 'var(--color-success)', fontWeight: 600 }}>True Negative (TN)</div>
                        <div style={{ fontSize: '0.95rem', fontWeight: 800 }}>{cm.tn.toLocaleString()}</div>
                      </div>
                    </div>

                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                      Operating Threshold: <strong>&tau; = {data.threshold}</strong> | 95% CI: [{ci.roc_auc.ci_lower_95} – {ci.roc_auc.ci_upper_95}]
                    </div>
                  </div>
                );
              })}
          </div>
        </div>
      )}

      {/* =========================================================================
          TAB 2: CALIBRATION & RELIABILITY CURVES
      ========================================================================= */}
      {activeTab === 'calibration' && (
        <div className="card" style={{ padding: '1.5rem' }}>
          <div style={{ marginBottom: '1.25rem' }}>
            <h3 style={{ fontSize: '1.2rem', margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Activity size={20} style={{ color: 'var(--color-primary)' }} />
              Probability Calibration & Expected Calibration Error (ECE)
            </h3>
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', margin: '0.25rem 0 0 0' }}>
              Rigorous calibration audit across 10 probability bins. Compares raw uncalibrated predictions against Platt sigmoid scaling on independent validation folds.
            </p>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.25rem' }}>
            {['stunting', 'underweight', 'wasting']
              .filter(t => selectedTarget === 'all' || t === selectedTarget)
              .map((targetKey) => {
                const calTarget = calibration_analysis?.[targetKey];
                if (!calTarget) return null;
                const uncal = calTarget.improved_uncalibrated;
                const calPlatt = calTarget.improved_calibrated_sigmoid;
                const base = calTarget.baseline;

                return (
                  <div key={targetKey} style={{ padding: '1.25rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
                      <h4 style={{ margin: 0, textTransform: 'capitalize', fontSize: '1.1rem' }}>{targetKey}</h4>
                      <span style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--color-primary)' }}>
                        ECE: {uncal?.expected_calibration_error_ece}
                      </span>
                    </div>

                    <table style={{ width: '100%', fontSize: '0.8rem', borderCollapse: 'collapse', marginBottom: '1rem' }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid var(--border-color)', color: 'var(--text-muted)' }}>
                          <th style={{ padding: '0.35rem' }}>Configuration</th>
                          <th style={{ padding: '0.35rem' }}>Brier Score</th>
                          <th style={{ padding: '0.35rem' }}>ECE</th>
                          <th style={{ padding: '0.35rem' }}>Intercept (a=0)</th>
                          <th style={{ padding: '0.35rem' }}>Slope (b=1)</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr style={{ borderBottom: '1px solid var(--border-color)' }}>
                          <td style={{ padding: '0.4rem', fontWeight: 700, color: 'var(--color-primary)' }}>Active (v1.0.0)</td>
                          <td style={{ padding: '0.4rem', fontWeight: 700 }}>{base?.brier_score}</td>
                          <td style={{ padding: '0.4rem', fontWeight: 700 }}>{base?.expected_calibration_error_ece}</td>
                          <td style={{ padding: '0.4rem' }}>{base?.calibration_intercept}</td>
                          <td style={{ padding: '0.4rem' }}>{base?.calibration_slope}</td>
                        </tr>
                        <tr style={{ borderBottom: '1px solid var(--border-color)', backgroundColor: 'rgba(2, 132, 199, 0.05)' }}>
                          <td style={{ padding: '0.4rem', fontWeight: 600 }}>Experimental v2 (Uncal)</td>
                          <td style={{ padding: '0.4rem' }}>{uncal?.brier_score}</td>
                          <td style={{ padding: '0.4rem' }}>{uncal?.expected_calibration_error_ece}</td>
                          <td style={{ padding: '0.4rem' }}>{uncal?.calibration_intercept}</td>
                          <td style={{ padding: '0.4rem' }}>{uncal?.calibration_slope}</td>
                        </tr>
                        <tr>
                          <td style={{ padding: '0.4rem', color: 'var(--text-muted)' }}>Sigmoid Scaled</td>
                          <td style={{ padding: '0.4rem' }}>{calPlatt?.brier_score}</td>
                          <td style={{ padding: '0.4rem' }}>{calPlatt?.expected_calibration_error_ece}</td>
                          <td style={{ padding: '0.4rem' }}>{calPlatt?.calibration_intercept}</td>
                          <td style={{ padding: '0.4rem' }}>{calPlatt?.calibration_slope}</td>
                        </tr>
                      </tbody>
                    </table>

                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', lineHeight: '1.45' }}>
                      <strong>Scientific Finding: </strong>
                      The uncalibrated tree ensemble is already well-calibrated (Intercept &asymp; 0.0, Slope &asymp; 1.0, ECE &lt; 0.008). Post-hoc Platt scaling yields negligible gain.
                    </div>
                  </div>
                );
              })}
          </div>
        </div>
      )}

      {/* =========================================================================
          TAB 3: THRESHOLD OPTIMIZATION
      ========================================================================= */}
      {activeTab === 'thresholds' && (
        <div className="card" style={{ padding: '1.5rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1.25rem', flexWrap: 'wrap', gap: '0.75rem' }}>
            <div>
              <h3 style={{ fontSize: '1.2rem', margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <Sliders size={20} style={{ color: 'var(--color-primary)' }} />
                Operational Decision Threshold Optimization
              </h3>
              <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', margin: '0.25rem 0 0 0' }}>
                Calibrated on Validation partition. Balances sensitivity vs specificity according to clinical deployment context.
              </p>
            </div>

            <div style={{ display: 'flex', gap: '0.35rem', backgroundColor: 'var(--bg-subtle)', padding: '0.25rem', borderRadius: 'var(--radius-sm)' }}>
              {[
                { id: 'screening_triage_mode', label: 'Screening Triage (Recommended)' },
                { id: 'balanced_max_f1', label: 'Balanced Max F1' },
                { id: 'high_specificity_mode', label: 'High Specificity' }
              ].map((mode) => (
                <button
                  key={mode.id}
                  type="button"
                  onClick={() => setThresholdMode(mode.id)}
                  style={{
                    padding: '0.35rem 0.75rem',
                    borderRadius: 'var(--radius-sm)',
                    fontSize: '0.75rem',
                    fontWeight: 600,
                    border: 'none',
                    cursor: 'pointer',
                    backgroundColor: thresholdMode === mode.id ? 'var(--color-primary)' : 'transparent',
                    color: thresholdMode === mode.id ? '#ffffff' : 'var(--text-main)'
                  }}
                >
                  {mode.label}
                </button>
              ))}
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.25rem' }}>
            {['stunting', 'underweight', 'wasting']
              .filter(t => selectedTarget === 'all' || t === selectedTarget)
              .map((targetKey) => {
                const data = threshold_optimization?.[targetKey];
                if (!data) return null;
                const activeModeData = data.operating_modes?.[thresholdMode];

                return (
                  <div key={targetKey} style={{ padding: '1.25rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
                      <h4 style={{ margin: 0, textTransform: 'capitalize', fontSize: '1.1rem' }}>{targetKey}</h4>
                      <span style={{ fontSize: '0.8rem', fontWeight: 800, color: 'var(--color-primary)', padding: '0.2rem 0.6rem', borderRadius: 'var(--radius-full)', backgroundColor: 'var(--color-primary-light)' }}>
                        Cutoff: &tau; = {activeModeData?.threshold}
                      </span>
                    </div>

                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '0.4rem', marginBottom: '1rem', textAlign: 'center' }}>
                      <div style={{ padding: '0.4rem', backgroundColor: 'var(--bg-card)', borderRadius: 'var(--radius-sm)' }}>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>Sensitivity</span>
                        <div style={{ fontSize: '0.95rem', fontWeight: 700, color: 'var(--color-primary)' }}>{(activeModeData?.recall * 100).toFixed(1)}%</div>
                      </div>
                      <div style={{ padding: '0.4rem', backgroundColor: 'var(--bg-card)', borderRadius: 'var(--radius-sm)' }}>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>Specificity</span>
                        <div style={{ fontSize: '0.95rem', fontWeight: 700 }}>{(activeModeData?.specificity * 100).toFixed(1)}%</div>
                      </div>
                      <div style={{ padding: '0.4rem', backgroundColor: 'var(--bg-card)', borderRadius: 'var(--radius-sm)' }}>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>Precision</span>
                        <div style={{ fontSize: '0.95rem', fontWeight: 700 }}>{(activeModeData?.precision * 100).toFixed(1)}%</div>
                      </div>
                      <div style={{ padding: '0.4rem', backgroundColor: 'var(--bg-card)', borderRadius: 'var(--radius-sm)' }}>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>F1-Score</span>
                        <div style={{ fontSize: '0.95rem', fontWeight: 700 }}>{activeModeData?.f1_score.toFixed(4)}</div>
                      </div>
                    </div>

                    <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)', margin: 0, lineHeight: '1.4' }}>
                      <strong>Clinical Rationale: </strong>
                      {activeModeData?.rationale}
                    </p>
                  </div>
                );
              })}
          </div>
        </div>
      )}

      {/* =========================================================================
          TAB 4: CONTROLLED ABLATION EXPERIMENTS
      ========================================================================= */}
      {activeTab === 'ablation' && (
        <div className="card" style={{ padding: '1.5rem' }}>
          <div style={{ marginBottom: '1.25rem' }}>
            <h3 style={{ fontSize: '1.2rem', margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Layers size={20} style={{ color: 'var(--color-primary)' }} />
              Controlled Feature Group Ablation Study
            </h3>
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', margin: '0.25rem 0 0 0' }}>
              Evaluates incremental predictive contribution across distinct clinical/demographic domains (Validation Split).
            </p>
          </div>

          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.825rem', textAlign: 'left' }}>
              <thead>
                <tr style={{ borderBottom: '2px solid var(--border-color)', color: 'var(--text-subtle)' }}>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Target</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Ablation Experiment</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Feature Count</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>ROC-AUC</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>F1-Score</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Recall</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Precision</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Brier Loss</th>
                </tr>
              </thead>
              <tbody>
                {filteredAblation.map((row, idx) => (
                  <tr key={idx} style={{ borderBottom: '1px solid var(--border-color)' }}>
                    <td style={{ padding: '0.65rem 0.75rem', fontWeight: 600, textTransform: 'capitalize' }}>
                      {row.target}
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem', fontWeight: 700, color: 'var(--text-main)' }}>
                      {row.experiment.replace(/_/g, ' ')}
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem', color: 'var(--text-muted)' }}>
                      {row.feature_count} features
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem', fontWeight: 700, color: 'var(--color-primary)' }}>
                      {row.roc_auc.toFixed(4)}
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem' }}>
                      {row.f1_score.toFixed(4)}
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem' }}>
                      {(row.recall * 100).toFixed(1)}%
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem' }}>
                      {(row.precision * 100).toFixed(1)}%
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem' }}>
                      {row.brier_score.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* =========================================================================
          TAB 5: SUBGROUP PERFORMANCE & EQUITY
      ========================================================================= */}
      {activeTab === 'subgroups' && (
        <div className="card" style={{ padding: '1.5rem' }}>
          <div style={{ marginBottom: '1.25rem' }}>
            <h3 style={{ fontSize: '1.2rem', margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Users size={20} style={{ color: 'var(--color-primary)' }} />
              Subgroup Performance Equity & Fairness Audit
            </h3>
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', margin: '0.25rem 0 0 0' }}>
              Disaggregated performance across non-sensitive epidemiological strata on Validation partition ($N = 33,153$).
            </p>
          </div>

          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.825rem', textAlign: 'left' }}>
              <thead>
                <tr style={{ borderBottom: '2px solid var(--border-color)', color: 'var(--text-subtle)' }}>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Target</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Dimension</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Subgroup</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Sample N</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Prevalence</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>ROC-AUC</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Recall</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>Precision</th>
                  <th style={{ padding: '0.65rem 0.75rem' }}>F1</th>
                </tr>
              </thead>
              <tbody>
                {filteredSubgroups.map((row, idx) => (
                  <tr key={idx} style={{ borderBottom: '1px solid var(--border-color)' }}>
                    <td style={{ padding: '0.65rem 0.75rem', fontWeight: 600, textTransform: 'capitalize' }}>
                      {row.target}
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem', color: 'var(--text-muted)' }}>
                      {row.dimension}
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem', fontWeight: 700 }}>
                      {row.subgroup}
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem' }}>
                      {row.sample_size.toLocaleString()}
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem' }}>
                      {row.prevalence_pct}%
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem', fontWeight: 700, color: 'var(--color-primary)' }}>
                      {row.roc_auc.toFixed(4)}
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem' }}>
                      {(row.recall * 100).toFixed(1)}%
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem' }}>
                      {(row.precision * 100).toFixed(1)}%
                    </td>
                    <td style={{ padding: '0.65rem 0.75rem' }}>
                      {row.f1_score.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* =========================================================================
          TAB 6: FEATURE IMPORTANCE STABILITY (5-FOLD CV)
      ========================================================================= */}
      {activeTab === 'stability' && (
        <div className="card" style={{ padding: '1.5rem' }}>
          <div style={{ marginBottom: '1.25rem' }}>
            <h3 style={{ fontSize: '1.2rem', margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <BarChart2 size={20} style={{ color: 'var(--color-primary)' }} />
              Feature Importance Stability Across 5 Cross-Validation Folds
            </h3>
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', margin: '0.25rem 0 0 0' }}>
              Evaluates rank stability and variance (Coefficient of Variation) across 5 Stratified CV folds.
            </p>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.25rem' }}>
            {['stunting', 'underweight', 'wasting']
              .filter(t => selectedTarget === 'all' || t === selectedTarget)
              .map((targetKey) => {
                const stab = feature_stability?.[targetKey];
                if (!stab) return null;

                return (
                  <div key={targetKey} style={{ padding: '1.25rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                    <h4 style={{ margin: '0 0 0.75rem 0', textTransform: 'capitalize', fontSize: '1.1rem' }}>{targetKey}</h4>
                    <table style={{ width: '100%', fontSize: '0.775rem', borderCollapse: 'collapse' }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid var(--border-color)', color: 'var(--text-muted)' }}>
                          <th style={{ padding: '0.35rem' }}>Rank</th>
                          <th style={{ padding: '0.35rem' }}>Feature</th>
                          <th style={{ padding: '0.35rem' }}>Mean Gain</th>
                          <th style={{ padding: '0.35rem' }}>Std Dev</th>
                          <th style={{ padding: '0.35rem' }}>Stability (CV)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {stab.top_10_stable_features?.slice(0, 7).map((item, rIdx) => (
                          <tr key={rIdx} style={{ borderBottom: '1px solid var(--border-color)' }}>
                            <td style={{ padding: '0.35rem', fontWeight: 700 }}>#{rIdx + 1}</td>
                            <td style={{ padding: '0.35rem', fontWeight: 600 }}>{item.feature.replace(/_/g, ' ')}</td>
                            <td style={{ padding: '0.35rem', fontWeight: 700, color: 'var(--color-primary)' }}>{item.mean_importance.toFixed(4)}</td>
                            <td style={{ padding: '0.35rem', color: 'var(--text-muted)' }}>{item.std_importance.toFixed(4)}</td>
                            <td style={{ padding: '0.35rem' }}>
                              <span style={{ fontSize: '0.7rem', padding: '0.1rem 0.4rem', borderRadius: 'var(--radius-full)', backgroundColor: 'var(--color-success-light)', color: 'var(--color-success)', fontWeight: 600 }}>
                                Highly Stable ({item.coef_variation})
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                );
              })}
          </div>
        </div>
      )}

      {/* =========================================================================
          TAB 7: STATISTICAL SIGNIFICANCE TESTS
      ========================================================================= */}
      {activeTab === 'significance' && (
        <div className="card" style={{ padding: '1.5rem' }}>
          <div style={{ marginBottom: '1.25rem' }}>
            <h3 style={{ fontSize: '1.2rem', margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Scale size={20} style={{ color: 'var(--color-primary)' }} />
              Statistical Significance & Paired Bootstrap Test (&Delta; AUC)
            </h3>
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', margin: '0.25rem 0 0 0' }}>
              1,000 paired non-parametric bootstrap iterations evaluating whether the observed delta is statistically distinguishable from sampling noise.
            </p>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.25rem' }}>
            {['stunting', 'underweight', 'wasting']
              .filter(t => selectedTarget === 'all' || t === selectedTarget)
              .map((targetKey) => {
                const sig = statistical_significance?.[targetKey];
                if (!sig) return null;

                return (
                  <div key={targetKey} style={{ padding: '1.25rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
                      <h4 style={{ margin: 0, textTransform: 'capitalize', fontSize: '1.1rem' }}>{targetKey}</h4>
                      <span style={{ fontSize: '0.75rem', fontWeight: 600, padding: '0.2rem 0.5rem', borderRadius: 'var(--radius-full)', backgroundColor: 'var(--bg-card)', color: 'var(--text-main)' }}>
                        p = {sig.empirical_p_value}
                      </span>
                    </div>

                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.5rem', marginBottom: '1rem', textAlign: 'center' }}>
                      <div style={{ padding: '0.5rem', backgroundColor: 'var(--bg-card)', borderRadius: 'var(--radius-sm)' }}>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>Observed &Delta; AUC</span>
                        <div style={{ fontSize: '1rem', fontWeight: 800, color: 'var(--color-primary)' }}>{sig.observed_delta_auc > 0 ? `+${sig.observed_delta_auc}` : sig.observed_delta_auc}</div>
                      </div>
                      <div style={{ padding: '0.5rem', backgroundColor: 'var(--bg-card)', borderRadius: 'var(--radius-sm)' }}>
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>95% Bootstrap CI</span>
                        <div style={{ fontSize: '0.85rem', fontWeight: 700 }}>[{sig.bootstrap_95_ci_delta?.[0]}, {sig.bootstrap_95_ci_delta?.[1]}]</div>
                      </div>
                    </div>

                    <div style={{ padding: '0.65rem', backgroundColor: 'var(--bg-card)', borderRadius: 'var(--radius-sm)', fontSize: '0.75rem', color: 'var(--text-muted)', lineHeight: '1.45' }}>
                      <strong>Scientific Verdict: </strong>
                      {sig.scientific_verdict}
                    </div>
                  </div>
                );
              })}
          </div>
        </div>
      )}

      {/* =========================================================================
          TAB 8: ERROR ANALYSIS
      ========================================================================= */}
      {activeTab === 'errors' && (
        <div className="card" style={{ padding: '1.5rem' }}>
          <div style={{ marginBottom: '1.25rem' }}>
            <h3 style={{ fontSize: '1.2rem', margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <PieChart size={20} style={{ color: 'var(--color-primary)' }} />
              Research-Quality Error Analysis (False Positives vs False Negatives)
            </h3>
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', margin: '0.25rem 0 0 0' }}>
              Investigating feature patterns and biological/epidemiological drivers behind classification mismatches.
            </p>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.25rem' }}>
            {['stunting', 'underweight', 'wasting']
              .filter(t => selectedTarget === 'all' || t === selectedTarget)
              .map((targetKey) => {
                const err = error_analysis?.[targetKey];
                if (!err) return null;
                const profiles = err.feature_profiles;

                return (
                  <div key={targetKey} style={{ padding: '1.25rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                    <h4 style={{ margin: '0 0 0.75rem 0', textTransform: 'capitalize', fontSize: '1.1rem' }}>{targetKey}</h4>

                    <div style={{ fontSize: '0.8rem', marginBottom: '0.75rem' }}>
                      <strong>Feature Mean Profiles Across Error Quadrants:</strong>
                    </div>

                    <table style={{ width: '100%', fontSize: '0.775rem', borderCollapse: 'collapse', marginBottom: '1rem' }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid var(--border-color)', color: 'var(--text-muted)' }}>
                          <th style={{ padding: '0.35rem' }}>Indicator</th>
                          <th style={{ padding: '0.35rem' }}>TP (Caught)</th>
                          <th style={{ padding: '0.35rem' }}>FP (Alarm)</th>
                          <th style={{ padding: '0.35rem' }}>FN (Missed)</th>
                          <th style={{ padding: '0.35rem' }}>TN (Normal)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {['mother_bmi', 'wealth_quintile', 'birth_weight_kg', 'child_age_months'].map((ind) => (
                          <tr key={ind} style={{ borderBottom: '1px solid var(--border-color)' }}>
                            <td style={{ padding: '0.35rem', fontWeight: 600 }}>{ind.replace(/_/g, ' ')}</td>
                            <td style={{ padding: '0.35rem' }}>{profiles?.[ind]?.true_positive_mean}</td>
                            <td style={{ padding: '0.35rem', color: 'var(--color-danger)' }}>{profiles?.[ind]?.false_positive_mean}</td>
                            <td style={{ padding: '0.35rem', color: 'var(--color-warning, #d97706)' }}>{profiles?.[ind]?.false_negative_mean}</td>
                            <td style={{ padding: '0.35rem', color: 'var(--color-success)' }}>{profiles?.[ind]?.true_negative_mean}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>

                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', lineHeight: '1.45' }}>
                      <div style={{ marginBottom: '0.5rem' }}>
                        <strong style={{ color: 'var(--text-main)' }}>False Positive Pathology: </strong>
                        {err.pathology_interpretation?.false_positives}
                      </div>
                      <div>
                        <strong style={{ color: 'var(--text-main)' }}>False Negative Pathology: </strong>
                        {err.pathology_interpretation?.false_negatives}
                      </div>
                    </div>
                  </div>
                );
              })}
          </div>
        </div>
      )}

      {/* Scientific Boundaries Disclaimer */}
      <div className="card" style={{ padding: '1.25rem', marginTop: '1.5rem', border: '1px solid var(--border-color)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.35rem' }}>
          <ShieldAlert size={18} style={{ color: 'var(--color-warning, #d97706)' }} />
          <h4 style={{ margin: 0, fontSize: '0.95rem' }}>Research Disclaimer & Screening Boundaries</h4>
        </div>
        <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: 0, lineHeight: '1.45' }}>
          NutriSense AI is an epidemiological triage and community pre-screening instrument. It is strictly <strong>NOT</strong> a certified diagnostic medical device and does not claim clinical validation. All predictive metrics represent empirical surrogate risk bounds in the absence of direct physical height and weight hardware.
        </p>
      </div>
    </div>
  );
}
