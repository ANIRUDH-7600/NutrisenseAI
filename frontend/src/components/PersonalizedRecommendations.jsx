import React, { useState, useEffect } from 'react';
import {
  Apple,
  ShieldCheck,
  AlertCircle,
  TrendingUp,
  Target,
  Sparkles,
  Utensils,
  CheckCircle2,
  AlertTriangle,
  RefreshCw,
  Flame,
  Droplets,
  Heart,
  Info
} from 'lucide-react';
import { apiService } from '../services/api';

export default function PersonalizedRecommendations({ inputPayload, screeningResult }) {
  const [recommendations, setRecommendations] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!inputPayload) {
      setIsLoading(false);
      return;
    }

    let isMounted = true;
    async function fetchRecommendations() {
      setIsLoading(true);
      setError(null);
      try {
        const response = await apiService.getRecommendations(
          inputPayload,
          screeningResult?.predictions || null
        );
        if (isMounted) {
          setRecommendations(response);
        }
      } catch (err) {
        if (isMounted) {
          setError(err.message || 'Failed to generate recommendations.');
        }
      } finally {
        if (isMounted) {
          setIsLoading(false);
        }
      }
    }

    fetchRecommendations();
    return () => {
      isMounted = false;
    };
  }, [inputPayload, screeningResult]);

  if (isLoading) {
    return (
      <div className="card" style={{ padding: '3rem', textAlign: 'center' }}>
        <RefreshCw size={32} className="spin" style={{ color: 'var(--color-primary)', margin: '0 auto 1rem' }} />
        <h3 style={{ fontSize: '1.25rem', marginBottom: '0.5rem' }}>Synthesizing Nutritional Guidance...</h3>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
          Calibrating daily pediatric targets against ICMR-NIN 2020 and WHO infant feeding guidelines.
        </p>
      </div>
    );
  }

  if (error || !recommendations) {
    return (
      <div className="card" style={{ padding: '2rem', border: '1px solid var(--color-danger-border)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', color: 'var(--color-danger)' }}>
          <AlertTriangle size={24} />
          <h4 style={{ margin: 0 }}>Recommendation Engine Error</h4>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', marginTop: '0.5rem' }}>
          {error || 'Unable to compute personalized nutrition recommendations.'}
        </p>
      </div>
    );
  }

  const {
    disclaimer,
    child_profile,
    daily_targets,
    nutrient_assessment,
    dietary_guidance,
    food_recommendations,
    top_priorities
  } = recommendations;

  const getStatusBadge = (status) => {
    if (status === 'Needs Immediate Focus') {
      return {
        bg: 'var(--color-danger-light)',
        color: 'var(--color-danger)',
        border: 'var(--color-danger-border)',
        label: 'Needs Attention'
      };
    } else if (status === 'Priority Attention') {
      return {
        bg: 'var(--color-warning-light)',
        color: 'var(--color-warning)',
        border: 'var(--color-warning-border)',
        label: 'Important'
      };
    } else {
      return {
        bg: 'var(--color-success-light)',
        color: 'var(--color-success)',
        border: 'var(--color-success-border)',
        label: 'Good / Adequate'
      };
    }
  };

  return (
    <div style={{ marginTop: '2rem' }}>
      {/* Header */}
      <div style={{ marginBottom: '1.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.25rem' }}>
          <Apple size={22} style={{ color: 'var(--color-success)' }} />
          <h2 style={{ fontSize: '1.5rem', margin: 0 }}>Personalized Nutrition Recommendations</h2>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
          Tailored feeding strategies, daily targets, and foods calibrated for {child_profile.stage}.
        </p>
      </div>

      {/* Safety Disclaimer Banner */}
      <div style={{
        display: 'flex',
        alignItems: 'flex-start',
        gap: '0.75rem',
        padding: '1rem 1.25rem',
        backgroundColor: 'rgba(56, 189, 248, 0.08)',
        border: '1px solid var(--color-primary-border)',
        borderRadius: 'var(--radius-md)',
        marginBottom: '1.75rem'
      }}>
        <Info size={20} style={{ color: 'var(--color-primary)', flexShrink: 0, marginTop: '2px' }} />
        <div style={{ fontSize: '0.85rem', color: 'var(--text-main)', lineHeight: '1.5' }}>
          <strong style={{ color: 'var(--color-primary)' }}>Important Health Notice: </strong>
          {disclaimer}
        </div>
      </div>

      {/* E. Top 3-5 Ranked Priorities Banner */}
      <div className="card" style={{ padding: '1.5rem', marginBottom: '1.75rem', border: '1px solid var(--color-primary-border)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.35rem' }}>
          <Target size={20} style={{ color: 'var(--color-primary)' }} />
          <h3 style={{ fontSize: '1.2rem', margin: 0 }}>Your Top Priorities</h3>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: '1.25rem' }}>
          Ranked in order of nutritional urgency based on statistical risk signals and individual feature contributions.
        </p>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
          {top_priorities.map((item) => (
            <div
              key={item.rank}
              style={{
                display: 'flex',
                alignItems: 'flex-start',
                gap: '1rem',
                padding: '0.85rem 1rem',
                backgroundColor: 'var(--bg-subtle)',
                borderRadius: 'var(--radius-md)',
                border: '1px solid var(--border-color)'
              }}
            >
              <div style={{
                width: '1.75rem',
                height: '1.75rem',
                borderRadius: 'var(--radius-full)',
                backgroundColor: 'var(--color-primary-light)',
                color: 'var(--color-primary)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontWeight: 700,
                fontSize: '0.85rem',
                flexShrink: 0
              }}>
                {item.rank}
              </div>
              <div style={{ flex: 1 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
                  <strong style={{ fontSize: '0.95rem', color: 'var(--text-main)' }}>{item.title}</strong>
                  <span style={{
                    fontSize: '0.7rem',
                    padding: '0.15rem 0.5rem',
                    borderRadius: 'var(--radius-full)',
                    backgroundColor: 'rgba(255,255,255,0.06)',
                    color: 'var(--text-muted)'
                  }}>
                    {item.importance}
                  </span>
                </div>
                <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginTop: '0.25rem', margin: 0, lineHeight: '1.45' }}>
                  {item.action}
                </p>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* D. Personalized Daily Targets */}
      <div className="card" style={{ padding: '1.5rem', marginBottom: '1.75rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '0.5rem', flexWrap: 'wrap', gap: '0.5rem' }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Flame size={20} style={{ color: 'var(--color-warning)' }} />
              <h3 style={{ fontSize: '1.2rem', margin: 0 }}>Personalized Daily Nutritional Targets</h3>
            </div>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginTop: '0.25rem' }}>
              Pediatric reference intakes tailored for {child_profile.sex}, {child_profile.age_months} months old.
            </p>
          </div>
          <span style={{
            fontSize: '0.75rem',
            padding: '0.25rem 0.65rem',
            borderRadius: 'var(--radius-full)',
            backgroundColor: 'var(--bg-subtle)',
            color: 'var(--color-primary)'
          }}>
            ICMR-NIN 2020 RDA Standard
          </span>
        </div>

        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))',
          gap: '0.85rem',
          marginTop: '1.25rem'
        }}>
          <div style={{ padding: '0.85rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-md)', textAlign: 'center', border: '1px solid var(--border-color)' }}>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Energy</span>
            <div style={{ fontSize: '1.35rem', fontWeight: 800, color: 'var(--color-warning)', marginTop: '0.2rem' }}>
              {daily_targets.calories_kcal}
            </div>
            <span style={{ fontSize: '0.7rem', color: 'var(--text-subtle)' }}>kcal / day</span>
          </div>

          <div style={{ padding: '0.85rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-md)', textAlign: 'center', border: '1px solid var(--border-color)' }}>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Protein</span>
            <div style={{ fontSize: '1.35rem', fontWeight: 800, color: 'var(--color-primary)', marginTop: '0.2rem' }}>
              {daily_targets.protein_g}g
            </div>
            <span style={{ fontSize: '0.7rem', color: 'var(--text-subtle)' }}>grams / day</span>
          </div>

          <div style={{ padding: '0.85rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-md)', textAlign: 'center', border: '1px solid var(--border-color)' }}>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Calcium</span>
            <div style={{ fontSize: '1.35rem', fontWeight: 800, color: 'var(--text-main)', marginTop: '0.2rem' }}>
              {daily_targets.calcium_mg}
            </div>
            <span style={{ fontSize: '0.7rem', color: 'var(--text-subtle)' }}>mg / day</span>
          </div>

          <div style={{ padding: '0.85rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-md)', textAlign: 'center', border: '1px solid var(--border-color)' }}>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Dietary Iron</span>
            <div style={{ fontSize: '1.35rem', fontWeight: 800, color: 'var(--text-main)', marginTop: '0.2rem' }}>
              {daily_targets.iron_mg}
            </div>
            <span style={{ fontSize: '0.7rem', color: 'var(--text-subtle)' }}>mg / day</span>
          </div>

          <div style={{ padding: '0.85rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-md)', textAlign: 'center', border: '1px solid var(--border-color)' }}>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Zinc</span>
            <div style={{ fontSize: '1.35rem', fontWeight: 800, color: 'var(--text-main)', marginTop: '0.2rem' }}>
              {daily_targets.zinc_mg}
            </div>
            <span style={{ fontSize: '0.7rem', color: 'var(--text-subtle)' }}>mg / day</span>
          </div>

          <div style={{ padding: '0.85rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-md)', textAlign: 'center', border: '1px solid var(--border-color)' }}>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Vitamin A</span>
            <div style={{ fontSize: '1.35rem', fontWeight: 800, color: 'var(--text-main)', marginTop: '0.2rem' }}>
              {daily_targets.vitamin_a_mcg}
            </div>
            <span style={{ fontSize: '0.7rem', color: 'var(--text-subtle)' }}>mcg / day</span>
          </div>

          <div style={{ padding: '0.85rem', backgroundColor: 'var(--bg-subtle)', borderRadius: 'var(--radius-md)', textAlign: 'center', border: '1px solid var(--border-color)' }}>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Fluid / Water</span>
            <div style={{ fontSize: '1.35rem', fontWeight: 800, color: 'var(--color-primary)', marginTop: '0.2rem' }}>
              {daily_targets.water_ml}
            </div>
            <span style={{ fontSize: '0.7rem', color: 'var(--text-subtle)' }}>ml / day</span>
          </div>
        </div>

        <div style={{ marginTop: '1rem', fontSize: '0.775rem', color: 'var(--text-subtle)', fontStyle: 'italic' }}>
          * Calculation basis: {daily_targets.scientific_basis}
        </div>
      </div>

      {/* C. Nutrient Assessment Table */}
      <div className="card" style={{ padding: '1.5rem', marginBottom: '1.75rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.35rem' }}>
          <Sparkles size={20} style={{ color: 'var(--color-primary)' }} />
          <h3 style={{ fontSize: '1.2rem', margin: 0 }}>Nutrient Status Assessment</h3>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: '1.25rem' }}>
          Targeted evaluation of key micro- and macro-nutrients based on child age, illness history, and predicted malnutrition risks.
        </p>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
          {nutrient_assessment.map((n) => {
            const badge = getStatusBadge(n.status);
            return (
              <div
                key={n.nutrient}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: '0.75rem 1rem',
                  backgroundColor: 'var(--bg-subtle)',
                  borderRadius: 'var(--radius-md)',
                  border: '1px solid var(--border-color)',
                  flexWrap: 'wrap',
                  gap: '0.75rem'
                }}
              >
                <div style={{ flex: '1 1 250px' }}>
                  <strong style={{ fontSize: '0.95rem', color: 'var(--text-main)' }}>{n.nutrient}</strong>
                  <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: '0.2rem 0 0 0', lineHeight: '1.4' }}>
                    {n.rationale}
                  </p>
                </div>
                <span style={{
                  fontSize: '0.75rem',
                  fontWeight: 700,
                  padding: '0.25rem 0.65rem',
                  borderRadius: 'var(--radius-full)',
                  backgroundColor: badge.bg,
                  color: badge.color,
                  border: `1px solid ${badge.border}`,
                  whiteSpace: 'nowrap'
                }}>
                  {badge.label}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* A. Nutrition Action Plan (Increase vs Limit) */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
        gap: '1.5rem',
        marginBottom: '1.75rem'
      }}>
        {/* Increase */}
        <div className="card" style={{ padding: '1.5rem', border: '1px solid var(--color-success-border)' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem', color: 'var(--color-success)' }}>
            <TrendingUp size={20} />
            <h3 style={{ fontSize: '1.15rem', margin: 0 }}>Nutritional Actions to Increase</h3>
          </div>
          <ul style={{ listStyle: 'none', padding: 0, margin: 0, display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
            {dietary_guidance.increase.map((item, idx) => (
              <li key={idx} style={{ display: 'flex', alignItems: 'flex-start', gap: '0.5rem', fontSize: '0.85rem', lineHeight: '1.45' }}>
                <CheckCircle2 size={16} style={{ color: 'var(--color-success)', flexShrink: 0, marginTop: '2px' }} />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>

        {/* Limit / Avoid */}
        <div className="card" style={{ padding: '1.5rem', border: '1px solid var(--color-danger-border)' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem', color: 'var(--color-danger)' }}>
            <AlertCircle size={20} />
            <h3 style={{ fontSize: '1.15rem', margin: 0 }}>Habits & Items to Reduce or Avoid</h3>
          </div>
          <ul style={{ listStyle: 'none', padding: 0, margin: 0, display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
            {dietary_guidance.reduce.map((item, idx) => (
              <li key={idx} style={{ display: 'flex', alignItems: 'flex-start', gap: '0.5rem', fontSize: '0.85rem', lineHeight: '1.45' }}>
                <span style={{ color: 'var(--color-danger)', fontWeight: 700, flexShrink: 0 }}>✕</span>
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {/* Clinical Notes if applicable */}
      {dietary_guidance.clinical_notes && dietary_guidance.clinical_notes.length > 0 && (
        <div className="card" style={{ padding: '1.25rem', marginBottom: '1.75rem', backgroundColor: 'var(--bg-subtle)' }}>
          <strong style={{ fontSize: '0.9rem', color: 'var(--color-warning)', display: 'flex', alignItems: 'center', gap: '0.4rem', marginBottom: '0.5rem' }}>
            <AlertTriangle size={16} /> Acute Care & Environmental Advice:
          </strong>
          <ul style={{ paddingLeft: '1.25rem', margin: 0, fontSize: '0.85rem', color: 'var(--text-main)', lineHeight: '1.5' }}>
            {dietary_guidance.clinical_notes.map((note, idx) => (
              <li key={idx} style={{ marginBottom: '0.35rem' }}>{note}</li>
            ))}
          </ul>
        </div>
      )}

      {/* B. Recommended Foods (Indian Context) */}
      <div className="card" style={{ padding: '1.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.35rem' }}>
          <Utensils size={20} style={{ color: 'var(--color-primary)' }} />
          <h3 style={{ fontSize: '1.2rem', margin: 0 }}>Recommended Nutrient-Dense Foods</h3>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: '1.25rem' }}>
          Culturally accessible, nutrient-dense foods appropriate for Indian household feeding.
        </p>

        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
          gap: '1rem'
        }}>
          {food_recommendations.map((food, idx) => (
            <div
              key={idx}
              style={{
                padding: '1.1rem',
                backgroundColor: 'var(--bg-card)',
                borderRadius: 'var(--radius-md)',
                border: '1px solid var(--border-color)',
                display: 'flex',
                flexDirection: 'column',
                justifyContent: 'space-between'
              }}
            >
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem', marginBottom: '0.5rem' }}>
                  <span style={{ fontSize: '1.75rem' }}>{food.icon}</span>
                  <div>
                    <h4 style={{ fontSize: '0.95rem', margin: 0, color: 'var(--text-main)' }}>{food.food}</h4>
                    <span style={{ fontSize: '0.75rem', color: 'var(--color-primary)' }}>{food.category}</span>
                  </div>
                </div>

                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem', margin: '0.65rem 0' }}>
                  {food.nutrients.map((nut, nIdx) => (
                    <span
                      key={nIdx}
                      style={{
                        fontSize: '0.7rem',
                        padding: '0.15rem 0.45rem',
                        borderRadius: 'var(--radius-full)',
                        backgroundColor: 'var(--bg-subtle)',
                        color: 'var(--text-muted)',
                        border: '1px solid var(--border-color)'
                      }}
                    >
                      {nut}
                    </span>
                  ))}
                </div>

                <p style={{ fontSize: '0.825rem', color: 'var(--text-muted)', margin: 0, lineHeight: '1.4' }}>
                  <strong style={{ color: 'var(--text-main)' }}>Preparation: </strong>
                  {food.preparation}
                </p>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
