import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  ShieldAlert,
  HeartPulse,
  BarChart3,
  ChevronLeft,
  ChevronRight
} from 'lucide-react';
import { apiService } from '../services/api';

const FLASHCARDS = [
  {
    id: 'case_01',
    caseTag: 'CASE 01 // STUNTING_DEFICIT.MED',
    tabLabel: '01 STUNTING',
    question: 'What is pre-screening stunting risk?',
    answer: (
      <>
        Stunting reflects chronic <mark className="paper-highlight">linear growth restriction</mark> (HAZ &lt; -2 SD). Scenario-A models estimate pre-screening stunting risk from caregiver-reported, historical, and household predictors to prioritize confirmatory measurement when stadiometers are unavailable.
      </>
    ),
    figureCaption: 'Fig. 4.2 LightGBM validation-selected threshold (\u03c4 = 0.36)',
    diagram: (
      <svg width="100%" height="45" viewBox="0 0 240 45" fill="none" xmlns="http://www.w3.org/2000/svg">
        <line x1="10" y1="35" x2="230" y2="35" stroke="#94a3b8" strokeWidth="1" strokeDasharray="3 3" />
        <line x1="140" y1="5" x2="140" y2="38" stroke="#0f172a" strokeWidth="1.5" />
        <path d="M 15 35 Q 80 34 110 20 Q 140 5 160 12 Q 190 28 225 35" stroke="#0f172a" strokeWidth="1.5" fill="none" />
        <circle cx="140" cy="8" r="3" fill="#0f172a" />
      </svg>
    ),
    grounding: 'Grounded in • India NFHS-5',
    category: 'Scenario A Pre-Screening'
  },
  {
    id: 'case_02',
    caseTag: 'CASE 02 // UNDERWEIGHT_COMPOSITE.MED',
    tabLabel: '02 UNDERWEIGHT',
    question: 'How is underweight risk prioritized without child scales?',
    answer: (
      <>
        Underweight reflects <mark className="paper-highlight">composite weight-for-age deficit</mark> (WAZ &lt; -2 SD) spanning acute and chronic undernutrition. Scenario-A models combine maternal BMI, historical birth weight, feeding history, and household wealth to estimate pre-screening risk.
      </>
    ),
    figureCaption: 'Fig. 4.3 Composite dual-deficit risk density curve (\u03c4 = 0.30)',
    diagram: (
      <svg width="100%" height="45" viewBox="0 0 240 45" fill="none" xmlns="http://www.w3.org/2000/svg">
        <line x1="10" y1="35" x2="230" y2="35" stroke="#94a3b8" strokeWidth="1" strokeDasharray="3 3" />
        <line x1="125" y1="6" x2="125" y2="38" stroke="#0f172a" strokeWidth="1.5" />
        <path d="M 15 35 C 70 35, 95 12, 125 10 C 155 8, 185 24, 225 35" stroke="#0f172a" strokeWidth="1.5" fill="none" />
        <circle cx="125" cy="10" r="3" fill="#0f172a" />
      </svg>
    ),
    grounding: 'Grounded in • India NFHS-5',
    category: 'Pre-Screening Protocol'
  },
  {
    id: 'case_03',
    caseTag: 'CASE 03 // WASTING_EMERGENCY.MED',
    tabLabel: '03 WASTING',
    question: 'Why include recent morbidity in wasting pre-screening?',
    answer: (
      <>
        Wasting represents <mark className="paper-highlight">acute weight-for-height deficit</mark> (WHZ &lt; -2 SD) and is associated with recent episodes of diarrhea, fever, or food shock. This model provides a non-diagnostic screening-support signal for triage prioritization.
      </>
    ),
    figureCaption: 'Fig. 4.4 Validation-selected operational threshold (\u03c4 = 0.17)',
    diagram: (
      <svg width="100%" height="45" viewBox="0 0 240 45" fill="none" xmlns="http://www.w3.org/2000/svg">
        <line x1="10" y1="35" x2="230" y2="35" stroke="#94a3b8" strokeWidth="1" strokeDasharray="3 3" />
        <line x1="85" y1="5" x2="85" y2="38" stroke="#0f172a" strokeWidth="1.5" strokeDasharray="2 2" />
        <path d="M 15 35 Q 50 32 85 10 Q 115 5 150 22 Q 190 32 225 35" stroke="#0f172a" strokeWidth="1.5" fill="none" />
        <circle cx="85" cy="10" r="3" fill="#0f172a" />
      </svg>
    ),
    grounding: 'Grounded in • India NFHS-5',
    category: 'Risk-Based Screening Support'
  },
  {
    id: 'case_04',
    caseTag: 'CASE 04 // MATERNAL_ETIOLOGY.MED',
    tabLabel: '04 MATERNAL',
    question: 'What role does maternal health play in pediatric risk?',
    answer: (
      <>
        Maternal age at first birth, <mark className="paper-highlight">antenatal care visits</mark>, and maternal BMI contribute to model-estimated childhood undernutrition risk, supporting early community triage without requiring current child anthropometry.
      </>
    ),
    figureCaption: 'Fig. 4.5 Maternal-child determinant pathway',
    diagram: (
      <svg width="100%" height="45" viewBox="0 0 240 45" fill="none" xmlns="http://www.w3.org/2000/svg">
        <line x1="10" y1="35" x2="230" y2="35" stroke="#94a3b8" strokeWidth="1" strokeDasharray="3 3" />
        <line x1="150" y1="8" x2="150" y2="38" stroke="#0f172a" strokeWidth="1.5" />
        <path d="M 15 35 C 60 35, 100 25, 130 14 C 150 7, 180 18, 225 35" stroke="#0f172a" strokeWidth="1.5" fill="none" />
        <circle cx="150" cy="12" r="3" fill="#0f172a" />
      </svg>
    ),
    grounding: 'Grounded in • India NFHS-5',
    category: 'Maternal Determinants'
  }
];

function formatCutoff(value, status) {
  if (status === 'loading') return 'Loading...';
  if (typeof value === 'number' && Number.isFinite(value)) {
    return `${value.toFixed(2)} (${(value * 100).toFixed(1)}%)`;
  }
  return 'Unavailable';
}

export default function HomePage() {
  const [activeCardIndex, setActiveCardIndex] = useState(0);
  const [thresholds, setThresholds] = useState(null);
  const [thresholdStatus, setThresholdStatus] = useState('loading');

  useEffect(() => {
    let isMounted = true;
    async function loadThresholds() {
      try {
        const meta = await apiService.getMetadata();
        if (isMounted) {
          setThresholds(meta?.threshold_values || null);
          setThresholdStatus(meta?.threshold_values ? 'ready' : 'error');
        }
      } catch {
        if (isMounted) {
          setThresholds(null);
          setThresholdStatus('error');
        }
      }
    }
    loadThresholds();
    return () => {
      isMounted = false;
    };
  }, []);

  const currentCard = FLASHCARDS[activeCardIndex];

  const handlePrev = () => {
    setActiveCardIndex((prev) => (prev > 0 ? prev - 1 : FLASHCARDS.length - 1));
  };

  const handleNext = () => {
    setActiveCardIndex((prev) => (prev < FLASHCARDS.length - 1 ? prev + 1 : 0));
  };

  const outcomeCards = [
    {
      key: 'stunting',
      tag: '01 // STUNTING',
      criterion: 'HAZ < -2 SD',
      accent: '#0369a1',
      accentBg: 'rgba(2, 132, 199, 0.1)',
      accentBorder: 'rgba(2, 132, 199, 0.25)',
      icon: <HeartPulse size={22} />,
      title: 'Chronic Linear Deficit Risk',
      description:
        'Model-estimated pre-screening risk for stunting (height-for-age Z-score, HAZ < -2 SD) to prioritize confirmatory physical measurement.'
    },
    {
      key: 'underweight',
      tag: '02 // UNDERWEIGHT',
      criterion: 'WAZ < -2 SD',
      accent: '#1d4ed8',
      accentBg: 'rgba(37, 99, 235, 0.1)',
      accentBorder: 'rgba(37, 99, 235, 0.25)',
      icon: <BarChart3 size={22} />,
      title: 'Composite Weight Deficit Risk',
      description:
        'Model-estimated pre-screening risk for underweight (weight-for-age Z-score, WAZ < -2 SD) combining demographic, maternal, and socioeconomic predictors.'
    },
    {
      key: 'wasting',
      tag: '03 // WASTING',
      criterion: 'WHZ < -2 SD',
      accent: '#b45309',
      accentBg: 'rgba(217, 119, 6, 0.1)',
      accentBorder: 'rgba(217, 119, 6, 0.25)',
      icon: <ShieldAlert size={22} />,
      title: 'Acute Deficit Screening Support',
      description:
        'Model-estimated pre-screening risk for wasting (weight-for-height Z-score, WHZ < -2 SD) incorporating recent 2-week morbidity and household context.'
    }
  ];

  return (
    <div className="container" style={{ paddingTop: '2rem' }}>
      {/* Split 2-Column Hero Section */}
      <section className="hero-split-grid">
        {/* Left Column: High-Contrast Typography & Supported Targets */}
        <div className="hero-left-col">
          <h1 className="smart-hero-title">
            Your community.<br />
            Now you can <em>screen</em> them.
          </h1>

          <div className="supported-meta-row">
            <span className="supported-meta-label">SUPPORTED SCREENING TARGETS</span>
            <span className="supported-line" />
          </div>

          <div className="supported-chips">
            <span>STUNTING</span>
            <span>UNDERWEIGHT</span>
            <span>WASTING</span>
            <span>HAZ</span>
            <span>WAZ</span>
            <span>WHZ</span>
          </div>

          <div className="supported-desc-group">
            <p className="supported-desc-line">
              Estimate childhood undernutrition pre-screening risk across your community without current child scales.
            </p>
            <p className="supported-desc-line">
              Explore TreeSHAP feature attribution and non-diagnostic screening support.
            </p>
          </div>

          <Link to="/screen" className="btn-open-smart">
            <span>OPEN NUTRISENSE</span>
            <ArrowRight size={15} />
          </Link>
        </div>

        {/* Right Column: Paper Dossier Document Flashcard */}
        <div className="paper-dossier-wrap">
          <div className="paper-dossier" key={currentCard.id}>
            <div className="paper-dossier-top">
              <span className="paper-dossier-tag">{currentCard.caseTag}</span>
              <span className="paper-case-counter">
                {activeCardIndex + 1} / {FLASHCARDS.length}
              </span>
            </div>

            <div className="paper-label">QUESTION</div>
            <div className="paper-question">{currentCard.question}</div>

            <div className="paper-label">ANSWER</div>
            <p className="paper-answer">{currentCard.answer}</p>

            {/* Technical Diagram */}
            <div className="paper-diagram">
              {currentCard.diagram}
              <div className="paper-diagram-caption">{currentCard.figureCaption}</div>
            </div>

            {/* Footer with Metadata & Bottom Navigation Arrows */}
            <div className="paper-footer-meta">
              <div className="paper-footer-info">
                <span>{currentCard.grounding}</span>
                <span className="paper-footer-sep">•</span>
                <span>{currentCard.category}</span>
              </div>

              <div className="paper-arrows-group">
                <button
                  type="button"
                  className="paper-theme-arrow-btn"
                  onClick={handlePrev}
                  aria-label="Previous card"
                  title="Previous card"
                >
                  <ChevronLeft size={16} />
                </button>
                <button
                  type="button"
                  className="paper-theme-arrow-btn"
                  onClick={handleNext}
                  aria-label="Next card"
                  title="Next card"
                >
                  <ChevronRight size={16} />
                </button>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Capabilities Section */}
      <section style={{ marginBottom: '5rem' }}>
        <div style={{ textAlign: 'center', marginBottom: '2.5rem' }}>
          <div className="supported-meta-label">
            01 // CAPABILITIES
          </div>
          <h2 style={{ fontSize: 'clamp(1.85rem, 3.8vw, 2.75rem)', color: 'var(--text-main)', letterSpacing: '-0.02em', marginTop: '0.5rem' }}>
            Make Every Screening <span style={{ fontFamily: 'var(--font-serif)', fontStyle: 'italic', fontWeight: 400, color: 'var(--color-primary)' }}>More Useful.</span>
          </h2>
          <p style={{ color: 'var(--text-muted)', maxWidth: '620px', margin: '0.5rem auto 0', fontSize: '0.975rem' }}>
            Tri-target pre-screening risk estimation for community triage across three pediatric undernutrition indicators (screening support only, not a clinical diagnosis).
          </p>
        </div>

        {/* 3 Balanced Light Outcome Cards */}
        <div className="results-grid">
          {outcomeCards.map((card) => (
            <div
              key={card.key}
              className="card"
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '0.85rem'
              }}
            >
              <div style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                fontFamily: 'var(--font-mono)',
                fontSize: '0.75rem',
                fontWeight: 700,
                color: 'var(--text-subtle)'
              }}>
                <span>{card.tag}</span>
                <span style={{ color: card.accent }}>{card.criterion}</span>
              </div>

              <div style={{
                background: 'var(--bg-subtle)',
                border: '1px solid var(--border-color)',
                borderRadius: '8px',
                padding: '0.9rem',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center'
              }}>
                <div style={{
                  width: '2.75rem',
                  height: '2.75rem',
                  borderRadius: '8px',
                  background: card.accentBg,
                  border: `1px solid ${card.accentBorder}`,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  color: card.accent
                }}>
                  {card.icon}
                </div>
              </div>

              <h3 style={{ fontSize: '1.2rem', margin: 0, color: 'var(--text-main)' }}>
                {card.title}
              </h3>

              <p style={{ fontSize: '0.875rem', color: 'var(--text-muted)', lineHeight: '1.55', margin: 0 }}>
                {card.description}
              </p>

              <div style={{
                marginTop: 'auto',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                paddingTop: '0.85rem',
                borderTop: '1px solid var(--border-color)',
                fontFamily: 'var(--font-mono)',
                fontSize: '0.75rem'
              }}>
                <span style={{ color: 'var(--text-subtle)' }}>Referral Cutoff</span>
                <span style={{ color: 'var(--text-main)', fontWeight: 700 }}>
                  {formatCutoff(thresholds?.[card.key], thresholdStatus)}
                </span>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
