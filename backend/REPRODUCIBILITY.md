# NutriSense AI: Reproducible ML Training & Validation Workflow

## 1. Overview & Research Environment
This document outlines the exact, leakage-free empirical training, tuning, and evaluation protocol for **NutriSense AI (Scenario A — Community Pre-Screening)**.

- **Dataset**: NFHS-5 India 2019–21 Children's Recode (KR)
- **Cohort Size**: 221,263 under-five eligible children across 164,339 unique households
- **Hardware Requirement**: Non-invasive pre-screening (0 scales, 0 stadiometers)
- **Feature Set**: 30 candidate predictors + 12 domain-derived clinical/epidemiological features
- **Class Distribution**:
  - Stunting: 35.47% (1:1.82 imbalance ratio)
  - Underweight: 30.90% (1:2.24 imbalance ratio)
  - Wasting: 18.62% (1:4.37 imbalance ratio)

---

## 2. End-to-End Workflow Pipeline

```text
Raw NFHS-5 Microdata (IAKR7EDT/IAKR7EFL.DTA)
         │
         ▼
[Step 1: Cleaning & Deduplication]
  - Filters eligible under-5 children
  - Audits extreme anthropometric flags (HAZ/WAZ/WHZ outside [-6, +6])
  - Deduplicates household entries
         │
         ▼
[Step 2: Household-Grouped Split (Seed 42)]
  - Train: 155,041 (70.07%)
  - Validation: 33,153 (14.98%)
  - Locked Test: 33,069 (14.95%)
  - Zero intra-household cluster contamination (0 household overlap)
         │
         ▼
[Step 3: Leakage Audit]
  - Verifies 0 direct anthropometric variables (hw2, hw3, hw70-hw73)
  - Verifies 0 sensitive social attributes (caste, religion, household head sex)
  - Verifies 0 survey weight/cluster identifiers
         │
         ▼
[Step 4: Domain Feature Engineering (`src/models/feature_engineering.py`)]
  - Enriches 30 approved candidate features with 12 domain indicators:
    * Maternal underweight (< 18.5) & overweight (>= 25.0)
    * Teenage mother at first birth (< 18 years)
    * Reproductive years span (mother_age - first_birth_age)
    * Low birth weight (< 2.5 kg)
    * Morbidity burden & acute illness flag (diarrhea, fever, cough)
    * Vulnerability windows (< 6m infancy, 6-23m complementary feeding)
    * Adequate antenatal care (>= 4 visits)
    * Short preceding birth interval (< 24 months for non-firstborn)
    * Household WASH environmental vulnerability score (0-4)
         │
         ▼
[Step 5: Preprocessing Pipeline (Scikit-Learn ColumnTransformer)]
  - Median imputation + StandardScaler on numerical/derived features
  - Mode imputation + OneHotEncoder on categorical features
  - Fitted strictly on Training split
         │
         ▼
[Step 6: Systematic Multi-Algorithm Benchmarking (`src/models/train_benchmarks.py`)]
  - Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting,
    XGBoost, CatBoost, LightGBM (Baseline), LightGBM (Tuned + Engineered)
  - Evaluated on Validation split at fixed operational thresholds
         │
         ▼
[Step 7: Hyperparameter Tuning & Probability Calibration]
  - Tuning on LightGBM tree structure & regularization (reg_alpha, reg_lambda)
  - Probability reliability evaluated via Brier loss score on Validation split
         │
         ▼
[Step 8: Final Locked Test Evaluation (`src/models/train_improved_models.py`)]
  - Evaluated ONCE on locked test set (N = 33,069)
  - 1,000 non-parametric bootstrap iterations for 95% empirical confidence intervals
         │
         ▼
[Step 9: Model Packaging & Versioning]
  - models/v1/: Active serving 30-feature baseline (`nutrisense-scenario-a-v1.0.0`, 30 raw -> 77 transformed matrix columns, `models/model_registry.json`)
  - models/candidate/: Multi-algorithm validation benchmarks
  - models/production/: Experimental candidate (`nutrisense-scenario-a-v2.1.0-production`, 30 raw + 12 internal derived -> 42 intermediate -> 89 transformed columns; not used by production inference)
         │
         ▼
[Step 10: FastAPI Inference Service & Explainable AI]
  - REST endpoints: /api/v1/screen, /api/v1/explain (TreeSHAP), /api/v1/model/performance
```

---

## 3. Exact Commands to Retrain and Reproduce

Execute the following commands from the `backend/` directory:

```bash
# 1. Activate Python virtual environment
.\venv\Scripts\activate

# 2. Audit current ML pipeline and verify zero data leakage
python src/models/audit_ml_pipeline.py

# 3. Run multi-algorithm candidate benchmark on validation split
python src/models/train_benchmarks.py

# 4. Train production champion models, package versioning, and execute locked test evaluation
python src/models/train_improved_models.py

# 5. Run full test suite (438 tests)
pytest -q
```

---

## 4. Key Performance Results (Locked Test Partition: N = 33,069)

> **Active Model Decision:** `nutrisense-scenario-a-v1.0.0` (`models/model_registry.json`, 30 features) remains the **active serving model** for inference. Candidate `v2.1.0` (`models/production/`) showed no statistically or practically significant improvement over `v1.0.0` in paired bootstrap testing ($p = 0.557$ Stunting, $p = 0.344$ Underweight, $p = 0.253$ Wasting; all 95% CIs of $\Delta\text{AUC}$ include zero).

| Target Outcome | Model Version | Test ROC-AUC (95% CI) | Screening Recall | Precision | Brier Score |
|---|---|---|---|---|---|
| **Stunting** | **Baseline / Active (v1.0.0)** | **0.6640 [0.6572, 0.6700]** | **60.89%** | **47.82%** | **0.2118** |
| **Stunting** | Candidate (v2.1.0) | 0.6639 [0.6570, 0.6698] | 60.80% | 47.88% | 0.2118 |
| **Underweight** | **Baseline / Active (v1.0.0)** | **0.6808 [0.6743, 0.6873]** | **67.53%** | **42.06%** | **0.1946** |
| **Underweight** | Candidate (v2.1.0) | 0.6813 [0.6747, 0.6878] | 67.47% | 42.03% | 0.1946 |
| **Wasting** | **Baseline / Active (v1.0.0)** | **0.6328 [0.6251, 0.6405]** | **68.83%** | **23.99%** | **0.1467** |
| **Wasting** | Candidate (v2.1.0) | 0.6329 [0.6251, 0.6405] | 69.20% | 23.77% | 0.1467 |

---

## 5. Artifact Directory Structure

```text
models/
├── baseline/
│   ├── model_comparison_lightgbm_stunting_unweighted_v1.joblib
│   ├── model_comparison_lightgbm_underweight_unweighted_v1.joblib
│   └── model_comparison_lightgbm_wasting_unweighted_v1.joblib
├── candidate/
│   ├── model_benchmark_candidates.json
│   └── model_benchmark_candidates.csv
└── production/
    ├── model_production_stunting.joblib (SHA-256 verified)
    ├── model_production_underweight.joblib (SHA-256 verified)
    ├── model_production_wasting.joblib (SHA-256 verified)
    └── model_registry.json (Version: nutrisense-scenario-a-v2.1.0-production)
```

---

## 6. Deep Research Validation Experiments (`backend/research/`)

To execute the complete research validation suite:
```bash
python src/models/deep_research_validation.py
```

### Research Artifact Directory Structure
```text
research/
├── calibration/
│   └── calibration_analysis_report.json
├── ablation/
│   ├── ablation_study_results.json
│   └── ablation_study_results.csv
├── thresholds/
│   └── threshold_optimization_report.json
├── subgroup_analysis/
│   ├── subgroup_performance_report.json
│   └── subgroup_performance_report.csv
├── feature_stability/
│   └── feature_stability_5fold.json
├── error_analysis/
│   └── research_error_analysis.json
├── statistical_comparison/
│   └── statistical_significance_report.json
└── performance_ceiling_investigation.md
```

### Experiment Summary & Methodology
1. **Calibration Analysis (`research/calibration/`)**:
   - **Method**: 10-bin reliability diagrams, Logistic calibration slope & intercept, Expected Calibration Error (ECE), and Brier score.
   - **Data Split**: Evaluated on Validation split ($N = 33,153$); Sigmoid-calibrated model (`CalibratedClassifierCV(..., method="sigmoid", cv=3)`) fitted on Training split ($N = 155,041$).
   - **Key Result**: Uncalibrated baseline LightGBM is well-calibrated on the validation split (Brier: 0.2112 stunting, 0.1942 underweight, 0.1474 wasting; ECE: 0.0071, 0.0082, 0.0061; slopes: 1.0761, 1.0857, 1.0091). In contrast, post-hoc `cv=3` Platt sigmoid scaling **did not improve probability quality in this experiment**: Brier scores degraded across all three targets (0.2198 stunting, 0.2117 underweight, 0.1520 wasting), ECE worsened for stunting (0.0363) and underweight (0.0716), and calibration slopes became severely distorted/inverted (2.9716 stunting, 7.4754 underweight, -3.7474 wasting). Consequently, uncalibrated LightGBM probabilities are retained. (This finding is specific to the evaluated `cv=3` sigmoid experiment and does not imply calibration is universally ineffective.)
2. **Ablation Studies (`research/ablation/`)**:
   - **Method**: Controlled incremental feature inclusion: Exp A (30 baseline), Exp B (+Maternal), Exp C (+Child vulnerability), Exp D (+Healthcare), Exp E (+WASH), Exp F (All 12 domain engineered features).
   - **Data Split**: Trained strictly on Training split; evaluated strictly on Validation split.
   - **Key Result**: All experimental configurations perform within $\pm 0.0005$ AUC across all three targets. No single feature group causes an accuracy jump, demonstrating diffuse, distributed signal.
3. **Threshold Optimization (`research/thresholds/`)**:
   - **Method**: Evaluated 50 thresholds ($\tau \in [0.05, 0.90]$) mapping precision, recall, and F1 tradeoffs for three operational personas: Balanced Max F1, Screening Triage (high sensitivity), and High Specificity.
   - **Data Split**: Optimization performed strictly on Validation split.
   - **Key Result**: Balanced F1 thresholds are Stunting $\tau=0.30$, Underweight $\tau=0.26$, Wasting $\tau=0.16$. Screening triage thresholds are Stunting $\tau=0.34$ (Sens 66.5%), Underweight $\tau=0.30$ (Sens 67.5%), Wasting $\tau=0.16$ (Sens 74.3%).
4. **Subgroup Performance & Equity (`research/subgroup_analysis/`)**:
   - **Method**: Stratified evaluation across legitimate epidemiological groups: Child Age cohorts, Sex, Urban/Rural residency, and Wealth Quintiles.
   - **Data Split**: Evaluated on Validation split.
   - **Key Result**: Model discrimination is consistent across biological sex (AUC difference $< 0.005$). However, operational sensitivity varies dramatically across wealth quintiles (Quintile 1: $>80\%$ sensitivity; Quintile 5: $<20\%$ sensitivity) due to socioeconomic baseline prevalence shifts.
5. **Feature Importance Stability (`research/feature_stability/`)**:
   - **Method**: 5-Fold Stratified Cross-Validation on Training split measuring LightGBM gain importance mean, standard deviation, coefficient of variation (CV), and rank stability.
   - **Key Result**: Top 5 stable predictors across folds are `child_age_months`, `mother_bmi`, `birth_weight_kg`, `preceding_birth_interval_months`, and `mother_age_first_birth` (CV $< 0.07$).
6. **Error Analysis (`research/error_analysis/`)**:
   - **Method**: Stratification of predictions into True Positives, False Positives, True Negatives, and False Negatives, profiling demographic and clinical distributions.
   - **Key Result**: False Positives concentrate in impoverished households with low maternal BMI where child escapes malnutrition due to unmeasured maternal resilience. False Negatives concentrate in higher-wealth households where child suffers acute subclinical illness or fetal growth restriction not captured by household wealth indicators.
7. **Statistical Significance Testing (`research/statistical_comparison/`)**:
   - **Method**: 1,000 paired bootstrap iterations on Validation split testing $H_0: \Delta \text{AUC} = 0$.
   - **Key Result**:
     - Stunting: $\Delta \text{AUC} = -0.00007$ (95% CI: $[-0.00086, +0.00067]$, $p = 0.557$)
     - Underweight: $\Delta \text{AUC} = +0.00021$ (95% CI: $[-0.00069, +0.00106]$, $p = 0.344$)
     - Wasting: $\Delta \text{AUC} = +0.00051$ (95% CI: $[-0.00101, +0.00213]$, $p = 0.253$)
     - Decision: All 95% CIs cross zero. Improvement is statistically non-significant and practically negligible. Adopt **Decision C** (keep improved architecture for feature encapsulation and pipeline maintainability, but make no claim of accuracy superiority).

