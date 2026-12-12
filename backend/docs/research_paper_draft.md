# NutriSense AI: A Leakage-Resistant Machine Learning Framework for Community Pre-Screening of Childhood Undernutrition in India Without Current Child Anthropometry

> **Status:** Phase 3 Audited Manuscript Draft (For Author Review — Not Final / Not Publication-Ready)
> **Note on Venue Format:** No conference `.tex` or `.docx` template was found in the repository. This draft is formatted in editable academic Markdown following standard IEEE research paper structure.

**Authors:** `[AUTHOR CONFIRMATION REQUIRED: Full Names, Institutional Affiliations, Department, City/Country, and Contact Emails]`
**Target Venue:** `[AUTHOR CONFIRMATION REQUIRED: Target Conference / Journal Name and Formatting Template]`

---

## Abstract

Early identification of childhood undernutrition in low- and middle-income countries is frequently delayed by shortages of calibrated child weighing scales, length boards, stadiometers, and trained anthropometry personnel in dispersed primary healthcare settings. We present **NutriSense AI**, an end-to-end machine learning pre-screening framework and security-hardened web application designed to prioritize children aged 0–59 months for confirmatory physical measurement using **30 predictors excluding current child anthropometric measurements** (Scenario A: child-anthropometry-free community pre-screening, relying on caregiver interviews, historical birth weight from health cards or maternal recall when available, and maternal BMI with an explicit missingness indicator when unmeasured). Using microdata from the India National Family Health Survey (NFHS-5, 2019–2021; $N = 221,263$ eligible children across $164,339$ households), we enforce strict household-grouped partitioning (70% training, 15% validation, 15% held-out test; zero household overlap) and exclude all current child anthropometric variables and four sensitive social attributes (`caste_category`, `religion_category`, `household_head_female`, `mother_education_level`). Across an eight-model validation benchmark and held-out test evaluation ($N_{\text{test}} = 33,069$ total records; target-specific valid $N = 30,772$ stunting, $31,433$ underweight, $30,148$ wasting), the deployed unweighted LightGBM baseline (`nutrisense-scenario-a-v1.0.0`) achieves moderate discrimination—**Stunting ROC-AUC = 0.6640** (PR-AUC = 0.5134, Sensitivity = 60.89% at validation-selected $\tau = 0.36$), **Underweight ROC-AUC = 0.6808** (PR-AUC = 0.4827, Sensitivity = 67.53% at $\tau = 0.30$), and **Wasting ROC-AUC = 0.6328** (PR-AUC = 0.2737, Sensitivity = 68.83% at $\tau = 0.17$)—with well-calibrated validation-set probabilities ($\text{ECE} \le 0.0082$). Controlled ablation studies and 1,000-iteration paired bootstrap testing on the validation split comparing 30-feature vs. 42-feature tuned LightGBM pipelines show no statistically significant ROC-AUC gain from the 12 domain-engineered features ($p = 0.557$ stunting, $p = 0.344$ underweight, $p = 0.253$ wasting), reflecting an empirical predictive plateau across the evaluated tabular configurations when current child growth measurements are withheld. Accordingly, the 30-feature baseline (`v1.0.0`) is retained as the active deployed model, integrated with TreeSHAP explanations, non-overwriting counterfactual What-If simulation, and feeding guidance informed by ICMR-NIN (2020) and WHO infant and young child feeding (IYCF) principles. NutriSense AI is strictly a **pre-screening prioritization support tool** and does not provide clinical diagnoses.

**Keywords:** Childhood Undernutrition, Stunting, Underweight, Wasting, Community Pre-Screening, LightGBM, TreeSHAP, NFHS-5, Leakage-Resistant Evaluation, Public Health Informatics.

---

## I. Introduction

Childhood undernutrition—encompassing chronic linear growth failure (stunting), composite weight deficit (underweight), and acute wasting—remains a major public health challenge in low- and middle-income countries (LMICs) [1], [2]. In India, community-level nutritional surveillance relies on frontline workers (such as Accredited Social Health Activists [ASHAs] and Anganwadi workers) conducting periodic physical anthropometry. In practice, dispersed primary healthcare centers experience persistent operational bottlenecks: missing, broken, or uncalibrated infant scales and length boards; measurement and transcription errors during high-volume camps; and infrequent visitation cadences that delay identification until severe growth deficits are established.

To address upstream triage when child anthropometry equipment is unavailable, we investigate **Scenario A (Child-Anthropometry-Free Community Pre-Screening)**: estimating a child's empirical risk of stunting, underweight, and wasting from **30 predictors excluding current child anthropometric measurements** (child demographics, historical birth weight from health cards or recall, recent 2-week morbidity symptoms, maternal health profile including optional maternal BMI, and household environmental/socioeconomic conditions). Crucially, Scenario A operates strictly as an **upstream prioritization signal** to direct scarce physical measurement equipment to higher-risk children; it is **not** a clinical diagnostic device and does not replace confirmatory anthropometry.

### Contributions
1. **Leakage-Resistant Multi-Target Benchmark:** We construct a household-grouped 70/15/15 benchmark ($N = 221,263$ eligible children; $164,339$ households; 0 household overlap) from NFHS-5 (2019–2021) [2] with zero current child anthropometric leakage and explicit exclusion of four sensitive social attributes.
2. **Rigorous Statistical & Predictive Plateau Audit:** Across eight model configurations, ablation studies, 5-fold feature stability analysis, and 1,000-iteration paired bootstrap significance testing, we demonstrate that domain feature engineering (`v2.1.0`) does not statistically outperform tuned 30-feature LightGBM, documenting an empirical predictive plateau across tested configurations and retaining the 30-feature baseline (`v1.0.0`).
3. **Explainable, Security-Hardened Deployment:** We operationalize the verified baseline (`nutrisense-scenario-a-v1.0.0`) in an authenticated FastAPI + React + MongoDB web application featuring observation-level TreeSHAP explanations [7], non-overwriting counterfactual What-If simulation, feeding guidance informed by ICMR-NIN [10] and WHO IYCF principles [11], [12], SHA-256 model integrity verification, and user-level screening record isolation.

---

## II. Related Work

Machine learning (ML) models trained on Demographic and Health Surveys (DHS) and India's National Family Health Survey (NFHS) have been increasingly explored for population-level nutritional risk stratification [3]–[5]. Bitew et al. [3] evaluated multiple ML classifiers (including XGBoost, Random Forest, and logistic regression) on Ethiopian DHS data to predict stunting, underweight, and wasting among under-five children, highlighting the importance of socioeconomic, maternal, and birth-related predictors. In the Indian NFHS-5 context, Arya et al. [4] combined NFHS-5 survey indicators with satellite-derived environmental covariates using Random Forest and support vector models to identify household-level stunting determinants such as poverty, dependency ratios, and maternal factors. More broadly, a recent meta-analysis by Rao et al. [5] synthesized DHS-based ML studies across stunting, wasting, and underweight, demonstrating widespread adoption of tree-based ensembles while noting substantial heterogeneity in validation protocols and reported discrimination.

Despite growing interest, key methodological and translational gaps remain in DHS/NFHS childhood malnutrition modeling:
1. **Cluster-Safe Evaluation and Child-Anthropometry Exclusion:** Standard random train/test splits (e.g., 70/30 partitioning in [3]) do not group multi-child households, allowing siblings from the same domestic environment to span training and evaluation sets, while aggregated household-level modeling [4] does not directly support individual child-level screening. Furthermore, Rao et al. [5] identified recurring PROBAST analytical-domain concerns across DHS ML studies—including inconsistent predictor selection, missing-data handling, and limited external validation. As a methodological safeguard for community triage, NutriSense AI enforces **household-grouped partitioning** alongside **strict exclusion of current child anthropometric measurements**.
2. **Insufficient Statistical Auditing of Model Complexity:** Tree-boosting frameworks such as LightGBM [6] are widely favored for tabular survey data due to histogram binning and leaf-wise growth, yet incremental accuracy gains from domain feature engineering or hyperparameter tuning are rarely tested for statistical significance using paired bootstrap confidence intervals or controlled ablation studies.
3. **Explainability and Operational Translation:** Rao et al. [5] noted a translational gap between retrospective DHS models and point-of-care workflows. In clinical decision support systems (CDSS), post-hoc attribution methods such as TreeSHAP [7] bridge global model behavior and local patient-level explanations, though systematic reviews of XAI-enabled CDSS [8] emphasize that raw Shapley visualizations can be difficult for frontline staff to interpret without structured clinical framing.

To address these gaps, NutriSense AI combines a strict household-grouped, child-anthropometry-free NFHS-5 evaluation protocol with paired bootstrap significance testing, probability calibration auditing [9], TreeSHAP local explanations [7], and an implemented full-stack pre-screening prototype featuring JWT authentication, strict schema sanitization, SHA-256 model integrity verification, counterfactual What-If simulation, and non-diagnostic safety guardrails.

---

## III. Methodology

### A. Dataset, Cohort Construction, and Target Definitions
This study uses individual-level microdata from the **India National Family Health Survey (NFHS-5, 2019–2021)** Children's Recode (`IAKR7EFL.DTA`), administered by the International Institute for Population Sciences (IIPS) under the Ministry of Health and Family Welfare (MoHFW), Government of India, and distributed via The DHS Program [2]. Raw microdata is restricted under DHS data use agreements and is excluded from version control.

From **232,920** raw KR records, filtering for living children (`b5 == 1`) aged 0–59 completed months (`0 <= hw1 <= 59`) yields an eligible cohort of **$N = 221,263$ children** nested within **$164,339$ unique households** (115,922 single-child households [70.54%] and 48,417 multi-child households [29.46%], containing 105,341 children) and $172,421$ mothers.

Ground-truth binary targets follow the **WHO Child Growth Standards (2006)** [1], defined as z-scores **strictly below `-2.00` SD** (`< -2.0`). This strict inequality is mathematically consistent with exact boundary values (`-2.00`) being classified as negative (`0`), which was programmatically verified in `create_targets.py`. Because anthropometric z-scores are missing or flagged (`>= 9000`) for subsets of eligible children in NFHS-5, target-specific valid sample sizes differ from the total cohort:
- **Stunting** ($\text{HAZ} < -2.00$): $206,025$ valid records ($15,238$ missing/flagged); $73,072$ positive (**35.47%**, imbalance ratio 1:1.82).
- **Underweight** ($\text{WAZ} < -2.00$): $210,524$ valid records ($10,739$ missing/flagged); $65,043$ positive (**30.90%**, imbalance ratio 1:2.24).
- **Wasting** ($\text{WHZ} < -2.00$): $201,687$ valid records ($19,576$ missing/flagged); $37,553$ positive (**18.62%**, imbalance ratio 1:4.37).
- **Complete-case intersection** (all three valid z-scores): $198,802$ children, of whom 48.32% ($96,055$) have no deficit, 15.93% stunting only, 15.11% stunting + underweight, 7.28% underweight + wasting, 6.42% wasting only, 2.10% underweight only, and 4.84% ($9,626$) all three concurrently.

### B. Scenario-A 30-Feature Schema and Leakage Governance
The production feature schema (`scenario-a-30-v1`) comprises **30 predictors excluding all current child anthropometric measurements**:
- **5 Categorical Features (One-Hot Encoded):** `child_age_group` (6 brackets: 00–05m to 48–59m), `delivery_place_type` (Home, Public Facility, Private Facility, Other), `drinking_water_type` (Improved Piped, Improved Groundwater, Unimproved), `sanitation_facility_type` (Flush Toilet, Pit Latrine, Open Defecation, Other), and `state_id` (36 Indian States/Union Territories).
- **25 Numerical, Ordinal, and Binary Features:**
  - *Demographics & Birth History (10):* `child_age_months`, `child_sex_male`, `birth_order`, `is_multiple_birth`, `is_firstborn`, `preceding_birth_interval_months` (38.47% missing, primarily firstborns), `birth_size_ordinal` (1.30% missing), `birth_weight_kg` (9.44% missing; derived from NFHS-5 `m19` historical birth weight at birth in 500–6000 g from health cards or maternal recall, **not** a current child measurement), `birth_weight_missing`, `still_breastfeeding` (4.47% missing).
  - *Recent 2-Week Morbidities (3):* `diarrhea_recent` (0.11% missing), `fever_recent` (0.07% missing), `cough_recent` (0.12% missing).
  - *Maternal Health & Reproductive Profile (7):* `mother_age_years`, `mother_age_first_birth`, `mother_bmi` (2.65% missing; derived from NFHS-5 `v445 / 100.0`, reflecting measured maternal BMI at survey and requiring maternal height/weight if collected de novo, though optional in deployment via `mother_bmi_missing`), `mother_bmi_missing`, `total_children_born`, `anc_visits_count` (23.82% missing), `anc_visits_missing`.
  - *Household Environment & Socioeconomic Status (5):* `wealth_quintile`, `is_rural`, `has_electricity`, `clean_cooking_fuel`, `household_size`.

Because `mother_bmi` is a maternal anthropometric measurement when not already recorded on a maternal health card, Scenario A is accurately characterized as **child-anthropometry-free** (requiring zero child scales or length boards) rather than strictly measurement-free in all cases. All current child anthropometric variables (`hw2`, `hw3`, `hw70`–`hw73`, `hw4`–`hw12`), survey design identifiers, and **four sensitive social attributes** (`caste_category`, `religion_category`, `household_head_female`, `mother_education_level`) are strictly excluded. Pipeline leakage audits (`audit_ml_pipeline.py`) programmatically verify zero contamination.

### C. Household-Grouped Partitioning and Held-Out Test Chronology
To prevent intra-household cluster leakage between siblings, splitting is performed at the **household unit** (`v001`, `v002`) using composite multi-target stratification with `random_seed = 42`:
- **Training:** $155,041$ children across $115,037$ households (70.00% households / 70.07% records).
- **Validation:** $33,153$ children across $24,651$ households (15.00% households / 14.98% records).
- **Held-Out Test:** $33,069$ children across $24,651$ households (15.00% households / 14.95% records; valid target counts: $30,772$ stunting, $31,433$ underweight, $30,148$ wasting).
- **Household Overlap:** Verified as **0** across all split pairs.

Within each target-specific Scikit-Learn `ColumnTransformer` pipeline (fitted strictly on the training split), numerical features undergo median imputation and `StandardScaler` normalization, and categorical features undergo most-frequent imputation and `OneHotEncoder(handle_unknown="ignore")`.

**Test-Set Evaluation Chronology:** In `train_benchmarks.py` and `deep_research_validation.py`, all algorithm comparisons, ablation studies, calibration fits, and threshold selections used strictly the training and validation partitions (`split == "train"` / `"val"`). Repository artifact timestamps document **three** sequential evaluation runs touching the held-out test partition (`split == "test"`):
1. `final_test_metrics.json` (September 22, 2026): preliminary evaluation of the legacy 34-feature model.
2. `final_test_metrics_v2.json` (September 25, 2026): evaluation of the 30-feature `v1.0.0` baseline (`final_test_evaluation.py`) after removing the 4 sensitive attributes.
3. `final_test_metrics_improved.json` / `improved_vs_baseline_metrics.json` (October 12, 2026): descriptive evaluation of the `v2.1.0` candidate (`train_improved_models.py`).

No preprocessing parameters, feature-engineering definitions, or operating thresholds were fitted on test data, and `v2.1.0` test metrics did not trigger model promotion (`v1.0.0` was retained). However, because the test partition was accessed across multiple project stages (and repository logs cannot independently prove zero informal feedback between the September 22 legacy run and subsequent schema governance), we refer to it transparently as a **held-out test partition** rather than claiming single-access isolation.

### D. Active Deployed Model vs. Experimental Candidates
1. **Active Deployed Baseline (`nutrisense-scenario-a-v1.0.0`):** Unweighted LightGBM classifier (`LGBMClassifier` [6]; `n_estimators=100, max_depth=6, num_leaves=31, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8`) trained on the 30 `scenario-a-30-v1` features for each target separately (`['preprocessor', 'classifier']`, producing **77** transformed model-matrix columns after one-hot encoding). Loaded via `models/model_registry.json` for `/api/v1/screen`, `/api/v1/explain`, and `/api/v1/what-if`. Validation-selected operating thresholds ($\tau$) targeting $\ge 60\%$ sensitivity on imbalanced outcomes are **$\tau = 0.36$ (Stunting)**, **$\tau = 0.30$ (Underweight)**, and **$\tau = 0.17$ (Wasting)**.
2. **Experimental Candidates (`v2.1.0` & Multi-Algorithm Benchmark):** We benchmarked seven additional configurations on the validation split—Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting, XGBoost, CatBoost, and a tuned LightGBM pipeline (`nutrisense-scenario-a-v2.1.0-production`; `n_estimators=160` for stunting/underweight, `150` for wasting, `max_depth=6, num_leaves=31, learning_rate=0.05, subsample=0.85, colsample_bytree=0.75, min_child_samples=40, reg_alpha=0.1, reg_lambda=1.0`). The `v2.1.0` pipeline accepts the same **30 raw predictors** and internally derives **12** domain features via `DomainFeatureTransformer` (`'fe'`), yielding **42** intermediate columns and **89** transformed model-matrix columns (`['fe', 'preprocessor', 'classifier']`); it is **not** used by the production inference path.

### E. Deployed System Architecture and Explainability
The active `v1.0.0` models are served via an asynchronous **FastAPI** backend with **MongoDB** persistence (`Motor`), **React 18 + Vite** frontend, bcrypt password hashing (12 rounds), HMAC-SHA256 JWT authentication with server-side `jti` token revocation, user-level ownership enforcement on screening records, Pydantic v2 strict schema validation (`extra="forbid"`), and SHA-256 model weight verification on startup. Integrated modules include:
- **TreeSHAP Explainability (`/api/v1/explain`):** Real-time observation-level feature attributions [7] separating risk-increasing and protective factors.
- **Counterfactual What-If Simulator (`/api/v1/what-if`):** Evaluates hypothetical care/lifestyle changes on identical `v1.0.0` models without modifying stored screening records.
- **Personalized Nutrition Guidance (`/api/v1/recommendations`):** Age-bracketed feeding guidance and daily targets informed by ICMR-NIN (2020) [10] dietary recommendations and WHO infant and young child feeding (IYCF) principles (exclusive breastfeeding for 0–5 months, introduction of complementary foods from 6 months, and continued breastfeeding up to 2 years or beyond) [11], [12], accompanied by non-diagnostic disclaimers.

---

## IV. Experimental Setup

All experiments were executed in Python using `scikit-learn`, `lightgbm` [6], `xgboost`, `catboost`, and `shap` [7] with `RANDOM_SEED = 42`.
- **Evaluation Metrics:** Threshold-independent discrimination is measured via **ROC-AUC** and **PR-AUC** (critical under class imbalance, particularly 18.62% wasting prevalence), while threshold-independent probability reliability is evaluated via **Brier Score** [9], **Expected Calibration Error (ECE, 10 bins)**, and logistic calibration intercept/slope on the validation split. Threshold-dependent operational triage performance at validation-selected operating points is measured via **Sensitivity (Recall)**, **Specificity**, **Precision (PPV)**, **NPV**, **F1-Score**, and **Balanced Accuracy**.
- **Uncertainty & Significance:** Held-out test metrics include **1,000-iteration non-parametric bootstrap 95% confidence intervals**. Paired validation differences between 30-feature and 42-feature tuned LightGBM pipelines (`deep_research_validation.py`) are tested via **1,000-iteration paired bootstrap** testing $H_0: \Delta\text{ROC-AUC} = 0$.

---

## V. Results

### A. Multi-Algorithm Validation Benchmark ($N_{\text{val}} = 33,153$ total; valid $N = 30,885$ stunting, $31,531$ underweight, $30,211$ wasting)
Table I summarizes the reproduced validation benchmark (`train_benchmarks.py`) across all eight model configurations. **ROC-AUC** and **Brier Score** are threshold-independent, whereas **F1-Score** and **Recall (Sensitivity)** are threshold-dependent and were evaluated across all eight algorithms at the common LightGBM validation-selected operating thresholds ($\tau = 0.36$ stunting, $\tau = 0.30$ underweight, $\tau = 0.17$ wasting). Because thresholds were not independently optimized for each algorithm, Table I's threshold-dependent columns reflect triage behavior at shared probability cutoffs rather than an independently optimized operating-point comparison for every algorithm.

| Target | Model | Val ROC-AUC | F1-Score | Recall (Sens.) | Brier Score | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| **Stunting** ($\tau=0.36$) | Logistic Regression | 0.6576 | 0.5313 | 0.6185 | 0.2131 | 1.69 |
| | Random Forest | 0.6559 | 0.5288 | 0.6090 | 0.2141 | 3.93 |
| | Extra Trees | 0.6456 | 0.5195 | 0.5966 | 0.2163 | 4.35 |
| | HistGradientBoosting | 0.6652 | 0.5355 | 0.6111 | 0.2115 | 2.87 |
| | XGBoost | 0.6666 | 0.5361 | 0.6124 | 0.2112 | 1.64 |
| | CatBoost | 0.6646 | 0.5356 | 0.6110 | 0.2116 | 2.95 |
| | **LightGBM (Baseline v1.0.0)** | **0.6666** | **0.5375** | **0.6132** | **0.2113** | **1.21** |
| | LightGBM (Tuned + Eng. v2.1.0) | 0.6671 | 0.5366 | 0.6119 | 0.2112 | 2.12 |
| **Underweight** ($\tau=0.30$) | Logistic Regression | 0.6704 | 0.5074 | 0.6700 | 0.1962 | 1.82 |
| | Random Forest | 0.6708 | 0.5080 | 0.6769 | 0.1973 | 3.98 |
| | Extra Trees | 0.6552 | 0.4989 | 0.6742 | 0.2007 | 4.53 |
| | HistGradientBoosting | 0.6800 | 0.5134 | 0.6715 | 0.1942 | 2.85 |
| | XGBoost | 0.6785 | 0.5113 | 0.6710 | 0.1946 | 1.58 |
| | CatBoost | 0.6778 | 0.5098 | 0.6616 | 0.1946 | 3.16 |
| | **LightGBM (Baseline v1.0.0)** | **0.6801** | **0.5135** | **0.6724** | **0.1942** | **1.25** |
| | LightGBM (Tuned + Eng. v2.1.0) | 0.6804 | 0.5138 | 0.6733 | 0.1941 | 2.36 |
| **Wasting** ($\tau=0.17$) | Logistic Regression | 0.6180 | 0.3451 | 0.6829 | 0.1478 | 1.51 |
| | Random Forest | 0.6179 | 0.3470 | 0.7194 | 0.1480 | 3.81 |
| | Extra Trees | 0.6102 | 0.3432 | 0.7175 | 0.1486 | 4.50 |
| | HistGradientBoosting | 0.6219 | 0.3473 | 0.6809 | 0.1475 | 2.37 |
| | XGBoost | 0.6221 | 0.3470 | 0.6850 | 0.1473 | 1.55 |
| | CatBoost | 0.6195 | 0.3457 | 0.6809 | 0.1476 | 3.26 |
| | **LightGBM (Baseline v1.0.0)** | **0.6212** | **0.3466** | **0.6687** | **0.1475** | **1.20** |
| | LightGBM (Tuned + Eng. v2.1.0) | 0.6224 | 0.3478 | 0.6781 | 0.1473 | 2.12 |

Across all three targets, gradient-boosted trees outperform linear and bagging baselines by ~0.004–0.012 ROC-AUC, while differences among LightGBM, XGBoost, HistGradientBoosting, and CatBoost remain within $\le 0.003$ ROC-AUC.

### B. Held-Out Test Performance (Active Model `v1.0.0`)
Table II reports the held-out test evaluation (`final_test_metrics_v2.json`, $N_{\text{test}} = 33,069$ total records; target-specific valid $N$ reflects records with non-missing anthropometric ground truth) for the deployed unweighted LightGBM baseline (`nutrisense-scenario-a-v1.0.0`) with 95% bootstrap confidence intervals.

| Target ($N_{\text{valid}}$) | Validation-selected $\tau$ | ROC-AUC [95% CI] | PR-AUC [95% CI] | Sensitivity [95% CI] | Specificity [95% CI] | Precision (PPV) | F1-Score | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stunting** (30,772) | 0.36 | 0.6640 [0.6572, 0.6700] | 0.5134 [0.5029, 0.5229] | 60.89% [59.96%, 61.82%] | 63.24% [62.57%, 63.88%] | 47.82% | 0.5357 | 0.2118 |
| **Underweight** (31,433) | 0.30 | 0.6808 [0.6741, 0.6876] | 0.4827 [0.4728, 0.4940] | 67.53% [66.59%, 68.49%] | 58.45% [57.82%, 59.08%] | 42.06% | 0.5183 | 0.1946 |
| **Wasting** (30,148) | 0.17 | 0.6328 [0.6249, 0.6408] | 0.2737 [0.2641, 0.2831] | 68.83% [67.64%, 69.98%] | 49.95% [49.26%, 50.60%] | 23.99% | 0.3558 | 0.1467 |

Validation-to-test generalization is stable across all targets (Stunting: 0.6666 $\to$ 0.6640; Underweight: 0.6801 $\to$ 0.6808; Wasting: 0.6212 $\to$ 0.6328).

### C. Feature-Engineering Significance Audit & `v2.1.0` Comparison
Note that Table I (`train_benchmarks.py`) compares the untuned `v1.0.0` baseline (`n_estimators=100, lr=0.08`, 30 features) against the tuned + engineered `v2.1.0` candidate (`n_estimators=160, lr=0.05`, 42 features), whereas the paired 1,000-iteration bootstrap significance test in `deep_research_validation.py` (`statistical_significance_report.json`) holds the tuned LightGBM hyperparameters fixed (`n_estimators=160, lr=0.05, min_child_samples=40, reg_alpha=0.1, reg_lambda=1.0`) to isolate the effect of adding the 12 domain-engineered features on the validation split:
- **Stunting:** 30-feature tuned LightGBM ROC-AUC `0.6670` vs. 42-feature `0.6670` ($\Delta\text{ROC-AUC} = -0.00007$, 95% CI: $[-0.00086, +0.00067]$, $p = 0.557$).
- **Underweight:** 30-feature tuned LightGBM ROC-AUC `0.6804` vs. 42-feature `0.6806` ($\Delta\text{ROC-AUC} = +0.00021$, 95% CI: $[-0.00069, +0.00106]$, $p = 0.344$).
- **Wasting:** 30-feature tuned LightGBM ROC-AUC `0.6219` vs. 42-feature `0.6224` ($\Delta\text{ROC-AUC} = +0.00051$, 95% CI: $[-0.00101, +0.00213]$, $p = 0.253$).

Controlled ablation studies (`ablation_study_results.csv`, Exp A–F) using the same tuned hyperparameters confirm that adding maternal, child vulnerability, healthcare, or WASH engineered features keeps validation ROC-AUC within $\pm 0.0005$ of the 30-feature baseline. On the held-out test set (`improved_vs_baseline_metrics.json`), `v2.1.0` achieved nearly identical ROC-AUC to `v1.0.0` (0.6639 stunting, 0.6813 underweight, 0.6329 wasting). Consequently, **`v1.0.0` is retained as the active deployed model**.

### D. Calibration, Explainability, Subgroup Disparities, and Multi-Target Overlap
- **Validation-Set Calibration:** On the validation split (`calibration_analysis_report.json`, $N_{\text{val}} = 33,153$), uncalibrated LightGBM exhibits low Expected Calibration Error (**ECE = 0.0071** stunting, **0.0082** underweight, **0.0061** wasting; Brier scores **0.2112**, **0.1942**, and **0.1474**; calibration slopes 1.0761, 1.0857, and 1.0091, respectively). In contrast, post-hoc Platt sigmoid scaling (`CalibratedClassifierCV(..., method="sigmoid", cv=3)`) **did not improve probability quality in this experiment**: Brier scores degraded across all three targets (**0.2198** stunting, **0.2117** underweight, **0.1520** wasting), ECE worsened for stunting (**0.0363**) and underweight (**0.0716**), and logistic calibration slopes became severely distorted or inverted (**2.9716** stunting, **7.4754** underweight, **-3.7474** wasting). Accordingly, uncalibrated LightGBM probabilities are retained for `v1.0.0` (this finding is specific to the evaluated `cv=3` sigmoid experiment and does not imply calibration is universally ineffective).
- **TreeSHAP Global Attributions (`shap_top_features_v2.json`, $N = 5,000$ validation observations):**
  - *Stunting:* `wealth_quintile` (mean $|\text{SHAP}| = 0.19795$, Spearman $r = -0.9745$), `child_age_months` ($0.19709$), `birth_weight_kg` ($0.14825$, $r = -0.9801$), `mother_bmi` ($0.10148$, $r = -0.9695$), and `state_id` ($0.09210$).
  - *Underweight:* `birth_weight_kg` ($0.22008$), `mother_bmi` ($0.18171$), `wealth_quintile` ($0.17847$), `state_id` ($0.15201$), and `child_age_months` ($0.12118$).
  - *Wasting:* `state_id` ($0.15509$), `child_age_months` ($0.13400$), `mother_bmi` ($0.12738$), `birth_weight_kg` ($0.11628$), and `wealth_quintile` ($0.05031$).
  - 5-fold cross-validation (`feature_stability_5fold.json`) confirms stable top feature rankings (e.g., `child_age_months` CV = 0.025, `preceding_birth_interval_months` CV = 0.031). TreeSHAP attributions quantify additive feature contributions within the LightGBM ensemble and do not represent biological mechanisms or causal effects.
- **Subgroup Performance & Threshold-Induced Sensitivity Compression:** Direct validation-set evaluation of the active `v1.0.0` models confirms that while threshold-independent ROC-AUC and subgroup calibration remain moderate/low-ECE across strata, **observed sensitivity at a fixed global cutoff ($\tau$) drops sharply in lower-prevalence subgroups where predicted risk score distributions shift downward**:
  - *Stunting ($\tau = 0.36$):* In Wealth Quintile 1 ($N = 8,296$, 3,750 positives [45.20%]; AUC = 0.6497, ECE = 0.0102), median predicted probability is **0.4580** (positives median `0.4899`), yielding **84.75% sensitivity** (TP = 3,178, FN = 572, TN = 1,538, FP = 3,008; specificity 33.83%, PPV 51.37%). In Wealth Quintile 5 ($N = 4,116$, 927 positives [22.52%]; AUC = 0.6266, ECE = 0.0074), median predicted probability is **0.2205** with the 90th percentile (`0.3266`) below $\tau = 0.36$ (positives median `0.2450`, IQR `[0.1991, 0.2996]`), yielding **9.39% sensitivity** (TP = 87, FN = 840, TN = 3,069, FP = 120; specificity 96.24%, PPV 42.03%). Similarly, infants aged 0–5 months ($N = 2,951$, 720 positives [24.40%]; AUC = 0.6160, ECE = 0.0151) have median predicted probability **0.2418** (90th pct `0.3308 < 0.36`), yielding **9.44% sensitivity** (TP = 68, FN = 652), versus **72.31% sensitivity** (TP = 1,747, FN = 669; median `0.3880`) at 36–47 months ($N = 6,243$, 2,416 positives [38.70%]; AUC = 0.6639).
  - *Underweight ($\tau = 0.30$):* Wealth Quintile 1 ($N = 8,464$, 3,392 positives [40.08%]; median `0.4017`) achieves **88.15% sensitivity** vs. **17.89% sensitivity** in Quintile 5 ($N = 4,201$, 777 positives [18.50%]; median `0.1818`, 90th pct `0.2951 < 0.30`). (The `v2.1.0` candidate in `subgroup_performance_report.csv` exhibits the same pattern: 84.80% vs. 10.57% stunting Q1 vs. Q5; 9.17% vs. 72.35% 0–5m vs. 36–47m; 88.44% vs. 17.50% underweight Q1 vs. Q5.)
  - These disparities occur under a fixed global threshold as predicted probability distributions shift across subgroups; their precise causal mechanisms and optimal subgroup-aware calibration or thresholding strategies require further investigation, raising important fairness and generalization concerns before deployment across heterogeneous populations. Moreover, excluding the four sensitive social attributes (`caste_category`, `religion_category`, `household_head_female`, `mother_education_level`) is an operational governance choice and does not constitute proof of algorithmic fairness, as correlated socioeconomic and geographic predictors (`wealth_quintile`, `state_id`) remain in the model.
- **Multi-Target Error Overlap (`error_overlap_metrics.json`, $N = 29,792$ validation):** Among $1,454$ children concurrently positive for all three deficits, only $164$ (11.28%) were missed by all three models simultaneously, meaning parallel multi-target screening flags the majority of multi-deficit children missed by any single model.

---

## VI. Discussion

Across the eight evaluated tabular configurations and six ablation feature sets, validation discrimination consistently plateaued around ROC-AUC ~0.664–0.667 (stunting), ~0.680–0.681 (underweight), and ~0.621–0.622 (wasting), with held-out test ROC-AUC of 0.6640, 0.6808, and 0.6328 for the `v1.0.0` baseline. Multiple non-exclusive factors may contribute to this empirical predictive plateau: (1) ground-truth targets are defined directly from physical height and weight withheld under Scenario A; (2) cross-sectional survey predictors lack unmeasured proximal drivers such as recent caloric intake, acute infectious timing, subclinical environmental enteropathy, and positive deviance; (3) maternal recall introduces noise in birth weight and 2-week morbidity reports; and (4) the evaluated configurations used fixed/shallow tree depths and standard tabular encodings, so model capacity limits or unmodeled higher-order interactions cannot be formally ruled out by these experiments alone.

Because `v2.1.0` offered no statistically significant gain over `v1.0.0`, retaining the simpler 30-feature `v1.0.0` baseline preserves parsimony, SHA-256 artifact integrity, and strict API/frontend contract consistency without overclaiming accuracy improvements.

---

## VII. Limitations and Safety Positioning

1. **Screening Support Only — Not Clinical Diagnosis:** All outputs are empirical risk probabilities intended solely to prioritize children for confirmatory physical anthropometry. NutriSense AI must not be used for medical diagnosis, treatment prescription, or therapeutic diet planning.
2. **Moderate Discrimination & False Positives/Negatives:** ROC-AUC values of 0.63–0.68 produce substantial false positives (especially for wasting, PPV = 23.99% at $\tau = 0.17$) and false negatives, requiring physical scale/stadiometer confirmation.
3. **Subgroup Sensitivity Disparities & Fairness Risk:** Fixed global thresholds yield very low observed sensitivity in lower-risk strata (e.g., 9.39% in Quintile 5 and 9.44% in infants 0–5m for `v1.0.0` stunting), risking systematic under-referral in non-stereotypical subgroups if deployed without subgroup-aware thresholding.
4. **Maternal Anthropometry & Recall Bias:** Although current child anthropometry is excluded, `mother_bmi` (`v445`) is a maternal anthropometric measure if collected de novo (though optional via `mother_bmi_missing`), and `birth_weight_kg` (`m19`, 9.44% missing) and 2-week morbidity rely on health-card/maternal recall. The cross-sectional design does not support causal inference.
5. **Geographic & Temporal Specificity:** Trained on Indian survey data (2019–2021); external validity in other countries or post-pandemic cohorts is unverified.
6. **Operational & Validation Status:** No prospective clinical field trial has been conducted. Security controls (JWT revocation, ownership isolation, schema validation, and SHA-256 model checks) were verified via automated software test suites rather than an independent third-party penetration test. In-memory rate limiting is single-instance (not distributed via Redis), and automated browser UI visual walkthrough in Chrome remains pending manual sign-off.

---

## VIII. Conclusion

NutriSense AI demonstrates a rigorous, leakage-resistant methodology and deployable full-stack architecture for child-anthropometry-free childhood undernutrition pre-screening. By enforcing household-grouped evaluation, retaining the verified 30-feature LightGBM baseline (`v1.0.0`) after negative significance testing on engineered candidates, and pairing risk scores with TreeSHAP explanations and strict non-diagnostic guardrails, the system provides an honest, reproducible foundation for community nutritional triage research.

---

## Acknowledgments

`[AUTHOR CONFIRMATION REQUIRED: Add institutional/advisor acknowledgments, funding statements (if any), and DHS Program data-access acknowledgment, or omit if not applicable for the target venue.]`

---

## References

[1] World Health Organization (WHO), *WHO Child Growth Standards: Length/Height-for-Age, Weight-for-Age, Weight-for-Length, Weight-for-Height and Body Mass Index-for-Age: Methods and Development*, Geneva: WHO, 2006.

[2] International Institute for Population Sciences (IIPS) and ICF, *National Family Health Survey (NFHS-5), 2019–21: India*, Mumbai: IIPS / Ministry of Health and Family Welfare (MoHFW), Government of India, 2021.

[3] F. H. Bitew, C. S. Sparks, and S. H. Nyarko, "Machine learning algorithms for predicting undernutrition among under-five children in Ethiopia," *Public Health Nutrition*, vol. 25, no. 2, pp. 269–280, 2022. DOI: `10.1017/S1368980021004262`.

[4] P. K. Arya, K. Sur, T. Kundu, S. Dhote, and S. K. Singh, "Unveiling predictive factors for household-level stunting in India: A machine learning approach using NFHS-5 and satellite-driven data," *Nutrition*, vol. 132, Art. 112674, 2025 (Epub Dec. 2024). DOI: `10.1016/j.nut.2024.112674`.

[5] B. Rao, M. Rashid, M. G. Hasan, and G. Thunga, "Machine Learning in Predicting Child Malnutrition: A Meta-Analysis of Demographic and Health Surveys Data," *International Journal of Environmental Research and Public Health*, vol. 22, no. 3, Art. 449, 2025. DOI: `10.3390/ijerph22030449`.

[6] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 3146–3154, 2017.

[7] S. M. Lundberg, G. Erion, H. Chen, A. DeGrave, J. M. Prutkin, B. Nair, R. Katz, J. Himmelfarb, N. Bansal, and S.-I. Lee, "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, vol. 2, no. 1, pp. 56–67, 2020. DOI: `10.1038/s42256-019-0138-9`.

[8] S. Y. Kim, D. H. Kim, M. J. Kim, H. J. Ko, and O. R. Jeong, "XAI-Based Clinical Decision Support Systems: A Systematic Review," *Applied Sciences*, vol. 14, no. 15, Art. 6638, 2024. DOI: `10.3390/app14156638`.

[9] G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, 1950. DOI: `10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2`.

[10] Indian Council of Medical Research – National Institute of Nutrition (ICMR-NIN), *Nutrient Requirements for Indians: Recommended Dietary Allowances (RDA) and Estimated Average Requirements (EAR) – 2020*, Hyderabad, India: ICMR-NIN, 2020.

[11] World Health Organization (WHO), *WHO Guideline for complementary feeding of infants and young children 6–23 months of age*, Geneva: WHO, 2023. ISBN: `978-92-4-008186-4`. URL: `https://www.who.int/publications/i/item/9789240081864`.

[12] World Health Organization (WHO) and UNICEF, *Global Strategy for Infant and Young Child Feeding*, Geneva: WHO, 2003. ISBN: `978-92-4-156221-8`. URL: `https://www.who.int/publications/i/item/9241562218`.
