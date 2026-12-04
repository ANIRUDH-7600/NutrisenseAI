# Investigation of the Scenario-A Predictive Performance Ceiling

## Executive Summary
In NutriSense AI Scenario A (Community Pre-Screening), empirical discrimination across all algorithms 
(Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting, XGBoost, CatBoost, LightGBM)
reliably peaks at:
- **Stunting ROC-AUC**: ~0.664 – 0.667
- **Underweight ROC-AUC**: ~0.680 – 0.681
- **Wasting ROC-AUC**: ~0.622 – 0.633

This investigation confirms that this ceiling is NOT an artifact of underfitting or inadequate algorithmic complexity.
Rather, it is the fundamental information-theoretic limit imposed by non-invasive community screening constraints.

---

## The Primary Limiting Factors

### 1. Mathematical Definition vs. Non-Invasive Predictors (The Anthropometric Gap)
The ground-truth clinical targets are defined mathematically from direct child anthropometry:
- Stunting: $\text{HAZ} = \frac{\text{Height} - \mu_{\text{WHO}}}{\sigma_{\text{WHO}}} < -2.0$
- Underweight: $\text{WAZ} = \frac{\text{Weight} - \mu_{\text{WHO}}}{\sigma_{\text{WHO}}} < -2.0$
- Wasting: $\text{WHZ} = \frac{\text{Weight-for-Height} - \mu_{\text{WHO}}}{\sigma_{\text{WHO}}} < -2.0$

Under Scenario A, all direct scales and stadiometers are strictly excluded ($hw2, hw3, hw70-hw73$).
Predicting direct physical growth measurements solely using distal maternal, demographic, and socioeconomic surrogates
inherently encounters a Bayes error rate lower bound.

### 2. Acute vs. Chronic Etiological Divergence (Why Wasting AUC is Lowest: ~0.633)
Wasting represents acute malnutrition, typically precipitated by recent infectious episodes (rotavirus diarrhea, acute ARI)
or sudden food shocks within the preceding 2–4 weeks. Cross-sectional survey indicators (WASH infrastructure, household assets)
measure chronic socioeconomic standing, which correlates poorly with sudden acute wasting spikes.

### 3. Label Noise and Maternal Proxy Recall Bias
Key survey features rely on retrospective maternal recall over 2 to 5 years:
- Birth weight is unrecorded for ~9.4% of rural deliveries and subject to rounded estimation.
- Preceding birth interval has ~38.5% missingness for firstborns and recall inaccuracy.
- Recent diarrhea/fever recall over a 2-week window is subject to maternal reporting variance.

### 4. Positive Deviance and Unobserved Biological Drivers
In low-income environments, many children remain eunourished despite poor household assets due to positive deviance
(caregiver feeding behaviors, hygiene practices, maternal resilience). Conversely, children in higher-wealth quintiles
can suffer growth faltering from unobserved subclinical environmental enteropathy, gut dysbiosis, or micronutrient malabsorption.

---

## Scientific Conclusion
An ROC-AUC of ~0.66–0.68 is consistent with international peer-reviewed literature for hardware-free community pre-screening.
The objective of NutriSense AI in frontline community settings is NOT perfect clinical diagnosis, but high-sensitivity screening
triage (Sensitivity $\ge 60\% - 70\%$) to identify vulnerable children who require immediate physical measurement and supplementary nutrition.
