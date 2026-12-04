# NutriSense AI - Dataset Repository

This folder consolidates all datasets, microdata, split manifests, and data dictionaries used in the **NutriSense AI** childhood malnutrition risk intelligence project.

---

## 📁 Directory Structure

```text
dataset/
├── README.md                          # This documentation file
│
├── raw/                               # Raw DHS/NFHS-5 microdata (confidential survey data)
│   └── IAKR7EDT/
│       ├── IAKR7EFL.DTA               # Stata microdata (441 MB, 232,920 raw KR records)
│       ├── IAKR7EFL.DO                # Stata do-file (value label definitions)
│       ├── IAKR7EFL.DCT               # Stata dictionary specification
│       ├── IAKR7EFL.FRQ               # Unweighted frequency distributions
│       ├── IAKR7EFL.FRW               # Weighted frequency distributions
│       └── IAKR7EFL.MAP               # Variable mapping index
│
├── processed/                         # Cleaned & modeled datasets for analysis & ML
│   ├── cleaned_u5_data.csv            # Cleaned 0-59m records (221,263 rows, 76.6 MB)
│   ├── cleaned_u5_data.csv.gz         # Compressed archive (18.2 MB)
│   ├── cleaned_u5_with_targets.csv    # Cleaned records with Stunting, Underweight, Wasting labels (87.2 MB)
│   ├── cleaned_u5_with_targets.csv.gz # Compressed archive (20.0 MB)
│   ├── split_manifest.csv             # Train / Validation / Test split assignments (2.9 MB)
│   └── split_manifest.csv.gz          # Compressed archive (586 KB)
│
└── metadata/                          # Data dictionaries, schemas, and audits
    ├── data_dictionary.csv            # Full dictionary of variables, DHS questions & encodings
    ├── target_statistics.json         # Valid sample sizes & target prevalences
    ├── split_metadata.json            # Household partition counts and zero-overlap verification
    ├── feature_metadata_v2.json       # Production 30-feature schema specifications
    └── cleaning_audit.json            # Ingestion, eligibility filtering, and cleaning audit
```

---

## 📊 Dataset Summaries & Statistics

### 1. Cohort Construction (NFHS-5 / 2019–2021)
* **Raw Survey Records:** 232,920 children in the Children's Recode (KR) file.
* **Eligible Cohort:** 221,263 living children aged 0–59 months.
* **Unique Households:** 164,339 households.
  * **Single-child households:** 115,922 (70.5%)
  * **Multi-child households:** 48,417 (29.5%, containing 105,341 children)

### 2. Anthropometric Target Definitions & Prevalence
* **Stunting:** Height-for-Age Z-score (HAZ) $< -2.00$
  * Valid records: 206,025 | Positive: 73,072 | **Prevalence: 35.47%**
* **Underweight:** Weight-for-Age Z-score (WAZ) $< -2.00$
  * Valid records: 210,524 | Positive: 65,043 | **Prevalence: 30.90%**
* **Wasting:** Weight-for-Height Z-score (WHZ) $< -2.00$
  * Valid records: 201,687 | Positive: 37,553 | **Prevalence: 18.62%**
* **All Three Anthropometric Z-scores Available:** 198,802 children

### 3. Household-Grouped Partitions (70 / 15 / 15)
To prevent cross-partition contextual data leakage, splitting was performed at the **household level** (`cluster_id` + `household_number`) with seed 42:
* **Training Set:** 155,041 children across 115,037 households (70.00%)
* **Validation Set:** 33,153 children across 24,651 households (15.00%)
* **Locked-Test Set:** 33,069 children across 24,651 households (15.00%)
* **Household Overlap:** Exactly 0 between all splits.

---

## 🚀 Quick Start / Loading Datasets (Python)

### Loading Processed Data with Pandas:
```python
import pandas as pd

# Load cleaned records with malnutrition targets
df = pd.read_csv("dataset/processed/cleaned_u5_with_targets.csv")
print(f"Loaded {len(df):,} records with columns: {list(df.columns)}")

# Or load directly from compressed gzip:
df_gz = pd.read_csv("dataset/processed/cleaned_u5_with_targets.csv.gz")

# Load household split manifest
split_df = pd.read_csv("dataset/processed/split_manifest.csv")
print(split_df['split'].value_counts())
```

### Loading Raw Microdata (.DTA):
```python
import pandas as pd

# Load raw DHS Stata file (requires pyreadstat or read_stata)
raw_df = pd.read_stata("dataset/raw/IAKR7EDT/IAKR7EFL.DTA", convert_categoricals=False)
print(f"Raw shape: {raw_df.shape}")
```

---

## ⚖️ Ethics, Privacy, and Licensing Notice
The raw microdata in `dataset/raw/IAKR7EDT/` originates from the **National Family Health Survey (NFHS-5), 2019–2021**, provided by the International Institute for Population Sciences (IIPS) and ICF via The DHS Program. Usage is subject to the DHS Program terms of use for registered research purposes only. Direct distribution or re-identification of survey participants is strictly prohibited.
