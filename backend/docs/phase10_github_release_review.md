# NutriSense AI — Phase 10: Final GitHub Release Review

**Date:** 2026-12-12  
**Review Mode:** Read-only release review (no commits, no pushes, no staging, no deletions, no code modifications)  
**Active Model:** `nutrisense-scenario-a-v1.0.0` (`scenario-a-30-v1`, thresholds: `0.36` / `0.30` / `0.17`)

---

## 1. Git Status Summary

- **Current Branch:** `submission-readiness`
- **Remote (`origin`):** `https://github.com/ANIRUDH-7600/NutrisenseAI.git` (fetch & push)
- **Tracked Files (`git ls-files`):** `209` files
- **Staged Changes (`git diff --cached --stat`):** `0` (empty)
- **Deleted Files:** `0`
- **Modified Tracked Files (`11`):**
  - `README.md`
  - `backend/REPRODUCIBILITY.md`
  - `backend/src/api/database.py`
  - `backend/src/api/main.py`
  - `backend/src/api/rate_limiter.py`
  - `backend/src/api/routes/screening.py`
  - `backend/src/api/services/model_evaluation_service.py`
  - `frontend/src/components/ExplainableDashboard.jsx`
  - `frontend/src/index.css`
  - `frontend/src/pages/HomePage.jsx`
  - `frontend/src/pages/ResultsPage.jsx`
- **Untracked Files (`25`):**
  - `backend/tests/test_security_hardening_phase8.py`
  - `backend/docs/research_paper_draft.md` (+ `16` audit/QA/release markdown reports)
  - `6` `*.backup*.md` files under `backend/docs/`
  - `backend/research/ablation.zip`
- **Ignored Files Verified (`git status --ignored -s`):**
  - `backend/.env`, `frontend/.env.development`, `backend/IAKR7EDT/`, `dataset/raw/IAKR7EDT/`, `backend/data/interim/*`, `dataset/processed/*`, `backend/models/baseline/`, `backend/models/production/`, `backend/models/v1/research_candidates/`, `backend/archive/`, `backend/venv/`, `venv/`, `frontend/node_modules/`, `frontend/dist/`, `backend/docs/evaluation_report_lineage.csv` (ignored by `*.csv` rule).

---

## 2. Security and Privacy Findings

| Check | Result | Details |
|---|---|---|
| **`.env` & Real Credentials** | **PASS** | `backend/.env` and `frontend/.env.development` are gitignored. Tracked `.env.example` / `backend/.env.example` / `frontend/.env.example` contain placeholders only. |
| **API Keys, Tokens, Passwords, JWT Secrets** | **PASS** | Zero real secrets in tracked or untracked release candidates; `config.py` and `tests/test_security_*.py` contain only placeholder/synthetic test strings. |
| **NFHS-5 Microdata & Private Datasets** | **PASS** | `backend/IAKR7EDT/`, `dataset/raw/IAKR7EDT/`, `*.dta`, `*.parquet`, `*.csv.gz` are excluded by `.gitignore`; `0` tracked sensitive data extensions in `git ls-files`. |
| **Local Database Files & User Records** | **PASS** | `0` `.sqlite`, `.db`, or `.log` files tracked or untracked in the repository. |
| **Local Machine Paths in Untracked QA Docs** | **LOW / REVIEW** | Six untracked docs contain local machine paths (`C:\Users\ANIRUDH\...` or `D:\finalyearproj\Nutrisense-Ai`): `live_chrome_verification_report.md:40`, `manual_ui_verification_report.md:25`, `model_provenance_audit.md:4`, `phase8_security_hardening_report.md:5`, `research_paper_audit_report.md:4`, and `research_paper_audit_report.20261211_2105.backup.md:4`. Redact or keep internal QA logs local if you do not want your Windows username (`ANIRUDH`) in public GitHub history. |

---

## 3. File Classification

| Category | Files |
|---|---|
| **A. Essential for GitHub** | `README.md`, `backend/REPRODUCIBILITY.md`, `backend/src/api/database.py`, `backend/src/api/main.py`, `backend/src/api/rate_limiter.py`, `backend/src/api/routes/screening.py`, `backend/src/api/services/model_evaluation_service.py`, `backend/tests/test_security_hardening_phase8.py`, `frontend/src/components/ExplainableDashboard.jsx`, `frontend/src/index.css`, `frontend/src/pages/HomePage.jsx`, `frontend/src/pages/ResultsPage.jsx`, plus already-tracked `backend/models/model_registry.json` & `backend/models/v1/model_comparison_lightgbm_*_v1.joblib`. |
| **B. Useful Supporting Documentation** | `backend/docs/research_paper_draft.md`, `backend/docs/final_project_release_report.md`, `backend/docs/final_security_deployment_audit.md`, `backend/docs/phase8_security_hardening_report.md`, `backend/docs/model_provenance_audit.md`, `backend/docs/model_version_reconciliation.md`, `backend/docs/reproducibility_issues.md`, `backend/docs/conference_submission_readiness.md`, `backend/docs/research_paper_final_audit.md`, `backend/docs/research_paper_correction_log.md`, `backend/docs/phase2_correction_report.md`, `backend/docs/manual_ui_verification_checklist.md`, `backend/docs/frontend_visual_regression_report.md`, `backend/docs/final_ui_defect_correction_report.md` (note: redact `C:\Users\ANIRUDH` paths in QA logs if publishing). |
| **C. Should Remain Local or Excluded** | `backend/.env`, `frontend/.env.development`, `backend/IAKR7EDT/`, `backend/data/interim/*`, `dataset/processed/*`, `backend/models/production/`, `backend/models/baseline/`, `backend/models/v1/research_candidates/`, `backend/research/ablation.zip`, and the `6` `backend/docs/*.backup*.md` / `pass1_backup.md` files. |
| **D. Requires Manual Review** | The `6` docs containing `C:\Users\ANIRUDH` / `D:\finalyearproj` paths (decide whether to redact or keep local), `backend/docs/evaluation_report_lineage.csv` (currently ignored by `*.csv` in `.gitignore`), and `backend/research/ablation.zip`. |

---

## 4. Proposed Commit Plan (Do Not Execute Automatically)

1. **Commit 1 — `fix: harden API security, fix UI clipping, and align evaluation metadata`**
   - **Files:** `backend/src/api/database.py`, `backend/src/api/main.py`, `backend/src/api/rate_limiter.py`, `backend/src/api/routes/screening.py`, `backend/src/api/services/model_evaluation_service.py`, `backend/tests/test_security_hardening_phase8.py`, `frontend/src/components/ExplainableDashboard.jsx`, `frontend/src/index.css`, `frontend/src/pages/HomePage.jsx`, `frontend/src/pages/ResultsPage.jsx`
   - **Reason:** Groups all verified application code, security hardening, UI defect fixes, and regression tests (`468` backend + `16` frontend passing). No dependencies on Commit 2.
2. **Commit 2 — `docs: update README, reproducibility guide, and release documentation`**
   - **Files:** `README.md`, `backend/REPRODUCIBILITY.md`, `backend/docs/research_paper_draft.md`, `backend/docs/final_project_release_report.md`, `backend/docs/conference_submission_readiness.md` (plus any selected audit reports after path review).
   - **Reason:** Keeps documentation and research manuscript separate from application code changes. Depends logically on Commit 1 test counts/security notes.

---

## 5. Excluded Files and Reasons

- **`.env` & `.env.development`:** Contain local environment configuration / secrets.
- **`backend/IAKR7EDT/`, `dataset/raw/`, `*.parquet`, `*.csv.gz`:** Restricted NFHS-5 microdata and derived survey partitions prohibited from redistribution.
- **`backend/research/ablation.zip` & `backend/docs/*.backup*.md`:** Binary archive and superseded draft backups unnecessary for a clean GitHub repository.
- **Screenshots & CDP scripts:** Stored outside the repository in the conversation scratch directory.

---

## 6. README & Reproducibility Verification

Verified against the repository:
- Project architecture, installation, environment setup (`backend/.env.example`, `frontend/.env.example`), backend/frontend run commands, testing commands (`pytest tests -q`, `npm test`, `npm run build`), model artifacts/hashes, dataset acquisition, local academic demonstration, single-worker deployment, and multi-worker/cloud limitations are all accurately documented.
- **Minor non-blocking notes:**
  - `README.md:234` uses placeholder clone URL `https://github.com/<your-username>/NutriSense-Ai.git` (actual `origin` is `https://github.com/ANIRUDH-7600/NutrisenseAI.git`).
  - `README.md:228` prerequisites list `Python 3.10 or 3.11` while the verified test environment ran on `Python 3.13.5` (`requirements.txt` specifies `Python >= 3.10`).

---

## 7. Remaining Release Blockers

- **GitHub Release:** **None** for code/model/env safety once you choose which `backend/docs/` audit files to include and exclude `*.backup*.md` and `ablation.zip` (and optionally redact local `C:\Users\ANIRUDH` paths in QA logs).
- **Conference Submission:** Author names/affiliations/emails and official venue template still pending.
- **External Cloud Production:** Requires Redis/reverse-proxy rate limiting for multi-worker scaling, `Dockerfile`, and independent security/clinical validation.

---

## 8. Final GitHub Release Recommendation

**APPROVED FOR MANUAL GITHUB RELEASE** on branch `submission-readiness` using the two-commit plan above, keeping `*.backup*.md`, `ablation.zip`, `.env`, and NFHS-5 datasets untracked/excluded.
