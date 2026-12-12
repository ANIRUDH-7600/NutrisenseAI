# NutriSense AI — Phase 9: Final Project Release Report

**Date:** 2026-12-12  
**Active Model:** `nutrisense-scenario-a-v1.0.0` (`scenario-a-30-v1`, unweighted LightGBM)  
**Operating Thresholds:** Stunting `0.36`, Underweight `0.30`, Wasting `0.17`  
**Disclaimer:** NutriSense AI is a community pre-screening and prioritization support tool, not a clinical diagnostic system.

---

## 1. Final Architecture

- **Frontend:** React 18 + Vite 6 (`frontend/`), communicating over JSON REST with `Authorization: Bearer` and `Content-Type: application/json`.
- **Backend API:** FastAPI (`backend/src/api/`) with lifespan-initialized model verification, Pydantic v2 `extra="forbid"` / `PROHIBITED_VARS` validation, CORS (`allow_headers=["Authorization", "Content-Type"]`), defensive HTTP security headers, and body-free operational logging.
- **ML Inference & Explainability:** Scikit-Learn `1.6.1` + LightGBM (`nutrisense-scenario-a-v1.0.0`, 30 Scenario-A predictors excluding current child anthropometry, 77 transformed model-matrix columns), TreeSHAP observation-level attributions, counterfactual What-If simulator (non-overwriting), and ICMR-NIN/WHO-aligned nutrition recommendation engine.
- **Persistence:** MongoDB (`Motor` async driver) with fail-soft screening behavior and collections `users`, `screenings` (user-isolated), and `revoked_tokens` (TTL-indexed `jti` revocation).

---

## 2. Features Verified

| Feature / Flow | Backend Tests | Frontend / Chrome QA |
|---|---|---|
| Registration (`health_worker` enforced, elevated role rejected), Login, Logout (`jti` revocation) | Verified (`test_register_phase2.py`, `test_login_phase3.py`, `test_logout_phase4.py`, `test_security_phase1.py`) | Verified in isolated Chrome (`register_modal_desktop.png`, `201`/`200` API responses) |
| Protected Routes & User Ownership Isolation (IDOR/BOLA prevention) | Verified (`test_route_protection_phase5.py`, `test_ownership_phase6.py`) | Verified (`records_desktop.png`, list/view/delete scoped to owner) |
| Tri-Target Child Screening (`POST /api/v1/screen`, 30 features, non-diagnostic) | Verified (`test_api.py`, `test_inference_pipeline.py`) | Verified desktop & mobile (`phase6_results_desktop.png`, `phase6_results_mobile.png`) |
| TreeSHAP Explainability (`POST /api/v1/explain`) | Verified (`test_features_8.py`, `test_shap_analysis_v2.py`) | Verified desktop & mobile (`phase6_explain_desktop.png`, `phase6_explain_mobile.png`) |
| Personalized Nutrition Plan (`POST /api/v1/recommendations`) | Verified (`test_features_8.py`) | Verified desktop & mobile (`phase6_nutrition_desktop.png`, `phase6_nutrition_mobile.png`) |
| What-If Scenario Simulator (`POST /api/v1/what-if`, original record unchanged) | Verified (`test_features_8.py`, `frontend.test.js`) | Verified desktop & mobile (`whatif_desktop.png`, `phase6_whatif_mobile.png`) |
| Model Integrity, Registry & Security Hardening | Verified (`test_model_registry_v2.py`, `test_security_hardening_phase7.py`, `test_security_hardening_phase8.py`) | Verified (`system_desktop.png`, `/api/v1/metadata`, `0` console/network errors) |

---

## 3. Final Regression Test Results (Executed After Final Edits)

- **Complete Backend Suite:** `backend\venv\Scripts\python.exe -m pytest tests -v --tb=short` → **468 passed, 0 failed, 54 warnings** in `51.83s`.
- **Frontend Unit Tests:** `cd frontend && npm test -- --run` → **16 / 16 passed** (`TEST_EXIT=0`).
- **Frontend Production Build:** `cd frontend && npm run build` → **Succeeded** (`BUILD_EXIT=0`).

---

## 4. Model Identity & Reproducibility

- **Registry:** `backend/models/model_registry.json` (`nutrisense-scenario-a-v1.0.0`, `scenario-a-30-v1`).
- **SHA-256 Hashes (Unchanged):**
  - Stunting: `09aa09beb3d79d9b336afe585714ec05c7ae6618e1a0db197858129f9dc95191`
  - Underweight: `282e4fb0f2b294fb3bd2e1ea2f0f9c3d8a0b87f386475afc31c9800d78506159`
  - Wasting: `a68b5dc29cb98f2806458acefaf934aa44e57f9e8e81038dcd2fce5900287bb2`
- **Dataset & Split:** NFHS-5 (2019–21) KR file (`221,263` eligible children across `164,339` households; 70/15/15 household-grouped split, seed 42; 0 household overlap). Raw microdata (`IAKR7EDT/IAKR7EFL.DTA`) and processed `.parquet` files are excluded by `.gitignore`.
- **Documentation:** `README.md` and `backend/REPRODUCIBILITY.md` document model version, registry, schema, thresholds, hashes, dataset provenance, splits, training/evaluation scripts, deployment modes, and non-diagnostic disclaimers.

---

## 5. Security Controls & Known Limitations

- **Controls:** `bcrypt` (12 rounds), `HS256` JWT with `jti` revocation in MongoDB, fail-closed `JWT_SECRET`, user-scoped screening isolation, Pydantic `extra="forbid"` + `PROHIBITED_VARS`, proxy-aware rate limiting (`TRUSTED_PROXY_IPS`), narrowed CORS headers (`Authorization`, `Content-Type`), security headers, credential-free DB logs (`SEC-1` fixed), sanitized health/error responses (`SEC-2` fixed), and SHA-256 model integrity checks.
- **Known Limitations:**
  1. In-memory rate limiter (`rate_limiter.py`) is single-process only; multi-worker deployments require Redis or reverse-proxy rate limiting.
  2. No `Dockerfile` or `docker-compose.yml` is packaged in the repository.
  3. No independent third-party penetration test or prospective clinical field trial has been conducted.
  4. Manuscript (`backend/docs/research_paper_draft.md`) still has placeholder author names/affiliations/emails and awaits the official target conference template.

---

## 6. Git Hygiene & Recommended Commit Plan (Not Committed)

`git check-ignore -v` confirmed `backend/.env`, `backend/IAKR7EDT/IAKR7EFL.DTA`, and `backend/data/processed/split_train.parquet` are ignored and untracked. No secrets or personal data were found in tracked/untracked candidate files.

### File Classification & Human Review
1. **Commit 1 — Application, Security & Documentation Fixes:**
   - `backend/src/api/database.py`, `backend/src/api/main.py`, `backend/src/api/rate_limiter.py`, `backend/src/api/routes/screening.py`, `backend/src/api/services/model_evaluation_service.py`
   - `backend/tests/test_security_hardening_phase8.py`
   - `frontend/src/components/ExplainableDashboard.jsx`, `frontend/src/index.css`, `frontend/src/pages/HomePage.jsx`, `frontend/src/pages/ResultsPage.jsx`
   - `README.md`, `backend/REPRODUCIBILITY.md`
2. **Commit 2 — Research Manuscript & Audit Reports:**
   - `backend/docs/research_paper_draft.md`, `backend/docs/research_paper_audit_report.md`, `backend/docs/research_paper_final_audit.md`, `backend/docs/research_paper_correction_log.md`, `backend/docs/model_provenance_audit.md`, `backend/docs/model_version_reconciliation.md`, `backend/docs/reproducibility_issues.md`, `backend/docs/phase2_correction_report.md`, `backend/docs/conference_submission_readiness.md`, `backend/docs/manual_ui_verification_checklist.md`, `backend/docs/manual_ui_verification_report.md`, `backend/docs/frontend_visual_regression_report.md`, `backend/docs/live_chrome_verification_report.md`, `backend/docs/final_ui_defect_correction_report.md`, `backend/docs/final_security_deployment_audit.md`, `backend/docs/phase8_security_hardening_report.md`, `backend/docs/final_project_release_report.md`
3. **Human Review Required Before Staging (Exclude from Public GitHub Release Unless Wanted):**
   - `backend/docs/*.backup*.md` (5 timestamped/pass1 backup files)
   - `backend/docs/research_paper_draft.pass1_backup.md`
   - `backend/research/ablation.zip`
4. **Screenshots & Temporary Automation Scripts:**
   - Stored in `<appDataDir>\brain\<conversation-id>\scratch\` outside the Git repository (`0` stray artifacts in the workspace).

---

## 7. Final Readiness Assessment

| Category | Status | Basis |
|---|---|---|
| **1. Academic Project Demonstration** | **READY** | 468/468 backend tests pass, 16/16 frontend tests pass, `vite build` succeeds, live Chrome QA passed on desktop & mobile, `v1.0.0` model intact. |
| **2. GitHub Release** | **READY (after commit hygiene)** | `.gitignore` verified for `.env` and NFHS-5 microdata, `README.md` and `REPRODUCIBILITY.md` verified; user should stage Commits 1–2 and decide whether to exclude `*.backup*.md` and `ablation.zip`. |
| **3. Conference Submission** | **PENDING AUTHOR & VENUE DETAILS** | Scientific audit complete, but final author names/affiliations/emails and official target conference template (`.tex`/`.docx`) are still required. |
| **4. External Production Deployment** | **NOT READY / CONDITIONAL** | Requires Redis/reverse-proxy rate limiting for multi-worker scaling, containerization (`Dockerfile`), and independent security/clinical validation if used outside academic research. |
