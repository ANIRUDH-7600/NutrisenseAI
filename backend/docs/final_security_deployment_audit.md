# NutriSense AI — Phase 7: Final Backend, Security, and Deployment Audit

**Date:** 2026-12-12  
**Active Model:** `nutrisense-scenario-a-v1.0.0` (`scenario-a-30-v1`, thresholds: Stunting `0.36`, Underweight `0.30`, Wasting `0.17`)  
**Audit Scope:** Code-level security review, full backend regression suite, deployment configuration inspection, documentation alignment, and Git hygiene review. *(Note: No independent third-party penetration test was performed.)*

---

## 1. Security Audit Findings

### Controls Verified in Code
| Control Area | Implementation & Evidence | Status |
|---|---|---|
| **Registration & Role Enforcement** | `backend/src/api/routes/auth.py` (`register_user_endpoint`) normalizes email, checks duplicates (`409 Conflict`), and enforces `role: DEFAULT_USER_ROLE` (`"health_worker"`). Client-supplied roles are rejected/ignored by `UserRegisterRequest`. | **Verified** |
| **Password Hashing** | `backend/src/api/security.py` (`hash_password`, `verify_password`) uses `bcrypt` with `BCRYPT_ROUNDS` (default `12`) and constant-time `bcrypt.checkpw`. | **Verified** |
| **JWT Authentication & Revocation** | `backend/src/api/security.py` (`create_access_token`, `decode_access_token`, `get_current_user`) uses `HS256` (`PyJWT`), requires `sub`, `exp`, `iat`, `jti`, and checks MongoDB `revoked_tokens` (TTL-indexed on `expires_at`). Startup fails closed if `JWT_SECRET` is empty or left at the `.env.example` placeholder (`config.py:59-61`). | **Verified** |
| **Authorization & User Isolation** | `backend/src/api/routes/screening.py` enforces `Depends(get_current_user)` on `/screen`, `/screenings`, `/screenings/{id}`, `/explain`, `/recommendations`, `/what-if`, and `/api/predict`. `GET`/`DELETE /screenings/{id}` scope queries by `user_id` and return `404` for non-owned records to prevent IDOR/BOLA and ID enumeration. | **Verified** |
| **Pydantic Validation & Leakage Prevention** | `backend/src/api/schemas.py` (`ChildScreeningRequest`, `RecommendationRequest`) sets `ConfigDict(extra="forbid")` and rejects `PROHIBITED_VARS` (direct anthropometry, survey IDs, and 4 excluded sensitive attributes). | **Verified** |
| **Rate Limiting & Proxy Handling** | `backend/src/api/rate_limiter.py` enforces per-IP sliding-window limits (`LOGIN_RATE_LIMIT=60`, `REGISTER_RATE_LIMIT=60` per `60s`) and validates `TRUSTED_PROXY_IPS` CIDRs before reading `X-Forwarded-For`. | **Verified (Single-Worker)** |
| **CORS & Security Headers** | `backend/src/api/main.py` sets explicit `ALLOWED_ORIGINS` (never wildcard; empty if unset outside `development`) and injects `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `X-XSS-Protection`, `Referrer-Policy`, `Permissions-Policy`, `Content-Security-Policy: default-src 'self'`, and `Strict-Transport-Security`. | **Verified** |
| **Model Artifact Integrity** | `backend/src/api/services/screening_service.py` (`initialize`) verifies SHA-256 hashes of all three LightGBM artifacts at startup; `/api/v1/health/model` returns `503` on failure. | **Verified** |
| **Privacy-Preserving Logging** | `operational_logging_middleware` (`main.py:117-138`) logs only `req_id`, `method`, `path`, `status`, and `duration_ms` (no request bodies or predictions). | **Verified** |

### Security Findings & Recommendations
| ID | Severity | Location | Finding | Recommendation |
|---|---|---|---|---|
| **SEC-1** | **MEDIUM** | `backend/src/api/database.py:67` | `init_db()` logs `target_uri` verbatim on connection success (`via {target_uri}`). If `MONGODB_URI` contains embedded credentials (e.g., MongoDB Atlas `mongodb+srv://user:pass@cluster...`), credentials would appear in startup logs. | Mask credentials (log only host/cluster after `@` or omit `target_uri`) before cloud deployment. |
| **SEC-2** | **LOW** | `backend/src/api/database.py:130,142,148` & `screening.py:373` | Unauthenticated `GET /api/v1/health/database` returns `uri` host/port and raw exception `str(e)` on error; `GET /api/v1/model/performance` returns `[str(e)]` in 500 `details`. | Omit `uri` and raw exception strings in public health/error payloads in production. |
| **SEC-3** | **LOW** | `backend/src/api/rate_limiter.py:35` | `_request_history` is an in-memory Python dictionary; limits are per-process and reset on restart. | Use a shared store (e.g., Redis) if deploying with multiple Uvicorn/Gunicorn workers. |
| **SEC-4** | **INFO** | `backend/src/api/main.py:98` & `schemas.py:373,450` | CORS `allow_headers=["*"]` is broader than needed; `ExplainabilityRequest` and `WhatIfRequest` use `extra="ignore"` on raw `Dict[str, Any]` (validated downstream by services). | Restrict CORS `allow_headers` to `["Authorization", "Content-Type"]` in production. |

---

## 2. Backend & Frontend Regression Results

- **Full Backend Test Suite:**
  - Command: `backend\venv\Scripts\python.exe -m pytest tests -v --tb=short`
  - Result: **464 passed, 0 failed, 54 warnings** in `51.95s`.
  - Coverage verified across: authentication (`test_security_phase1.py`, `test_register_phase2.py`, `test_login_phase3.py`, `test_logout_phase4.py`), route protection & ownership (`test_route_protection_phase5.py`, `test_ownership_phase6.py`), security hardening & proxy rate limiting (`test_security_hardening_phase7.py`, `test_rate_limiter_proxy.py`), API & database (`test_api.py`, `test_database.py`, `test_model_performance_api.py`), inference, data curation, splits, targets, baseline/SHAP/threshold validation, and deep research (`test_deep_research.py`, `test_features_8.py`, `test_model_improvement.py`).
- **Frontend Unit Tests & Build (verified in Phase 6, no code changes since):**
  - `npm test -- --run`: **16 / 16 passed**.
  - `npm run build`: **Succeeded** (`vite build`).

---

## 3. Deployment Readiness

| Item | Status | Notes |
|---|---|---|
| **Environment Templates** | **PASS** | `.env.example`, `backend/.env.example`, and `frontend/.env.example` contain placeholders only. Real `backend/.env` is excluded by `.gitignore`. |
| **Startup & Health Probes** | **PASS** | `lifespan` verifies models + MongoDB; `/health`, `/api/v1/health/database`, `/api/v1/health/model`, and `/api/v1/metadata` are operational. |
| **Model & Data Isolation** | **PASS** | Active `nutrisense-scenario-a-v1.0.0` artifacts and `models/model_registry.json` are intact; raw NFHS-5 microdata (`IAKR7EDT/`, `*.dta`) is excluded by `.gitignore` and not required at runtime. |
| **Dependencies** | **PASS** | `backend/requirements.txt` and `frontend/package.json` match the verified runtime (`Python 3.13.5`, `FastAPI`, `Motor`, `LightGBM`, `scikit-learn==1.6.1`, `React 18`, `Vite 6`). |
| **Containerization** | **NOT PRESENT** | No `Dockerfile` or `docker-compose.yml` exists in the repository (deployment is currently native Python + Node.js + MongoDB). |

---

## 4. Documentation Status

Updated root [README.md](file:///d:/finalyearproj/Nutrisense-Ai/README.md) so documented commands and metrics match the verified repository:
- Updated backend test command and count to `python -m pytest tests -q` (**464 tests**).
- Added `npm run build` alongside `npm test` (16 unit tests).
- Updated environment copy command to `cp backend/.env.example backend/.env`.
- Aligned predictor terminology (`30 predictors excluding current child anthropometric measurements`) and threshold/test terminology (`Validation Threshold (τ)`, `held-out test partition`) with the audited manuscript.

---

## 5. Git Hygiene & Recommended Commit Structure

Current `git status --short` items fall into four categories (no files were deleted):

1. **Application & Metadata Fixes (Commit 1 — `fix: frontend UI clipping, evaluation metadata, and README alignment`):**
   - `frontend/src/pages/ResultsPage.jsx`
   - `frontend/src/components/ExplainableDashboard.jsx`
   - `frontend/src/index.css`
   - `frontend/src/pages/HomePage.jsx`
   - `backend/src/api/services/model_evaluation_service.py`
   - `README.md`
   - `backend/REPRODUCIBILITY.md`
2. **Research Manuscript & Audit Reports (Commit 2 — `docs: add research paper draft, provenance, and QA audit reports`):**
   - `backend/docs/research_paper_draft.md`
   - `backend/docs/research_paper_audit_report.md`
   - `backend/docs/research_paper_final_audit.md`
   - `backend/docs/research_paper_correction_log.md`
   - `backend/docs/model_provenance_audit.md`
   - `backend/docs/model_version_reconciliation.md`
   - `backend/docs/reproducibility_issues.md`
   - `backend/docs/phase2_correction_report.md`
   - `backend/docs/conference_submission_readiness.md`
   - `backend/docs/manual_ui_verification_checklist.md`
   - `backend/docs/manual_ui_verification_report.md`
   - `backend/docs/frontend_visual_regression_report.md`
   - `backend/docs/live_chrome_verification_report.md`
   - `backend/docs/final_ui_defect_correction_report.md`
   - `backend/docs/final_security_deployment_audit.md`
3. **Backup & Archive Artifacts (Exclude from submission commits / remove only with user approval):**
   - `backend/docs/research_paper_audit_report.20261211_2105.backup.md`
   - `backend/docs/research_paper_draft.20261211_2059.backup.md`
   - `backend/docs/research_paper_draft.20261211_2105.backup.md`
   - `backend/docs/research_paper_draft.20261212_1708.backup.md`
   - `backend/docs/research_paper_draft.backup.md`
   - `backend/docs/research_paper_draft.pass1_backup.md`
   - `backend/research/ablation.zip`
4. **Temporary Browser Automation & Screenshots:**
   - Stored in the conversation scratch directory outside the Git repository (`0` untracked test scripts or PNGs in the workspace).

---

## 6. Overall Readiness Conclusion

- **Final Academic Demonstration:** **READY.** All **464** backend tests and **16** frontend unit tests pass, the Vite production build succeeds, isolated Chrome QA verified all core flows and responsive layouts with zero console/network errors, and the active `nutrisense-scenario-a-v1.0.0` model and thresholds (`0.36`, `0.30`, `0.17`) are intact.
- **External Cloud / Multi-Worker Production Deployment:** **CONDITIONALLY READY.** Before deploying to a shared cloud environment with MongoDB Atlas or multiple workers, address **SEC-1** (mask `target_uri` credentials in `database.py:67`), add containerization (`Dockerfile`), and move rate limiting to Redis if scaling beyond one worker.
