"""
Screening endpoint for Scenario A Community Pre-Screening.
Thin route delegating strictly to ScreeningService and Step-16 inference pipeline.
Protected by server-side JWT authentication dependency (Phase 5).
"""

import logging
from typing import Dict, Any
from pydantic import ValidationError
from fastapi import APIRouter, HTTPException, status, Depends, Query

from src.api.schemas import (
    ChildScreeningRequest,
    ScreeningResponse,
    ErrorResponse,
    ScreeningRecord,
    ScreeningListResponse,
    ExplainabilityRequest,
    ExplainabilityResponse,
    RecommendationRequest,
    RecommendationResponse,
    WhatIfRequest,
    WhatIfResponse,
    ModelPerformanceResponse,
)
from src.api.services.screening_service import ScreeningService
from src.api.services.explainability_service import ExplainabilityService
from src.api.services.recommendation_service import RecommendationService
from src.api.services.scenario_service import ScenarioService
from src.api.services.model_evaluation_service import ModelEvaluationService
from src.api.security import get_current_user
from src.api.database import (
    save_screening_record,
    get_screening_records,
    get_screening_record_by_id,
    delete_screening_record,
)

router = APIRouter(prefix="/api/v1", tags=["Screening"])
logger = logging.getLogger("nutrisense_api")


@router.post(
    "/screen",
    response_model=ScreeningResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input logic or biological violation"},
        401: {"model": ErrorResponse, "description": "Authentication required, invalid, expired, or revoked token"},
        422: {"model": ErrorResponse, "description": "Validation error or prohibited variable supplied"},
        500: {"model": ErrorResponse, "description": "Unexpected internal error"},
        503: {"model": ErrorResponse, "description": "Model service unavailable or integrity check failure"}
    },
    summary="Evaluate Community Child Undernutrition Screening Risk",
    description=(
        "Accepts non-invasive demographic, maternal, household, and recent morbidity indicators "
        "under Scenario A (Community Pre-Screening). Evaluates risk for Stunting, Underweight, and Wasting "
        "using approved LightGBM models and pre-specified decision thresholds.\n\n"
        "Requires valid JWT Bearer authentication.\n\n"
        "**CRITICAL NOTICE**: Predictions represent statistical screening probabilities and do NOT "
        "constitute clinical diagnoses."
    )
)
async def screen_child_endpoint(
    request: ChildScreeningRequest,
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> ScreeningResponse:
    """Executes validated child undernutrition risk screening and persists record to MongoDB."""
    service = ScreeningService.get_instance()
    
    try:
        data_dict = request.model_dump()
        result = service.screen_child(data_dict)

        # Persist assessment asynchronously to MongoDB (fail-soft with user ownership)
        user_id = current_user.get("user_id")
        screening_id = await save_screening_record({
            "child_name": result.get("child_name", "Anonymous Child"),
            "inputs": data_dict,
            "predictions": result.get("predictions", {}),
            "triage": result.get("triage", {}),
            "model_version": result.get("model_version"),
            "feature_schema_version": result.get("feature_schema_version"),
            "disclaimer": result.get("disclaimer"),
        }, user_id=user_id)
        if screening_id:
            logger.info(f"Screening persisted to MongoDB with ID: {screening_id} for user: {user_id}")

        return ScreeningResponse(**result)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "INVALID_INPUT",
                "message": "Invalid screening input.",
                "details": str(e).split("; ") if isinstance(e, ValueError) else [str(e)]
            }
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "SERVICE_UNAVAILABLE",
                "message": "Model service unavailable or uninitialized.",
                "details": [str(e)]
            }
        )
    except Exception as e:
        logger.error(f"Unexpected error in screen_child_endpoint: {type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected internal server error occurred.",
                "details": []
            }
        )


@router.get(
    "/screenings",
    response_model=ScreeningListResponse,
    responses={
        200: {"model": ScreeningListResponse, "description": "List of recent screening assessments"},
        401: {"model": ErrorResponse, "description": "Authentication required, invalid, expired, or revoked token"},
        503: {"model": ErrorResponse, "description": "Database unavailable"}
    },
    summary="List Recent Screening Records",
    description="Fetches recent screening assessments persisted in MongoDB belonging to the authenticated user, ordered newest first. Requires JWT authentication."
)
async def list_screenings_endpoint(
    limit: int = Query(20, ge=1, le=100, description="Maximum number of records to return (1-100)"),
    skip: int = Query(0, ge=0, le=10000, description="Offset for pagination"),
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> ScreeningListResponse:
    """Retrieves recent screening assessments from MongoDB scoped strictly to current_user."""
    user_id = current_user.get("user_id")
    records = await get_screening_records(user_id=user_id, limit=limit, skip=skip)
    return ScreeningListResponse(total=len(records), screenings=records)


@router.get(
    "/screenings/{screening_id}",
    response_model=ScreeningRecord,
    responses={
        200: {"model": ScreeningRecord, "description": "Screening assessment details"},
        401: {"model": ErrorResponse, "description": "Authentication required, invalid, expired, or revoked token"},
        404: {"model": ErrorResponse, "description": "Screening assessment record not found"},
        503: {"model": ErrorResponse, "description": "Database unavailable"}
    },
    summary="Get Specific Screening Assessment Record",
    description="Retrieves a specific screening record by its unique screening_id, verifying user ownership. Returns 404 if record does not exist or belongs to another user (preventing ID enumeration)."
)
async def get_screening_endpoint(
    screening_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> ScreeningRecord:
    """Retrieves a single screening assessment by screening_id, enforcing ownership by current_user."""
    user_id = current_user.get("user_id")
    record = await get_screening_record_by_id(screening_id, user_id=user_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "SCREENING_NOT_FOUND",
                "message": f"Screening assessment '{screening_id}' not found.",
                "details": []
            }
        )
    return ScreeningRecord(**record)


@router.delete(
    "/screenings/{screening_id}",
    responses={
        200: {"description": "Screening assessment successfully deleted"},
        401: {"model": ErrorResponse, "description": "Authentication required, invalid, expired, or revoked token"},
        404: {"model": ErrorResponse, "description": "Screening assessment not found"},
        503: {"model": ErrorResponse, "description": "Database unavailable"}
    },
    summary="Delete a Screening Assessment Record",
    description="Deletes a screening record by its unique screening_id, enforcing user ownership. Returns 404 if record does not exist or belongs to another user."
)
async def delete_screening_endpoint(
    screening_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    """Deletes a screening assessment by screening_id scoped strictly to current_user."""
    user_id = current_user.get("user_id")
    success = await delete_screening_record(screening_id, user_id=user_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "SCREENING_NOT_FOUND",
                "message": f"Screening assessment '{screening_id}' could not be deleted (not found or database offline).",
                "details": []
            }
        )
    return {"success": True, "message": f"Screening record '{screening_id}' deleted."}


# ==============================================================================
# Phase 8: Explainable AI Dashboard, Personalized Recommendations & What-If
# ==============================================================================

@router.post(
    "/explain",
    response_model=ExplainabilityResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid screening input"},
        401: {"model": ErrorResponse, "description": "Authentication required"},
        500: {"model": ErrorResponse, "description": "Explainability computation error"}
    },
    summary="Observation-Level TreeSHAP Feature Attribution",
    description="Computes exact observation-level TreeSHAP feature attributions on locked LightGBM models for Stunting, Underweight, and Wasting."
)
async def explain_screening_endpoint(
    request: ExplainabilityRequest,
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> ExplainabilityResponse:
    """Computes exact observation-level TreeSHAP feature attributions for child screening data."""
    try:
        service = ExplainabilityService.get_instance()
        if request.target:
            result = service.explain_prediction(request.inputs, target_name=request.target)
        else:
            result = service.explain_all_targets(request.inputs)
        return ExplainabilityResponse(**result)
    except ValueError as e:
        logger.warning("Invalid input in explain endpoint: %s", e)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "INVALID_INPUT",
                "message": "Invalid input for explainability analysis.",
                "details": str(e).split("; ")
            }
        )
    except Exception as e:
        logger.error("Error in explain_screening_endpoint: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "EXPLAINABILITY_ERROR",
                "message": "Failed to calculate TreeSHAP explanations.",
                "details": []
            }
        )


@router.post(
    "/recommendations",
    response_model=RecommendationResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        401: {"model": ErrorResponse, "description": "Authentication required"},
        500: {"model": ErrorResponse, "description": "Recommendation engine error"}
    },
    summary="Personalized Pediatric Nutrition & Care Recommendations",
    description="Generates tailored dietary guidance, daily nutritional targets, and ranked priorities using ICMR-NIN & WHO evidence standards."
)
async def recommendations_endpoint(
    request: RecommendationRequest,
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> RecommendationResponse:
    """Generates personalized pediatric nutrition guidance and daily nutrient targets."""
    try:
        service = RecommendationService.get_instance()
        inputs_dict = request.inputs.model_dump()
        predictions_dict = (
            {k: v.model_dump() for k, v in request.predictions.items()}
            if request.predictions is not None
            else None
        )
        result = service.generate_recommendations(
            input_data=inputs_dict,
            predictions=predictions_dict
        )
        return RecommendationResponse(**result)
    except ValueError as e:
        logger.warning("Invalid input in recommendations endpoint: %s", e)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "INVALID_INPUT",
                "message": "Invalid input for recommendation engine.",
                "details": str(e).split("; ")
            }
        )
    except Exception as e:
        logger.error("Error in recommendations_endpoint: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "RECOMMENDATION_ERROR",
                "message": "Failed to generate nutrition recommendations.",
                "details": []
            }
        )


@router.post(
    "/what-if",
    response_model=WhatIfResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid inputs"},
        401: {"model": ErrorResponse, "description": "Authentication required"},
        500: {"model": ErrorResponse, "description": "Scenario simulation error"}
    },
    summary="What-If Scenario Counterfactual Risk Simulation",
    description="Simulates counterfactual interventions on the identical trained LightGBM models and evaluates predicted risk deltas and SHAP shifts."
)
async def what_if_simulation_endpoint(
    request: WhatIfRequest,
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> WhatIfResponse:
    """Executes counterfactual What-If risk simulation without altering original screening assessments."""
    try:
        service = ScenarioService.get_instance()
        result = service.simulate_scenario(
            original_inputs=request.original_inputs,
            scenario_inputs=request.scenario_inputs
        )
        return WhatIfResponse(**result)
    except ValueError as e:
        logger.warning("Invalid input in what-if simulation: %s", e)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "INVALID_INPUT",
                "message": "Invalid input for scenario simulation.",
                "details": str(e).split("; ")
            }
        )
    except Exception as e:
        logger.error("Error in what_if_simulation_endpoint: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "SIMULATION_ERROR",
                "message": "Failed to execute What-If scenario simulation.",
                "details": []
            }
        )


@router.get(
    "/model/performance",
    response_model=ModelPerformanceResponse,
    responses={
        500: {"model": ErrorResponse, "description": "Failed to retrieve model performance data"}
    },
    summary="Research-Grade Model Performance, Confusion Matrices & Benchmark Metrics",
    description=(
        "Returns comprehensive research evaluation metrics across all 5 model families "
        "(Logistic Regression, Random Forest, XGBoost, CatBoost, LightGBM) and both weighting conditions, "
        "including out-of-sample locked test metrics, bootstrap 95% confidence intervals, and confusion matrices."
    )
)
def get_model_performance_endpoint() -> ModelPerformanceResponse:
    """Returns research evaluation report, benchmark comparisons, and confusion matrices."""
    try:
        service = ModelEvaluationService.get_instance()
        report = service.get_full_performance_report()
        return ModelPerformanceResponse(**report)
    except Exception as e:
        logger.error("Error in get_model_performance_endpoint: %s", type(e).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "PERFORMANCE_DATA_ERROR",
                "message": "Failed to retrieve research model performance metrics.",
                "details": []
            }
        )


# ==============================================================================
# Endpoint Aliases for Backward Compatibility & General API Route Access
# ==============================================================================

compat_router = APIRouter(prefix="/api", tags=["API Aliases"])

@compat_router.post(
    "/predict",
    response_model=ScreeningResponse,
    summary="Screening Prediction (Alias to /api/v1/screen)"
)
async def predict_alias_endpoint(
    payload: Dict[str, Any],
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> ScreeningResponse:
    """Accepts either direct 30-feature screening payload or wrapped {'inputs': {...}}."""
    inputs = payload.get("inputs", payload) if isinstance(payload, dict) else payload
    if not isinstance(inputs, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Screening payload must be a JSON dictionary of child features."
        )
    try:
        child_req = ChildScreeningRequest(**inputs)
    except ValidationError as err:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=err.errors()
        )
    return await screen_child_endpoint(child_req, current_user)

compat_router.add_api_route(
    "/explain",
    explain_screening_endpoint,
    methods=["POST"],
    response_model=ExplainabilityResponse,
    summary="Explainable AI (Alias to /api/v1/explain)"
)
compat_router.add_api_route(
    "/recommendations",
    recommendations_endpoint,
    methods=["POST"],
    response_model=RecommendationResponse,
    summary="Personalized Nutrition Recommendations (Alias to /api/v1/recommendations)"
)
compat_router.add_api_route(
    "/what-if",
    what_if_simulation_endpoint,
    methods=["POST"],
    response_model=WhatIfResponse,
    summary="What-If Scenario Simulation (Alias to /api/v1/what-if)"
)
compat_router.add_api_route(
    "/model/performance",
    get_model_performance_endpoint,
    methods=["GET"],
    response_model=ModelPerformanceResponse,
    summary="Model Performance & Benchmarks (Alias to /api/v1/model/performance)"
)


