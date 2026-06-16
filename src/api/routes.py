"""FastAPI route definitions for the Restaurant Recommender API."""

from fastapi import APIRouter, Depends

from src.api.dependencies import get_agent, get_settings
from src.api.schemas import RecommendationRequest, RecommendationResponse, ErrorResponse
from src.agent.react_agent import RestaurantAgent
from src.config import Settings
from src.guardrails.input_validator import validate_input
from src.guardrails.output_filter import filter_output
from src.guardrails.fallback import get_fallback_response

router = APIRouter(prefix="/api/v1", tags=["recommendations"])


@router.post(
    "/recommend",
    response_model=RecommendationResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
async def get_recommendations(
    request: RecommendationRequest,
    agent: RestaurantAgent = Depends(get_agent),
    settings: Settings = Depends(get_settings),
) -> RecommendationResponse:
    """Get restaurant recommendations based on a natural language query.

    Runs the query through input guardrails, the ReAct agent, and output
    guardrails before returning structured recommendations.
    """
    # Input guardrail
    validation = validate_input(request.query, settings.max_query_length)
    if not validation.is_valid:
        fallback = get_fallback_response(settings, validation.rejection_reason)
        return RecommendationResponse(
            query=request.query,
            recommendations=[],
            reasoning=fallback["answer"],
            is_fallback=True,
        )

    # Agent execution
    result = agent.invoke(validation.sanitized_input)

    # Output guardrail
    filter_result = filter_output(result["answer"])
    if not filter_result.is_safe:
        fallback = get_fallback_response(settings, "unsafe_output")
        return RecommendationResponse(
            query=request.query,
            recommendations=[],
            reasoning=fallback["answer"],
            is_fallback=True,
        )

    return RecommendationResponse(
        query=request.query,
        recommendations=result.get("recommendations", []),
        reasoning=filter_result.filtered_output,
        reasoning_steps=result.get("reasoning_steps", []),
    )
