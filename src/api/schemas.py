"""Pydantic request/response schemas for the Restaurant Recommender API."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class CuisineType(str, Enum):
    """Supported cuisine types for filtering."""

    ITALIAN = "italian"
    JAPANESE = "japanese"
    MEXICAN = "mexican"
    INDIAN = "indian"
    CHINESE = "chinese"
    FRENCH = "french"
    THAI = "thai"
    AMERICAN = "american"
    OTHER = "other"


class RecommendationRequest(BaseModel):
    """Request schema for restaurant recommendation endpoint."""

    query: str = Field(
        ..., min_length=1, max_length=500, description="Natural language restaurant query"
    )
    location: Optional[str] = Field(None, description="Location preference")
    cuisine: Optional[CuisineType] = Field(None, description="Cuisine type filter")
    max_price: Optional[int] = Field(None, ge=1, le=4, description="Max price level (1-4)")
    max_results: int = Field(default=5, ge=1, le=20)


class Restaurant(BaseModel):
    """Schema for a single restaurant in the response."""

    name: str
    cuisine: str
    price_level: int = Field(ge=1, le=4)
    rating: float = Field(ge=0.0, le=5.0)
    location: str
    summary: str


class RecommendationResponse(BaseModel):
    """Response schema for restaurant recommendation endpoint."""

    query: str
    recommendations: list[Restaurant]
    reasoning: str
    reasoning_steps: list[dict] = Field(default_factory=list)
    is_fallback: bool = False


class ErrorResponse(BaseModel):
    """Error response schema."""

    error: str
    detail: Optional[str] = None
    suggestions: list[str] = Field(default_factory=list)
