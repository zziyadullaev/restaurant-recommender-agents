"""Fallback response handler for when guardrail checks fail.

Provides a user-friendly response with suggestions when input
validation or output filtering rejects a request.
"""

from src.config import Settings


def get_fallback_response(settings: Settings, rejection_reason: str) -> dict:
    """Generate a fallback response when guardrails reject input or output.

    Args:
        settings: Application settings containing the fallback message.
        rejection_reason: Why the request was rejected (e.g., "injection_attempt").

    Returns:
        A dictionary with answer, is_fallback flag, reason, and suggestions.
    """
    return {
        "answer": settings.fallback_message,
        "is_fallback": True,
        "reason": rejection_reason,
        "suggestions": [
            "Try asking about a specific cuisine or location",
            "Ask for restaurant recommendations with your preferences",
            "Request a price comparison between restaurants",
        ],
    }
