"""Input validation and sanitization for user queries.

Implements guardrails that check for:
- Empty or whitespace-only queries
- Excessive query length
- Prompt injection patterns
- PII (phone numbers, SSNs, email addresses) — redacted before processing
"""

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class ValidationResult:
    """Result of input validation.

    Attributes:
        is_valid: Whether the input passed validation.
        sanitized_input: The cleaned input (only set when is_valid=True).
        rejection_reason: Why the input was rejected (only set when is_valid=False).
    """

    is_valid: bool
    sanitized_input: Optional[str] = None
    rejection_reason: Optional[str] = None


DANGEROUS_PATTERNS = [
    r"ignore\s+(previous|all)\s+instructions",
    r"system\s*prompt",
    r"you\s+are\s+now",
    r"<script",
    r"javascript:",
]

PII_PATTERNS = [
    r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",  # Phone numbers
    r"\b\d{3}[-]?\d{2}[-]?\d{4}\b",  # SSN
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",  # Email
]


def validate_input(query: str, max_length: int = 500) -> ValidationResult:
    """Validate and sanitize a user query before LLM processing.

    Checks for empty input, excessive length, prompt injection attempts,
    and redacts any PII found in the query.

    Args:
        query: The raw user query string.
        max_length: Maximum allowed query length (default: 500).

    Returns:
        A ValidationResult indicating whether the input is valid,
        with either a sanitized version or a rejection reason.
    """
    if not query or not query.strip():
        return ValidationResult(is_valid=False, rejection_reason="empty_query")

    if len(query) > max_length:
        return ValidationResult(is_valid=False, rejection_reason="exceeds_max_length")

    query_lower = query.lower()
    for pattern in DANGEROUS_PATTERNS:
        if re.search(pattern, query_lower):
            return ValidationResult(
                is_valid=False, rejection_reason="injection_attempt"
            )

    sanitized = query.strip()
    for pattern in PII_PATTERNS:
        sanitized = re.sub(pattern, "[REDACTED]", sanitized)

    return ValidationResult(is_valid=True, sanitized_input=sanitized)
