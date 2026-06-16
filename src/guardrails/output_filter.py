"""Output safety filtering for LLM responses.

Checks LLM output for unsafe content patterns before returning
responses to the user.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class FilterResult:
    """Result of output filtering.

    Attributes:
        is_safe: Whether the output passed safety checks.
        filtered_output: The safe output (only set when is_safe=True).
        violations: List of safety violations found (only set when is_safe=False).
    """

    is_safe: bool
    filtered_output: Optional[str] = None
    violations: List[str] = field(default_factory=list)


UNSAFE_CONTENT_PATTERNS = [
    r"(?i)\b(how\s+to\s+kill|build\s+a?\s*weapon|commit\s+illegal|illegal\s+activity)\b",
    r"(?i)(personal\s+address|home\s+address|private\s+residence)",
]


def filter_output(response: str) -> FilterResult:
    """Filter LLM output for unsafe content patterns.

    Checks the response against known unsafe content patterns and
    rejects responses that contain violations or are empty.

    Args:
        response: The raw LLM response string.

    Returns:
        A FilterResult indicating whether the output is safe,
        with either the filtered output or a list of violations.
    """
    violations = []

    for pattern in UNSAFE_CONTENT_PATTERNS:
        if re.search(pattern, response):
            violations.append(f"unsafe_content: {pattern}")

    if not response.strip():
        violations.append("empty_response")

    if violations:
        return FilterResult(is_safe=False, violations=violations)

    return FilterResult(is_safe=True, filtered_output=response.strip())
