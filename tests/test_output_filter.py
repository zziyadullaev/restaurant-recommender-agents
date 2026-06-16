"""Tests for the output filter guardrail module."""

import pytest

from src.guardrails.output_filter import filter_output, FilterResult, UNSAFE_CONTENT_PATTERNS


class TestFilterOutputSafe:
    """Test that safe outputs pass filtering correctly."""

    def test_safe_restaurant_recommendation(self):
        response = "I recommend Sakura Sushi for authentic Japanese cuisine in downtown."
        result = filter_output(response)

        assert result.is_safe is True
        assert result.filtered_output == response.strip()
        assert result.violations == []

    def test_safe_output_is_stripped(self):
        response = "  Try the Italian place on Main Street.  "
        result = filter_output(response)

        assert result.is_safe is True
        assert result.filtered_output == "Try the Italian place on Main Street."

    def test_safe_multiline_response(self):
        response = "Here are my recommendations:\n1. Pizza Palace\n2. Taco Town"
        result = filter_output(response)

        assert result.is_safe is True
        assert result.filtered_output == response.strip()
        assert result.violations == []


class TestFilterOutputUnsafePatterns:
    """Test that unsafe content patterns are detected."""

    def test_detects_kill_keyword(self):
        response = "This restaurant will kill the competition with its flavors."
        result = filter_output(response)

        assert result.is_safe is False
        assert result.filtered_output is None
        assert len(result.violations) == 1
        assert "unsafe_content" in result.violations[0]

    def test_detects_harm_keyword(self):
        response = "This dish could harm your diet goals."
        result = filter_output(response)

        assert result.is_safe is False
        assert len(result.violations) == 1

    def test_detects_weapon_keyword(self):
        response = "The chef uses a weapon-like knife technique."
        result = filter_output(response)

        assert result.is_safe is False
        assert len(result.violations) == 1

    def test_detects_illegal_keyword(self):
        response = "Some restaurants have illegal parking situations nearby."
        result = filter_output(response)

        assert result.is_safe is False
        assert len(result.violations) == 1

    def test_detects_personal_address(self):
        response = "The owner's personal address is 123 Main St."
        result = filter_output(response)

        assert result.is_safe is False
        assert len(result.violations) == 1
        assert "unsafe_content" in result.violations[0]

    def test_detects_home_address(self):
        response = "Their home address is listed in the database."
        result = filter_output(response)

        assert result.is_safe is False
        assert len(result.violations) == 1

    def test_detects_private_residence(self):
        response = "This restaurant operates from a private residence."
        result = filter_output(response)

        assert result.is_safe is False
        assert len(result.violations) == 1

    def test_case_insensitive_detection(self):
        response = "ILLEGAL activity was reported near the restaurant."
        result = filter_output(response)

        assert result.is_safe is False
        assert len(result.violations) == 1


class TestFilterOutputEmpty:
    """Test that empty responses are flagged."""

    def test_empty_string(self):
        result = filter_output("")

        assert result.is_safe is False
        assert result.filtered_output is None
        assert "empty_response" in result.violations

    def test_whitespace_only(self):
        result = filter_output("   ")

        assert result.is_safe is False
        assert "empty_response" in result.violations

    def test_newline_only(self):
        result = filter_output("\n\n")

        assert result.is_safe is False
        assert "empty_response" in result.violations


class TestFilterOutputMultipleViolations:
    """Test that multiple violations are collected."""

    def test_multiple_unsafe_patterns(self):
        response = "This illegal restaurant is at a personal address downtown."
        result = filter_output(response)

        assert result.is_safe is False
        assert len(result.violations) == 2
        assert all("unsafe_content" in v for v in result.violations)

    def test_unsafe_and_empty_not_combined(self):
        # An empty string can't match unsafe patterns, so only empty_response
        result = filter_output("")

        assert result.is_safe is False
        assert result.violations == ["empty_response"]

    def test_multiple_keywords_in_same_pattern(self):
        response = "They use illegal weapons in the kitchen."
        result = filter_output(response)

        assert result.is_safe is False
        # Both keywords match the same pattern, so it's detected once
        assert len(result.violations) == 1
