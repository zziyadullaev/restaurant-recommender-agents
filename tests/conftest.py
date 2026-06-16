"""Shared test fixtures for Restaurant Recommender tests."""

import pytest


@pytest.fixture
def sample_restaurant():
    """Provide a sample restaurant document for testing."""
    return {
        "name": "Test Restaurant",
        "cuisine": "Italian",
        "price_level": "$$",
        "location": "Downtown",
        "rating": 4.5,
        "description": "A cozy Italian restaurant with handmade pasta.",
        "reviews": ["Great food!", "Lovely atmosphere."],
        "tags": ["pasta", "wine", "romantic"],
    }
