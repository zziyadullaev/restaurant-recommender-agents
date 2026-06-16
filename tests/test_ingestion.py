"""Tests for the document ingestion module."""

import json
import os
import tempfile
from unittest.mock import patch, MagicMock

import pytest

from src.rag.ingestion import load_restaurants


@pytest.fixture
def sample_restaurants_json(tmp_path):
    """Create a temporary restaurants JSON file for testing."""
    restaurants = [
        {
            "id": "rest-001",
            "name": "Test Italian",
            "cuisine": "Italian",
            "price_level": 3,
            "rating": 4.5,
            "location": "Downtown",
            "address": "123 Main St",
            "description": "A lovely Italian restaurant.",
            "reviews": ["Great pasta!", "Wonderful ambiance."],
            "tags": ["pasta", "romantic"],
            "latitude": 40.7128,
            "longitude": -74.006,
        },
        {
            "id": "rest-002",
            "name": "Test Sushi",
            "cuisine": "Japanese",
            "price_level": 4,
            "rating": 4.9,
            "location": "Midtown",
            "address": "456 East Ave",
            "description": "Premium omakase experience.",
            "reviews": ["Best sushi ever!", "Worth the price."],
            "tags": ["sushi", "fine-dining"],
            "latitude": 40.7549,
            "longitude": -73.9724,
        },
    ]
    json_file = tmp_path / "restaurants.json"
    json_file.write_text(json.dumps(restaurants), encoding="utf-8")
    return str(json_file)


class TestLoadRestaurants:
    """Tests for the load_restaurants function."""

    def test_returns_correct_number_of_documents(self, sample_restaurants_json):
        """Each restaurant entry produces one Document."""
        documents = load_restaurants(sample_restaurants_json)
        assert len(documents) == 2

    def test_document_page_content_includes_name(self, sample_restaurants_json):
        """Document page_content includes the restaurant name."""
        documents = load_restaurants(sample_restaurants_json)
        assert "Test Italian" in documents[0].page_content

    def test_document_page_content_includes_cuisine(self, sample_restaurants_json):
        """Document page_content includes the cuisine type."""
        documents = load_restaurants(sample_restaurants_json)
        assert "Italian" in documents[0].page_content

    def test_document_page_content_includes_description(self, sample_restaurants_json):
        """Document page_content includes the restaurant description."""
        documents = load_restaurants(sample_restaurants_json)
        assert "A lovely Italian restaurant." in documents[0].page_content

    def test_document_page_content_includes_reviews(self, sample_restaurants_json):
        """Document page_content includes customer reviews."""
        documents = load_restaurants(sample_restaurants_json)
        assert "Great pasta!" in documents[0].page_content
        assert "Wonderful ambiance." in documents[0].page_content

    def test_document_page_content_includes_location(self, sample_restaurants_json):
        """Document page_content includes location information."""
        documents = load_restaurants(sample_restaurants_json)
        assert "Downtown" in documents[0].page_content

    def test_metadata_contains_required_fields(self, sample_restaurants_json):
        """Document metadata includes all required fields."""
        documents = load_restaurants(sample_restaurants_json)
        metadata = documents[0].metadata
        assert metadata["id"] == "rest-001"
        assert metadata["name"] == "Test Italian"
        assert metadata["cuisine"] == "Italian"
        assert metadata["price_level"] == 3
        assert metadata["location"] == "Downtown"
        assert metadata["rating"] == 4.5
        assert metadata["latitude"] == 40.7128
        assert metadata["longitude"] == -74.006

    def test_metadata_tags_are_comma_separated_string(self, sample_restaurants_json):
        """Tags in metadata are stored as a comma-separated string."""
        documents = load_restaurants(sample_restaurants_json)
        assert documents[0].metadata["tags"] == "pasta, romantic"

    def test_loads_actual_restaurant_data(self):
        """Verify load_restaurants works with the actual data file."""
        project_root = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )
        json_path = os.path.join(project_root, "data", "restaurants.json")
        documents = load_restaurants(json_path)
        assert len(documents) == 25
        # All documents have non-empty content
        for doc in documents:
            assert len(doc.page_content) > 0
            assert "cuisine" in doc.metadata
            assert "price_level" in doc.metadata
            assert "rating" in doc.metadata
