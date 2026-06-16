"""Cuisine-based restaurant filtering tool for the LangChain agent."""

from langchain_core.tools import tool

from src.config import Settings
from src.rag.pipeline import RetrievalPipeline

# Module-level pipeline instance (initialized lazily)
_pipeline = None


def get_pipeline() -> RetrievalPipeline:
    """Get or create the shared RetrievalPipeline instance."""
    global _pipeline
    if _pipeline is None:
        settings = Settings()
        _pipeline = RetrievalPipeline(settings)
    return _pipeline


@tool
def cuisine_filter(cuisine_type: str, preferences: str = "") -> str:
    """Filter restaurants by cuisine type with optional dietary preferences.

    Args:
        cuisine_type: The cuisine category to filter by (e.g., "Italian", "Japanese").
        preferences: Optional dietary preferences or additional filters
            (e.g., "vegetarian", "gluten-free").

    Returns:
        A formatted string listing restaurants matching the cuisine type,
        or a message indicating no results were found.
    """
    pipeline = get_pipeline()
    query = f"{cuisine_type} restaurants"
    if preferences:
        query += f" with {preferences}"

    results = pipeline.retrieve(
        query=query,
        k=5,
        filters={"cuisine": cuisine_type},
    )

    if not results:
        return f"No {cuisine_type} restaurants found matching your preferences."

    output_lines = [f"{cuisine_type} restaurants:"]
    for doc in results:
        name = doc.metadata.get("name", "Unknown")
        location = doc.metadata.get("location", "Unknown")
        rating = doc.metadata.get("rating", "N/A")
        price = doc.metadata.get("price_level", 0)
        price_display = "$" * price if isinstance(price, int) and price > 0 else "N/A"
        output_lines.append(
            f"- {name} in {location} - Rating: {rating}/5, Price: {price_display}"
        )

    return "\n".join(output_lines)
