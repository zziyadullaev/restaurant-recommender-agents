"""Location-based restaurant search tool for the LangChain agent."""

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
def location_search(location: str, radius_km: float = 5.0) -> str:
    """Search for restaurants near a specific location within a given radius.

    Args:
        location: The location or area to search near (e.g., "Downtown", "Midtown").
        radius_km: Search radius in kilometers (default: 5.0).

    Returns:
        A formatted string listing restaurants found near the location,
        or a message indicating no results were found.
    """
    pipeline = get_pipeline()
    results = pipeline.retrieve(
        query=f"restaurants near {location}",
        k=5,
        filters={"location": location},
    )

    if not results:
        return f"No restaurants found near {location}."

    output_lines = [f"Restaurants near {location}:"]
    for doc in results:
        name = doc.metadata.get("name", "Unknown")
        cuisine = doc.metadata.get("cuisine", "Unknown")
        rating = doc.metadata.get("rating", "N/A")
        price = doc.metadata.get("price_level", 0)
        price_display = "$" * price if isinstance(price, int) and price > 0 else "N/A"
        output_lines.append(
            f"- {name} ({cuisine}) - Rating: {rating}/5, Price: {price_display}"
        )

    return "\n".join(output_lines)
