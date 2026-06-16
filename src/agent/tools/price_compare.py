"""Price comparison tool for comparing price levels across restaurants."""

from langchain_core.tools import tool

from src.config import Settings
from src.rag.pipeline import RetrievalPipeline

_pipeline = None


def get_pipeline() -> RetrievalPipeline:
    """Get or create the shared retrieval pipeline instance."""
    global _pipeline
    if _pipeline is None:
        settings = Settings()
        _pipeline = RetrievalPipeline(settings)
    return _pipeline


@tool
def price_compare(restaurant_names: str) -> str:
    """Compare prices across multiple restaurants and return a ranked comparison.

    Args:
        restaurant_names: Comma-separated list of restaurant names to compare.
    """
    pipeline = get_pipeline()
    names = [name.strip() for name in restaurant_names.split(",")]

    price_info = []
    for name in names:
        results = pipeline.retrieve(
            query=f"price for {name}",
            k=1,
            filters={"name": name},
        )
        if results:
            price_level = results[0].metadata.get("price_level", "Unknown")
            rating = results[0].metadata.get("rating", "N/A")
            price_info.append((name, price_level, rating))
        else:
            price_info.append((name, None, None))

    # Sort by price level (lowest/cheapest first)
    price_info.sort(key=lambda x: x[1] if x[1] is not None else 99)

    output_lines = ["Price comparison (cheapest to most expensive):"]
    for name, price, rating in price_info:
        if price is not None:
            output_lines.append(
                f"- {name}: {'$' * price} (Level {price}/4) - Rating: {rating}/5"
            )
        else:
            output_lines.append(f"- {name}: Price information not available")

    return "\n".join(output_lines)
