"""Review summary tool — summarizes customer reviews for a specific restaurant."""

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool

from src.config import Settings
from src.rag.pipeline import RetrievalPipeline

_pipeline = None
_llm = None


def get_pipeline() -> RetrievalPipeline:
    """Lazily initialize and return the shared RetrievalPipeline instance."""
    global _pipeline
    if _pipeline is None:
        settings = Settings()
        _pipeline = RetrievalPipeline(settings)
    return _pipeline


def get_llm() -> ChatAnthropic:
    """Lazily initialize and return the shared ChatAnthropic instance."""
    global _llm
    if _llm is None:
        settings = Settings()
        _llm = ChatAnthropic(
            model=settings.anthropic_model,
            temperature=0.3,
            anthropic_api_key=settings.anthropic_api_key,
        )
    return _llm


@tool
def review_summary(restaurant_name: str) -> str:
    """Summarize customer reviews for a specific restaurant."""
    pipeline = get_pipeline()
    results = pipeline.retrieve(
        query=f"reviews for {restaurant_name}",
        k=3,
        filters={"name": restaurant_name},
    )

    if not results:
        return f"No reviews found for {restaurant_name}."

    # Collect review text from retrieved documents
    reviews_text = "\n".join(doc.page_content for doc in results)

    # Use Claude to produce a concise summary
    llm = get_llm()
    prompt = (
        f"Summarize the following restaurant reviews for {restaurant_name} "
        f"in 2-3 concise sentences highlighting key themes:\n\n{reviews_text}"
    )
    response = llm.invoke(prompt)
    return response.content
