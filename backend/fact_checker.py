
import asyncio

from you_search import search_claim
from you_answer import answer_claim
from you_research import research_claim

from response_formatter import (
    format_search_results,
    format_answer,
    format_research
)

from cache import (
    get_cached_result,
    save_cached_result
)


def build_fallback_citations(search_evidence):
    """
    Build fallback evidence references from Search API results
    when the Answer API does not provide explicit citations.

    These are clearly marked as Search API fallback sources.
    """

    fallback_citations = []

    for item in search_evidence:

        url = item.get("url")

        # A citation must have a URL.
        if not url:
            continue

        excerpts = (
            item.get("highlights")
            or item.get("snippets")
            or []
        )

        if not excerpts and item.get("description"):
            excerpts = [item["description"]]

        fallback_citations.append({
            "citation_number": len(fallback_citations) + 1,
            "title": item.get("title"),
            "url": url,
            "excerpts": excerpts,
            "citation_type": "search_fallback"
        })

    return fallback_citations


async def check_claim(claim: str):
    """
    Perform quick fact-checking using Search + Answer APIs.

    Preserve Answer API citations.
    If Answer API citations are empty, use Search API
    results as clearly labelled fallback evidence.
    """

    # Check cache first.
    cached = get_cached_result(claim)

    if cached:
        cached["cached"] = True
        return cached

    # Run Search and Answer simultaneously.
    search_task = asyncio.create_task(
        search_claim(claim)
    )

    answer_task = asyncio.create_task(
        answer_claim(claim)
    )

    search_result, answer_result = await asyncio.gather(
        search_task,
        answer_task,
        return_exceptions=True
    )

    search_error = None
    answer_error = None

    # Handle Search API errors.
    if isinstance(search_result, Exception):
        search_error = str(search_result)
        search_result = None

    # Handle Answer API errors.
    if isinstance(answer_result, Exception):
        answer_error = str(answer_result)
        answer_result = None

    # If both APIs fail, return an error.
    if search_result is None and answer_result is None:
        raise RuntimeError(
            "Both You.com Search and Answer APIs failed. "
            f"Search: {search_error}; Answer: {answer_error}"
        )

    # Format Search API results.
    formatted_search = format_search_results(
        search_result
    )

    # Format Answer API response.
    formatted_answer = format_answer(
        answer_result
    )

    # Preserve citations explicitly returned by Answer API.
    answer_api_citations = (
        formatted_answer.get("citations") or []
    )

    # Use Answer API citations whenever available.
    if answer_api_citations:

        final_citations = answer_api_citations
        citations_source = "answer_api"

    else:
        # Fall back to Search API evidence.
        final_citations = build_fallback_citations(
            formatted_search
        )

        citations_source = (
            "search_fallback"
            if final_citations
            else "none"
        )

    # Add citation information to quick_check.
    formatted_answer["answer_api_citations"] = (
        answer_api_citations
    )

    formatted_answer["citations"] = final_citations

    formatted_answer["citations_source"] = (
        citations_source
    )

    # Build final response.
    result = {
        "claim": claim,

        "quick_check": formatted_answer,

        "search_evidence": formatted_search,

        "research": None,

        "research_triggered": False,

        "status": "pending_verdict",

        "errors": {
            "search": search_error,
            "answer": answer_error
        },

        "cached": False
    }

    # Save result in cache.
    save_cached_result(claim, result)

    return result


async def research_only(claim: str, research_effort: str = "lite"):
    """Run only Research; pipeline already performed Search + Answer."""
    research_data = await research_claim(claim, research_effort)
    return {
        "claim": claim,
        "research": format_research(research_data),
        "research_triggered": True,
    }


async def deep_check_claim(claim: str, research_effort: str = "lite"):
    """Existing manual REST endpoint: quick fact-check and then research."""
    result = await check_claim(claim)
    result.update(await research_only(claim, research_effort))
    return result
