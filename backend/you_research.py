
import httpx

from config import (
    RESEARCH_URL,
    get_headers
)


async def research_claim(
    claim: str,
    research_effort: str = "lite"
):
    """
    Perform deeper multi-source research.

    Supported efforts:
    lite, standard, deep, exhaustive
    """

    allowed_efforts = {
        "lite",
        "standard",
        "deep",
        "exhaustive"
    }

    if research_effort not in allowed_efforts:
        raise ValueError(
            f"Invalid research effort: {research_effort}"
        )

    query = (
        f"Investigate this factual claim: {claim}. "
        "Find multiple reliable sources. Compare supporting "
        "and contradicting evidence. Examine dates, definitions "
        "and original data. Begin the conclusion with exactly one: "
        "Verdict: Supported, Partially Supported, Unsupported, "
        "Conflicting Evidence, or Insufficient Evidence. "
        "Unsupported means affirmatively contradicted. Explain disagreements "
        "and cite reliable sources for the conclusion."
    )

    payload = {
        "input": query,
        "research_effort": research_effort
    }

    # Research may take longer than Search or Answer.
    timeout = httpx.Timeout(
        180.0,
        connect=15.0
    )

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(
            RESEARCH_URL,
            headers=get_headers(),
            json=payload
        )

        response.raise_for_status()

        return response.json()
