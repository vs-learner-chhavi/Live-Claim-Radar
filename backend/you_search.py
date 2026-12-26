
import httpx

from config import (
    SEARCH_URL,
    get_headers,
    REQUEST_TIMEOUT_SECONDS
)


async def search_claim(claim: str):
    """
    Retrieve web evidence for a factual claim.
    """

    query = (
        f"Fact check: {claim}. "
        "Find official statistics, primary sources, "
        "credible news reports and evidence that supports "
        "or contradicts the statement."
    )

    payload = {
        "query": query,
        "count": 5,
        "country": "IN",
        "language": "EN",
        "extraction": {
            "extraction_mode": "highlights",
            "highlights": {
                "total_max_tokens": 4096
            }
        }
    }

    timeout = httpx.Timeout(REQUEST_TIMEOUT_SECONDS)

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(
            SEARCH_URL,
            headers=get_headers(),
            json=payload
        )

        response.raise_for_status()

        return response.json()
