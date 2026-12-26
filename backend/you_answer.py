
import httpx

from config import (
    ANSWER_URL,
    get_headers,
    REQUEST_TIMEOUT_SECONDS
)


async def answer_claim(claim: str):
    """
    Generate a quick cited answer for a factual claim.
    """

    # Keep the agreed verdict instruction intact: do not silently truncate the claim.
    instruction = (
        "Fact-check. Start with Verdict: Supported, Partially Supported, Unsupported, "
        "Conflicting Evidence, or Insufficient Evidence. Unsupported means contradicted. "
        "Explain and cite sources. Claim: "
    )
    query = instruction + claim
    if len(query) > 400:
        raise ValueError("Claim is too long for the 400-character Answer query; use Search/Research.")

    payload = {
        "query": query,
        "country": "IN",
        "language": "EN"
    }

    timeout = httpx.Timeout(REQUEST_TIMEOUT_SECONDS)

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(
            ANSWER_URL,
            headers=get_headers(),
            json=payload
        )

        response.raise_for_status()

        data = response.json()

        return data
