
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

    query = (
        f"Fact-check this claim: {claim}. "
        "Is it supported, contradicted, partially supported, "
        "or unsupported by reliable evidence? "
        "Explain the relevant context and cite sources."
    )

    # You.com Answer API allows a maximum of 400 characters.
    query = query[:400]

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

        print("\n========== ANSWER API RAW RESPONSE ==========")
        print(data)
        print("=============================================\n")

        print("Available response keys:", data.keys())
        print("Citations:", data.get("citations"))

        return data
