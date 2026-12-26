
import os
from dotenv import load_dotenv

load_dotenv()

YDC_API_KEY = os.getenv("YDC_API_KEY")

SEARCH_URL = "https://ydc-index.io/v1/search"
ANSWER_URL = "https://api.you.com/v1/answer"
RESEARCH_URL = "https://api.you.com/v1/research"

CACHE_TTL_SECONDS = int(
    os.getenv("CACHE_TTL_SECONDS", "600")
)

REQUEST_TIMEOUT_SECONDS = int(
    os.getenv("REQUEST_TIMEOUT_SECONDS", "35")
)


def get_headers():
    if not YDC_API_KEY:
        raise RuntimeError(
            "YDC_API_KEY is missing. Check backend/.env"
        )

    return {
        "X-API-Key": YDC_API_KEY,
        "Content-Type": "application/json"
    }
