
import asyncio
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "backend")
)

from you_search import search_claim


async def main():

    result = await search_claim(
        "Latest official GDP growth figures for India"
    )

    print("\nWEB SEARCH RESULT\n")

    for item in result.get("results", {}).get("web", []):

        print("Title:", item.get("title"))
        print("URL:", item.get("url"))
        print("Description:", item.get("description"))
        print("Highlights:", item.get("contents", {}).get("highlights"))
        print("-" * 50)


if __name__ == "__main__":
    asyncio.run(main())
