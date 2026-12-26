
import asyncio
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "backend")
)

from you_research import research_claim


async def main():

    result = await research_claim(
        "Compare India's economic growth figures "
        "reported by official and international sources."
    )

    output = result.get("output", {})

    print("\nRESEARCH RESULT\n")

    print(output.get("content"))

    print("\nSOURCES:")

    for source in output.get("sources", []):

        print(source.get("title"))
        print(source.get("url"))


if __name__ == "__main__":
    asyncio.run(main())
