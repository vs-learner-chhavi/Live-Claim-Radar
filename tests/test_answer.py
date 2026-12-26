import asyncio
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "backend")
)

from you_answer import answer_claim


async def main():

    result = await answer_claim(
        "Who is the current president of India?"
    )

    print("\nANSWER API RESULT\n")
    print(result.get("answer"))

    print("\nCITATIONS:")

    for citation in result.get("citations", []):
        print(citation.get("source"))


if __name__ == "__main__":
    asyncio.run(main())