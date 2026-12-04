"""Local demo CLI — run the agent from a terminal against any OpenAI-compatible endpoint.

    export OPENAI_BASE_URL=https://api.openai.com   OPENAI_API_KEY=sk-...
    export AGENT_DEFAULT_MODEL=gpt-4o-mini
    python -m app.cli "What does Solvency II require for the SCR?"

Prints the structured result (answer + citations + tool trace) as JSON.
"""

from __future__ import annotations

import asyncio
import json
import sys

from .agent import arun


async def _main(question: str) -> int:
    result = await arun([{"role": "user", "content": question}])
    print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
    return 0


def main() -> None:
    if len(sys.argv) < 2:
        print('usage: python -m app.cli "your question"', file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(asyncio.run(_main(" ".join(sys.argv[1:]))))


if __name__ == "__main__":
    main()
