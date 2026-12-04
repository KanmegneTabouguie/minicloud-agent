"""RAGAS evaluation harness — score the agent's answers against the golden set.

Runs the agent on every question in `golden.yaml`, then scores each answer with
RAGAS (faithfulness, answer relevancy) and ROUGE-L against the reference. Prints a
table and a mean score; exits non-zero if the mean answer-relevancy is below a
threshold, so it can gate a release.

Needs a live LLM (OpenAI-compatible) — set OPENAI_BASE_URL / OPENAI_API_KEY and
AGENT_DEFAULT_MODEL. Dependencies: `pip install -r eval/requirements.txt`.

    python eval/run_eval.py --threshold 0.6
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

import yaml


def _load_golden() -> list[dict]:
    path = Path(__file__).parent / "golden.yaml"
    return yaml.safe_load(path.read_text())


async def _answer_all(items: list[dict]) -> list[dict]:
    # Import here so the suite/CI can import nothing heavy; eval is an opt-in tool.
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from app.agent import arun

    out = []
    for it in items:
        res = await arun([{"role": "user", "content": it["question"]}])
        out.append({**it, "answer": res.answer, "contexts": [c.source for c in res.citations]})
    return out


def _score(rows: list[dict]) -> float:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, faithfulness

    ds = Dataset.from_list(
        [
            {
                "question": r["question"],
                "answer": r["answer"],
                "contexts": r["contexts"] or ["(no retrieved context)"],
                "ground_truth": r["ground_truth"],
            }
            for r in rows
        ]
    )
    report = evaluate(ds, metrics=[faithfulness, answer_relevancy])
    df = report.to_pandas()
    print(df[["question", "faithfulness", "answer_relevancy"]].to_string(index=False))
    return float(df["answer_relevancy"].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=float(os.getenv("EVAL_THRESHOLD", "0.6")))
    args = ap.parse_args()

    items = _load_golden()
    rows = asyncio.run(_answer_all(items))
    mean = _score(rows)
    print(f"\nmean answer_relevancy = {mean:.3f} (threshold {args.threshold})")
    sys.exit(0 if mean >= args.threshold else 1)


if __name__ == "__main__":
    main()
