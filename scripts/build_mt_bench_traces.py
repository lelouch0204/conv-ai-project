"""Build category-stratified dev/held_out TurnTrace JSONL splits for MT-Bench."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import build_mt_bench_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        default=str(PROJECT_ROOT / "data" / "mt_bench" / "question.jsonl"),
        help="Path to FastChat MT-Bench question.jsonl.",
    )
    parser.add_argument(
        "--answers",
        default=str(PROJECT_ROOT / "data" / "mt_bench" / "turn1_answers_gpt4.jsonl"),
        help="Turn-1 assistant answers JSONL (compact, FastChat model_answer, or turns_*.jsonl).",
    )
    parser.add_argument(
        "--no_answers",
        action="store_true",
        help="Skip Turn-1 answers and build single-turn (max_turns=1) MT-Bench traces.",
    )
    parser.add_argument(
        "--output_dir",
        default=str(PROJECT_ROOT / "data" / "mt_bench"),
        help="Output directory for dev.jsonl and held_out.jsonl.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev_fraction", type=float, default=0.5)
    parser.add_argument("--max_turns", type=int, choices=(1, 2), default=2)
    parser.add_argument("--chars_per_minute", type=float, default=600.0)
    parser.add_argument("--partial_interval_ms", type=float, default=250.0)
    parser.add_argument(
        "--include_system_prompt",
        action="store_true",
        help="Prepend PredGen's incomplete-prompt system instruction to turn history.",
    )
    args = parser.parse_args()

    max_turns = 1 if args.no_answers else args.max_turns
    answers_path = None if max_turns == 1 else args.answers

    dev_traces, held_traces = build_mt_bench_dataset(
        output_dir=args.output_dir,
        questions_path=args.questions,
        answers_path=answers_path,
        seed=args.seed,
        dev_fraction=args.dev_fraction,
        max_turns=max_turns,
        chars_per_minute=args.chars_per_minute,
        partial_interval_ms=args.partial_interval_ms,
        include_system_prompt=args.include_system_prompt,
    )
    print(
        f"Built MT-Bench traces under {args.output_dir}: "
        f"{len(dev_traces)} dev turns, {len(held_traces)} held_out turns "
        "(split isolation validated)."
    )


if __name__ == "__main__":
    main()
