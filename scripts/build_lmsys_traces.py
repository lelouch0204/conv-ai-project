"""Build canonical streaming dev/held_out TurnTrace JSONL splits from LMSYS prompts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import build_lmsys_dataset, build_lmsys_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default=str(PROJECT_ROOT / "data" / "lmsys" / "prompts_100.json"),
        help="Input JSON containing LMSYS prompts or PredGen all_responses.",
    )
    parser.add_argument(
        "--output_dir",
        default=str(PROJECT_ROOT / "data" / "lmsys"),
        help="Output directory for dev.jsonl and held_out.jsonl.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev_fraction", type=float, default=0.5)
    parser.add_argument("--chars_per_minute", type=float, default=600.0)
    parser.add_argument("--partial_interval_ms", type=float, default=250.0)
    parser.add_argument("--full_benchmark", action="store_true",
                        help="Write benchmark.jsonl with all original records, duplicates and system prompt")
    parser.add_argument(
        "--include_system_prompt",
        action="store_true",
        help="Prepend PredGen's incomplete-prompt system instruction to turn history.",
    )
    parser.add_argument(
        "--keep_duplicates",
        action="store_true",
        help="Do not deduplicate normalized prompts before splitting (may fail split isolation).",
    )
    args = parser.parse_args()
    if args.full_benchmark:
        traces = build_lmsys_benchmark(args.output_dir, args.source,
                                       args.chars_per_minute, args.partial_interval_ms)
        print(f"Built {len(traces)} complete LMSYS benchmark records under {args.output_dir}")
        return

    dev_traces, held_traces = build_lmsys_dataset(
        output_dir=args.output_dir,
        source_path=args.source,
        seed=args.seed,
        dev_fraction=args.dev_fraction,
        chars_per_minute=args.chars_per_minute,
        partial_interval_ms=args.partial_interval_ms,
        include_system_prompt=args.include_system_prompt,
        deduplicate=not args.keep_duplicates,
    )
    print(
        f"Built LMSYS traces under {args.output_dir}: "
        f"{len(dev_traces)} dev, {len(held_traces)} held_out (split isolation validated)."
    )


if __name__ == "__main__":
    main()
