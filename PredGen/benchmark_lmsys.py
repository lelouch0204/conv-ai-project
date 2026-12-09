"""Compare vLLM wait, draft and interrupt modes on the 100 shipped LMSYS prompt records."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean, median

from src.engine.base import find_first_sentence_token_index

from PredGen.vllm_predgen import MODES, PredGenEngine, replay


PROMPT_RECORDS = Path(__file__).resolve().parents[1] / "data" / "lmsys" / (
    "lmsys-sentence_task_lmsys_sd_topk_seed_0_len_2048_n_100_speed_600_topk_3.json"
)
PAPER_WAIT_MS = 488
PAPER_DRAFT_MS = 248


def first_sentence(tokens: list[int], tokens_to_text) -> list[int] | None:
    """Tokens through the first sentence end, using the replay's TTFS rule."""
    index = find_first_sentence_token_index(
        tokens, tokens_to_text, min_tokens=1, fallback_tokens=len(tokens) + 1,
    )
    return None if index is None else tokens[: index + 1]


def _ms_stats(values: list[float]) -> dict:
    return {"mean": mean(values), "median": median(values)} if values else {}


def compare(pairs: list[dict], mode: str) -> dict:
    """Compare one speculative arm against `wait` over all pairs.

    Full-response mismatches after the first sentence (fp16 near-ties) do not
    exclude a pair; a pair is excluded from TTFS only if either arm lacks a
    sentence or the first sentences differ.
    """
    measured = [
        row for row in pairs
        if row["first_sentence_match"][mode]
        and row["wait"]["ttfs_ms"] is not None and row[mode]["ttfs_ms"] is not None
    ]
    wait = [row["wait"]["ttfs_ms"] for row in measured]
    spec = [row[mode]["ttfs_ms"] for row in measured]
    saved = [w - d for w, d in zip(wait, spec)]
    polls = [row[mode]["final_poll_delay_ms"] for row in pairs if len(row[mode]["updates"]) > 1]
    return {
        "full_response_mismatches": sum(not row["outputs_match"][mode] for row in pairs),
        "first_sentence_mismatches": sum(
            row["first_sentence_match"][mode] is False for row in pairs),
        "missing_sentence": sum(row[mode]["ttfs_ms"] is None for row in pairs),
        "pairs_in_ttfs": len(measured),
        "wait_ttfs_ms": _ms_stats(wait),
        "ttfs_ms": _ms_stats(spec),
        "saved_ms": _ms_stats(saved),
        "mean_ttfs_reduction_pct": 100 * (1 - mean(spec) / mean(wait)) if measured else None,
        "wins_ties_losses_5ms": [
            sum(x > 5 for x in saved), sum(abs(x) <= 5 for x in saved), sum(x < -5 for x in saved),
        ],
        "ttfs_excluding_poll_delay_ms": _ms_stats(
            [row[mode]["ttfs_ms"] - row[mode]["final_poll_delay_ms"] for row in measured]),
        "final_poll_delay_ms": _ms_stats(polls),
        "interrupted_blocks": sum(
            update.get("interrupted", False) for row in pairs for update in row[mode]["updates"]),
    }


def summarize(pairs: list[dict], modes: tuple[str, ...]) -> dict:
    return {
        "prompts": len(pairs),
        "wait_missing_sentence": sum(row["wait"]["ttfs_ms"] is None for row in pairs),
        **{mode: compare(pairs, mode) for mode in modes if mode != "wait"},
        "paper_lmsys_wait_mean_ttfs_ms": PAPER_WAIT_MS,
        "paper_lmsys_draft_mean_ttfs_ms": PAPER_DRAFT_MS,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL results file")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--revision")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int, help="Run only the first N prompts for a smoke test")
    parser.add_argument(
        "--modes", default=",".join(MODES),
        help="Comma-separated arms; must include wait (default: wait,draft,interrupt)",
    )
    args = parser.parse_args()
    contents = PROMPT_RECORDS.read_bytes()
    prompts = [row["prompt"] for row in json.loads(contents)["all_responses"]]
    if args.limit is not None and not 1 <= args.limit <= len(prompts):
        parser.error(f"--limit must be between 1 and {len(prompts)}")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    prompts = prompts[:args.limit]
    modes = tuple(dict.fromkeys(m.strip() for m in args.modes.split(",") if m.strip()))
    if "wait" not in modes or not set(modes) <= set(MODES) or len(modes) < 2:
        parser.error(f"--modes must include wait and at least one of {MODES[1:]}")

    settings = {
        "chars_per_minute": 600,
        "start_seconds": 5,
        "initial_tokens": 30,
        "update_tokens": 10,
        "max_new_tokens": args.max_new_tokens,
        "validate_reference": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pairs = []
    with args.output.open("x", encoding="utf-8") as output:
        def save(record: dict) -> None:
            output.write(json.dumps(record) + "\n")
            output.flush()

        save({
            "type": "config", "model": args.model, "revision": args.revision,
            "dtype": args.dtype, "vllm_version": version("vllm"),
            "prompt_records": PROMPT_RECORDS.name,
            "prompt_records_sha256": hashlib.sha256(contents).hexdigest(),
            "prompt_count": len(prompts), "modes": modes, **settings,
        })
        engine = PredGenEngine(
            model_name=args.model, revision=args.revision, dtype=args.dtype,
            collect_request_metrics=True,
        )

        # Warm both paths, then reset the prefix cache before each measured arm.
        warmup_prompt = "Explain how the phases of the Moon change over the course of a month."
        for mode in modes:
            engine.reset_prefix_cache()
            replay(engine, warmup_prompt, mode=mode, **{**settings, "max_new_tokens": 32})

        for index, prompt in enumerate(prompts):
            # Rotate the arm order so no arm is always first after a cache reset.
            shift = index % len(modes)
            order = modes[shift:] + modes[:shift]
            pair = {"type": "pair", "index": index, "prompt": prompt, "order": order}
            for mode in order:
                engine.reset_prefix_cache()
                pair[mode] = replay(engine, prompt, mode=mode, **settings)
            reference = pair["wait"]["response_tokens"]
            reference_first = first_sentence(reference, engine.tokens_to_text)
            pair["outputs_match"] = {}
            pair["first_sentence_match"] = {}
            for mode in (m for m in modes if m != "wait"):
                tokens = pair[mode]["response_tokens"]
                pair["outputs_match"][mode] = tokens == reference
                first = first_sentence(tokens, engine.tokens_to_text)
                pair["first_sentence_match"][mode] = (
                    None if first is None or reference_first is None else first == reference_first
                )
            save(pair)
            pairs.append(pair)
            print(f"{index + 1}/{len(prompts)} complete", flush=True)

        summary = summarize(pairs, modes)
        save({"type": "summary", **summary})
    print(json.dumps(summary, indent=2))
    # Fail on unsafe output: a first sentence that differs from the baseline.
    arms = [summary[mode] for mode in modes if mode != "wait"]
    return int(any(arm["first_sentence_mismatches"] or not arm["pairs_in_ttfs"] for arm in arms))


if __name__ == "__main__":
    raise SystemExit(main())
