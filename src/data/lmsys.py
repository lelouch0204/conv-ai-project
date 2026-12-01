"""LMSYS prompt ingestion into canonical streaming ``TurnTrace`` JSONL splits."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from src.data.schema import (
    PartialChunk,
    TurnTrace,
    save_traces,
    validate_split_isolation,
)

PREDGEN_SYSTEM_MESSAGE = (
    "You are a helpful assistant. The instruction given by user may be truncated. "
    "In this case, you should give answers based on your best guesses of the "
    "incomplete instruction. Do not complain about incomplete prompts. "
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LMSYS_PROMPTS_PATH = PROJECT_ROOT / "data" / "lmsys" / "prompts_100.json"


def load_lmsys_prompts(source_path: Union[str, Path] = DEFAULT_LMSYS_PROMPTS_PATH,
                      preserve_whitespace: bool = False) -> List[str]:
    """Load LMSYS prompt strings from compact ``prompts`` or PredGen ``all_responses`` JSON."""
    payload = json.loads(Path(source_path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "prompts" in payload:
        raw_prompts = payload["prompts"]
    elif isinstance(payload, dict) and "all_responses" in payload:
        raw_prompts = [row["prompt"] for row in payload["all_responses"]]
    elif isinstance(payload, list):
        raw_prompts = [row["prompt"] if isinstance(row, dict) else row for row in payload]
    else:
        raise ValueError(f"Unsupported LMSYS prompt JSON format in {source_path}")

    prompts = [str(p) if preserve_whitespace else str(p).strip()
               for p in raw_prompts if str(p).strip()]
    if not prompts:
        raise ValueError(f"No non-empty prompts found in {source_path}")
    return prompts


def prompt_to_turn_trace(
    prompt: str,
    conversation_id: str,
    chars_per_minute: float = 600.0,
    partial_interval_ms: float = 250.0,
    include_system_prompt: bool = False,
    preserve_whitespace: bool = False,
) -> TurnTrace:
    """Convert one single-turn prompt into a timestamped streaming ``TurnTrace``."""
    clean = prompt if preserve_whitespace else " ".join(prompt.strip().split())
    if not clean.strip():
        raise ValueError("Prompt must be non-empty")
    if chars_per_minute <= 0:
        raise ValueError("chars_per_minute must be positive")
    if partial_interval_ms <= 0:
        raise ValueError("partial_interval_ms must be positive")

    chars_per_second = float(chars_per_minute) / 60.0
    final_offset_ms = max(300.0, (len(clean) / chars_per_second) * 1000.0)

    partials: List[PartialChunk] = []
    seen_texts = set()
    t_ms = float(partial_interval_ms)
    while t_ms < final_offset_ms - 50.0:
        char_idx = int((t_ms / 1000.0) * chars_per_second)
        prefix = clean[:char_idx]
        words = prefix.split()
        # Match word-boundary streaming by dropping the incomplete trailing token
        # unless char_idx ends right after whitespace or the last character.
        if prefix and not prefix[-1].isspace() and len(words) > 0:
            candidate = " ".join(words[:-1])
        else:
            candidate = " ".join(words)
        if candidate and candidate != clean and candidate not in seen_texts:
            partials.append(PartialChunk(offset_ms=round(t_ms, 2), text=candidate))
            seen_texts.add(candidate)
        t_ms += float(partial_interval_ms)

    word_count = len(clean.split())
    if word_count >= 25:
        pacing = "long"
    elif word_count >= 10:
        pacing = "medium"
    else:
        pacing = "short"

    history: List[Dict[str, str]] = (
        [{"role": "system", "content": PREDGEN_SYSTEM_MESSAGE}]
        if include_system_prompt
        else []
    )
    return TurnTrace(
        conversation_id=conversation_id,
        turn_id=0,
        family="lmsys",
        pacing=pacing,
        synthetic_revision=False,
        history=history,
        partials=partials,
        final=PartialChunk(offset_ms=round(final_offset_ms, 2), text=clean),
    )


def build_lmsys_benchmark(output_dir: Union[str, Path],
                          source_path: Union[str, Path] = DEFAULT_LMSYS_PROMPTS_PATH,
                          chars_per_minute: float = 600,
                          partial_interval_ms: float = 250) -> List[TurnTrace]:
    """Preserve all source records, duplicates, order and exact final prompt text.

    This is a full benchmark collection, not a development/held-out split.
    Workload seeds subsequently vary arrival order; they do not resample prompts
    when target_turns equals the collection size.
    """
    prompts = load_lmsys_prompts(source_path, preserve_whitespace=True)
    traces = [prompt_to_turn_trace(
        prompt, f"benchmark_lmsys_{index:03d}", chars_per_minute,
        partial_interval_ms, include_system_prompt=True, preserve_whitespace=True,
    ) for index, prompt in enumerate(prompts)]
    for index, trace in enumerate(traces):
        trace.metadata.update(source_record_index=index, collection="full_lmsys_records")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_traces(traces, out / "benchmark.jsonl")
    return traces


def build_lmsys_dataset(
    output_dir: Union[str, Path],
    source_path: Union[str, Path] = DEFAULT_LMSYS_PROMPTS_PATH,
    seed: int = 42,
    dev_fraction: float = 0.5,
    chars_per_minute: float = 600.0,
    partial_interval_ms: float = 250.0,
    include_system_prompt: bool = False,
    deduplicate: bool = True,
) -> Tuple[List[TurnTrace], List[TurnTrace]]:
    """Build split-isolated ``dev.jsonl`` and ``held_out.jsonl`` from LMSYS prompts."""
    raw_prompts = load_lmsys_prompts(source_path)
    if deduplicate:
        prompts: List[str] = []
        seen = set()
        for p in raw_prompts:
            norm = " ".join(p.strip().lower().split())
            if norm not in seen:
                seen.add(norm)
                prompts.append(p)
    else:
        prompts = list(raw_prompts)

    if len(prompts) < 2:
        raise ValueError("Need at least 2 prompts to create dev and held_out splits")
    if not (0.0 < dev_fraction < 1.0):
        raise ValueError("dev_fraction must lie strictly between 0 and 1")

    # Group prompts sharing the same normalized 4-word opening prefix so template
    # siblings never leak identical >=4-word partials across dev and held_out.
    groups_map: Dict[str, List[Tuple[int, str]]] = {}
    for orig_idx, p in enumerate(prompts):
        norm_words = p.strip().lower().split()
        group_key = " ".join(norm_words[:4]) if len(norm_words) >= 4 else " ".join(norm_words)
        groups_map.setdefault(group_key, []).append((orig_idx, p))

    groups = list(groups_map.values())
    if len(groups) < 2:
        raise ValueError("Need at least 2 distinct prompt prefix groups to split dev and held_out")

    rng = random.Random(seed)
    rng.shuffle(groups)

    target_dev = max(1, min(len(prompts) - 1, int(round(len(prompts) * dev_fraction))))
    dev_items: List[Tuple[int, str]] = []
    held_items: List[Tuple[int, str]] = []
    for g_idx, group in enumerate(groups):
        remaining_groups = len(groups) - g_idx - 1
        if not held_items and remaining_groups == 0:
            held_items.extend(group)
        elif not dev_items:
            dev_items.extend(group)
        elif abs((len(dev_items) + len(group)) - target_dev) <= abs(len(dev_items) - target_dev):
            dev_items.extend(group)
        else:
            held_items.extend(group)

    dev_traces = [
        prompt_to_turn_trace(
            prompt=prompt,
            conversation_id=f"dev_lmsys_{orig_idx:03d}",
            chars_per_minute=chars_per_minute,
            partial_interval_ms=partial_interval_ms,
            include_system_prompt=include_system_prompt,
        )
        for orig_idx, prompt in dev_items
    ]
    held_traces = [
        prompt_to_turn_trace(
            prompt=prompt,
            conversation_id=f"held_lmsys_{orig_idx:03d}",
            chars_per_minute=chars_per_minute,
            partial_interval_ms=partial_interval_ms,
            include_system_prompt=include_system_prompt,
        )
        for orig_idx, prompt in held_items
    ]

    validate_split_isolation(dev_traces, held_traces)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_traces(dev_traces, out_path / "dev.jsonl")
    save_traces(held_traces, out_path / "held_out.jsonl")
    return dev_traces, held_traces
