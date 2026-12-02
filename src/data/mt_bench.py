"""MT-Bench multi-turn ingestion into canonical streaming ``TurnTrace`` splits."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from src.data.lmsys import PREDGEN_SYSTEM_MESSAGE, prompt_to_turn_trace
from src.data.schema import (
    TurnTrace,
    save_traces,
    validate_split_isolation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MT_BENCH_QUESTIONS_PATH = PROJECT_ROOT / "data" / "mt_bench" / "question.jsonl"
DEFAULT_MT_BENCH_ANSWERS_PATH = PROJECT_ROOT / "data" / "mt_bench" / "turn1_answers_gpt4.jsonl"

_MT_BENCH_CONV_ID_RE = re.compile(r"mt_bench_(\d+)")


def load_mt_bench_questions(
    source_path: Union[str, Path] = DEFAULT_MT_BENCH_QUESTIONS_PATH,
) -> List[Dict[str, Any]]:
    """Load official MT-Bench JSONL records (`question_id`, `category`, `turns`)."""
    records: List[Dict[str, Any]] = []
    with Path(source_path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if "question_id" not in item or "category" not in item or not item.get("turns"):
                raise ValueError(f"Malformed MT-Bench record at line {line_no} in {source_path}")
            turns = [str(t).strip() for t in item["turns"] if str(t).strip()]
            if not turns:
                raise ValueError(f"Empty turns list for question_id={item['question_id']}")
            records.append(
                {
                    "question_id": int(item["question_id"]),
                    "category": str(item["category"]).strip(),
                    "turns": turns,
                }
            )
    if not records:
        raise ValueError(f"No MT-Bench questions loaded from {source_path}")
    return records


def load_mt_bench_turn1_answers(
    answers_path: Union[str, Path],
) -> Dict[int, Tuple[str, str]]:
    """Load Turn-1 assistant responses keyed by ``question_id``.

    Supports:
      1. Compact format: ``{"question_id": 81, "turn1_answer": "...", "model_id": "..."}``
      2. FastChat ``model_answer`` / ``reference_answer`` JSONL: ``{"question_id": 81, "choices": [{"turns": [...]}]}``
      3. ReplayHarness ``turns_*.jsonl`` output: ``{"conversation_id": "..._mt_bench_081...", "turn_id": 0, "response_text": "..."}``

    Returns ``{question_id: (answer_text, source_label)}``.
    """
    answers: Dict[int, Tuple[str, str]] = {}
    in_path = Path(answers_path)
    with in_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            stripped = raw.strip()
            if not stripped:
                continue
            row = json.loads(stripped)

            if "turn1_answer" in row and "question_id" in row:
                qid = int(row["question_id"])
                txt = str(row["turn1_answer"]).strip()
                src = str(row.get("model_id") or row.get("source") or in_path.name)
            elif "choices" in row and "question_id" in row:
                qid = int(row["question_id"])
                choices = row.get("choices") or []
                turns = choices[0].get("turns", []) if choices else []
                txt = str(turns[0]).strip() if turns else ""
                src = str(row.get("model_id") or in_path.name)
            elif "response_text" in row and "conversation_id" in row:
                if int(row.get("turn_id", 0)) != 0:
                    continue
                match = _MT_BENCH_CONV_ID_RE.search(str(row["conversation_id"]))
                if match is None:
                    continue
                qid = int(match.group(1))
                txt = str(row["response_text"]).strip()
                src = str(row.get("policy_name") or in_path.name)
            else:
                continue

            if txt and qid not in answers:
                answers[qid] = (txt, src)

    if not answers:
        raise ValueError(f"No Turn-1 answers parsed from {answers_path}")
    return answers


def mt_bench_question_to_traces(
    entry: Dict[str, Any],
    conversation_id: str,
    turn1_answer: Optional[str] = None,
    max_turns: int = 2,
    chars_per_minute: float = 600.0,
    partial_interval_ms: float = 250.0,
    include_system_prompt: bool = False,
    answer_source: Optional[str] = None,
) -> List[TurnTrace]:
    """Convert one MT-Bench entry (1 or 2 turns) into streaming ``TurnTrace`` objects."""
    if max_turns < 1 or max_turns > 2:
        raise ValueError(f"max_turns must be 1 or 2 for MT-Bench, got {max_turns}")

    qid = int(entry["question_id"])
    category = str(entry["category"]).strip()
    turns: List[str] = [str(t).strip() for t in entry["turns"]]

    base_history: List[Dict[str, str]] = (
        [{"role": "system", "content": PREDGEN_SYSTEM_MESSAGE}]
        if include_system_prompt
        else []
    )
    traces: List[TurnTrace] = []

    q0_template = prompt_to_turn_trace(
        prompt=turns[0],
        conversation_id=conversation_id,
        chars_per_minute=chars_per_minute,
        partial_interval_ms=partial_interval_ms,
        include_system_prompt=False,
    )
    traces.append(
        TurnTrace(
            conversation_id=conversation_id,
            turn_id=0,
            family=category,
            pacing=q0_template.pacing,
            synthetic_revision=False,
            history=[dict(m) for m in base_history],
            partials=q0_template.partials,
            final=q0_template.final,
            metadata={
                "dataset": "mt_bench",
                "question_id": qid,
                "category": category,
                "history_turns": 0,
            },
        )
    )

    if max_turns >= 2 and len(turns) >= 2:
        clean_ans = (turn1_answer or "").strip()
        if not clean_ans:
            raise ValueError(
                f"Turn-1 assistant answer missing for MT-Bench question_id={qid}; "
                "provide answers_path or use max_turns=1."
            )
        q1_template = prompt_to_turn_trace(
            prompt=turns[1],
            conversation_id=conversation_id,
            chars_per_minute=chars_per_minute,
            partial_interval_ms=partial_interval_ms,
            include_system_prompt=False,
        )
        turn1_history = [dict(m) for m in base_history] + [
            {"role": "user", "content": q0_template.final.text},
            {"role": "assistant", "content": clean_ans},
        ]
        traces.append(
            TurnTrace(
                conversation_id=conversation_id,
                turn_id=1,
                family=category,
                pacing=q1_template.pacing,
                synthetic_revision=False,
                history=turn1_history,
                partials=q1_template.partials,
                final=q1_template.final,
                metadata={
                    "dataset": "mt_bench",
                    "question_id": qid,
                    "category": category,
                    "history_turns": 1,
                    "turn1_answer_source": answer_source or "provided",
                },
            )
        )

    return traces


def _group_by_shared_opening_prefix(
    entries: Sequence[Dict[str, Any]],
    max_turns: int,
) -> List[List[Dict[str, Any]]]:
    """Bundle any questions sharing a 4-word opening prefix so splits stay isolated."""
    n = len(entries)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_prefix: Dict[str, int] = {}
    for idx, entry in enumerate(entries):
        for text in entry["turns"][:max_turns]:
            words = str(text).strip().lower().split()
            key = " ".join(words[:4]) if len(words) >= 4 else " ".join(words)
            if key in seen_prefix:
                union(idx, seen_prefix[key])
            else:
                seen_prefix[key] = idx

    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for idx, entry in enumerate(entries):
        grouped[find(idx)].append(entry)
    return list(grouped.values())


def build_mt_bench_dataset(
    output_dir: Union[str, Path],
    questions_path: Union[str, Path] = DEFAULT_MT_BENCH_QUESTIONS_PATH,
    answers_path: Optional[Union[str, Path]] = DEFAULT_MT_BENCH_ANSWERS_PATH,
    seed: int = 42,
    dev_fraction: float = 0.5,
    max_turns: int = 2,
    chars_per_minute: float = 600.0,
    partial_interval_ms: float = 250.0,
    include_system_prompt: bool = False,
) -> Tuple[List[TurnTrace], List[TurnTrace]]:
    """Build category-stratified, split-isolated ``dev.jsonl`` and ``held_out.jsonl``."""
    if not (0.0 < dev_fraction < 1.0):
        raise ValueError("dev_fraction must lie strictly between 0 and 1")
    if max_turns < 1 or max_turns > 2:
        raise ValueError("max_turns must be 1 or 2")

    entries = load_mt_bench_questions(questions_path)
    answers_map: Dict[int, Tuple[str, str]] = {}
    if max_turns >= 2:
        if answers_path is None:
            raise ValueError("answers_path is required when max_turns=2")
        answers_map = load_mt_bench_turn1_answers(answers_path)

    # First ensure any cross-category 4-word prefix siblings stay together, then stratify.
    bundled_entries = _group_by_shared_opening_prefix(entries, max_turns=max_turns)
    by_category: Dict[str, List[List[Dict[str, Any]]]] = defaultdict(list)
    for bundle in bundled_entries:
        primary_cat = str(bundle[0]["category"])
        by_category[primary_cat].append(bundle)

    rng = random.Random(seed)
    dev_entries: List[Dict[str, Any]] = []
    held_entries: List[Dict[str, Any]] = []

    for cat in sorted(by_category.keys()):
        bundles = list(by_category[cat])
        rng.shuffle(bundles)
        cat_total = sum(len(b) for b in bundles)
        target_dev = max(1, min(cat_total - 1, int(round(cat_total * dev_fraction)))) if len(bundles) > 1 else cat_total
        cat_dev: List[Dict[str, Any]] = []
        cat_held: List[Dict[str, Any]] = []
        for idx, bundle in enumerate(bundles):
            rem = len(bundles) - idx - 1
            if not cat_held and rem == 0 and len(bundles) > 1:
                cat_held.extend(bundle)
            elif not cat_dev:
                cat_dev.extend(bundle)
            elif abs((len(cat_dev) + len(bundle)) - target_dev) <= abs(len(cat_dev) - target_dev):
                cat_dev.extend(bundle)
            else:
                cat_held.extend(bundle)
        dev_entries.extend(cat_dev)
        held_entries.extend(cat_held)

    dev_entries.sort(key=lambda e: int(e["question_id"]))
    held_entries.sort(key=lambda e: int(e["question_id"]))

    dev_traces: List[TurnTrace] = []
    held_traces: List[TurnTrace] = []
    for prefix_tag, split_entries, dest in (
        ("dev", dev_entries, dev_traces),
        ("held", held_entries, held_traces),
    ):
        for entry in split_entries:
            qid = int(entry["question_id"])
            ans_txt, ans_src = answers_map.get(qid, (None, None))
            dest.extend(
                mt_bench_question_to_traces(
                    entry=entry,
                    conversation_id=f"{prefix_tag}_mt_bench_{qid:03d}",
                    turn1_answer=ans_txt,
                    max_turns=max_turns,
                    chars_per_minute=chars_per_minute,
                    partial_interval_ms=partial_interval_ms,
                    include_system_prompt=include_system_prompt,
                    answer_source=ans_src,
                )
            )

    validate_split_isolation(dev_traces, held_traces)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_traces(dev_traces, out_path / "dev.jsonl")
    save_traces(held_traces, out_path / "held_out.jsonl")
    return dev_traces, held_traces
