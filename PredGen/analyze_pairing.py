"""What did each waiting user share the GPU with?

For every turn, look at the engine steps between end of speech and the first
sentence (the TTFS window) and classify what the *other* requests in each step
were doing:

  alone        no other request in the step
  decode only  others were all decoding (1 token each)
  prefill      at least one other request was prefilling (verify, new extend,
               or another user's final), possibly alongside decodes

Usage:
    python -m PredGen.analyze_pairing PredGen/multi-....jsonl
(reads the matching .steps.jsonl written with --save-steps)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

CLASSES = ("alone", "decode only", "prefill")


def classify(reqs: list, me: str) -> tuple[str, int, int]:
    others = [r for r in reqs if r[0] != me]
    prefill_tokens = sum(r[3] for r in others if r[2] == "prefill")
    decodes = sum(1 for r in others if r[2] == "decode")
    if not others:
        return "alone", 0, 0
    return ("prefill" if prefill_tokens else "decode only"), decodes, prefill_tokens


def main() -> int:
    turns_path = Path(sys.argv[1])
    steps_path = turns_path.with_suffix(".steps.jsonl")
    turns = [r for r in map(json.loads, turns_path.open()) if r.get("type") == "turn"]
    steps = list(map(json.loads, steps_path.open()))
    load_key = "rate_per_min" if "rate_per_min" in steps[0] else "users"

    by_arm = defaultdict(list)
    for s in steps:
        by_arm[(s[load_key], s["arm"])].append(s)
    waits = {(r[load_key], r["key"]): r for r in turns if r["arm"] == "wait"}

    for (load, arm), arm_steps in sorted(by_arm.items()):
        arm_turns = [r for r in turns if r[load_key] == load and r["arm"] == arm]
        print(f"\n=== {load_key}={load}  arm={arm}  ({len(arm_turns)} turns, {len(arm_steps)} steps)")

        # 1) Step time by what shared the step (all steps that contain a final).
        cls_ms = defaultdict(list)
        per_turn = []
        for t in arm_turns:
            if t["ttfs_ms"] is None:
                continue
            t0 = t["input_end_s"]
            t1 = t0 + t["ttfs_ms"] / 1000
            counts = dict.fromkeys(CLASSES, 0)
            prefill_tok = 0
            for s in arm_steps:
                if s["t"] < t0 or s["t"] >= t1:
                    continue
                if not any(r[0] == t["key"] for r in s["reqs"]):
                    continue  # A had nothing in this step
                c, _, ptok = classify(s["reqs"], t["key"])
                counts[c] += 1
                prefill_tok += ptok
                cls_ms[c].append(s["step_ms"])
            n = sum(counts.values())
            ref = waits.get((load, t["key"]))
            delta = (t["ttfs_ms"] - ref["ttfs_ms"]) if ref and ref["ttfs_ms"] else None
            per_turn.append((t, counts, n, prefill_tok, delta))

        print("  step time while a user waits, by what else was in the step:")
        print(f"    {'with':12s} {'steps':>6s} {'mean ms':>8s} {'median':>7s}")
        for c in CLASSES:
            v = cls_ms[c]
            if v:
                print(f"    {c:12s} {len(v):6d} {mean(v):8.1f} {median(v):7.1f}")

        # 2) Per turn: how many of A's waiting steps had other prefills / decodes.
        print("  waiting turns by what they shared steps with:")
        groups = defaultdict(list)
        for t, counts, n, ptok, delta in per_turn:
            if n == 0:
                key = "no steps"
            elif counts["prefill"]:
                key = "any prefill"
            elif counts["decode only"]:
                key = "decode only"
            else:
                key = "alone"
            groups[key].append((counts, n, ptok, delta))
        print(f"    {'shared with':12s} {'turns':>6s} {'steps/turn':>11s} {'prefill steps':>14s} "
              f"{'prefill tok':>12s} {'vs wait mean':>13s}")
        for key in ("alone", "decode only", "any prefill", "no steps"):
            g = groups.get(key)
            if not g:
                continue
            deltas = [d for *_, d in g if d is not None]
            vs = f"{mean(deltas):+.0f} ms" if deltas and arm != "wait" else "-"
            print(f"    {key:12s} {len(g):6d} {mean(n for _, n, _, _ in g):11.1f} "
                  f"{mean(c['prefill'] for c, *_ in g):14.1f} {mean(p for _, _, p, _ in g):12.0f} "
                  f"{vs:>13s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
