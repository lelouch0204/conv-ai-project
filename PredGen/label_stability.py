"""Pre-label LMSYS prompts as stable (drafting helps) or unstable, from the
single-user wait vs interrupt run (benchmark_lmsys output, or a one-user
multi_user run with arms wait,interrupt). Used by the multi-user "oracle" arm.

stable = interrupt-mode drafting saved more than --min-saved-ms of TTFS against
waiting, with one user on the GPU. This is an oracle (it uses outcomes), meant to
show the best case for selective drafting, not a deployable policy.

Usage:
    python -m PredGen.label_stability \
        PredGen/lmsys-wait-interrupt-20261130-045912-7424151.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_OUT = Path(__file__).with_name("stability_labels.json")


def prompt_key(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("single_user_run", type=Path)
    parser.add_argument("--min-saved-ms", type=float, default=20.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    seen: dict[str, dict] = {}
    rows = [json.loads(line) for line in args.single_user_run.open() if line.strip()]
    for r in rows:  # single-user benchmark_lmsys output
        if r.get("type") != "pair":
            continue
        w, d = r["wait"]["ttfs_ms"], r["interrupt"]["ttfs_ms"]
        entry = seen.setdefault(prompt_key(r["prompt"]), {"indices": [], "saved": []})
        entry["indices"].append(r["index"])
        if w is not None and d is not None:
            entry["saved"].append(w - d)
    # multi_user output with one user (e.g. --dataset mtbench --users 1
    # --arms wait,interrupt): pair turns by key across the two arms
    turns = [r for r in rows if r.get("type") == "turn" and "prompt_sha" in r]
    by_arm = {arm: {r["key"]: r for r in turns if r.get("policy", r["mode"]) == arm}
              for arm in ("wait", "interrupt")}
    for key, w_row in by_arm["wait"].items():
        d_row = by_arm["interrupt"].get(key)
        if d_row is None:
            continue
        entry = seen.setdefault(w_row["prompt_sha"], {"indices": [], "saved": []})
        entry["indices"].append(w_row["prompt_index"])
        if w_row["ttfs_ms"] is not None and d_row["ttfs_ms"] is not None:
            entry["saved"].append(w_row["ttfs_ms"] - d_row["ttfs_ms"])
    labels = {}
    for key, e in seen.items():  # duplicate prompts: average their savings
        saved = sum(e["saved"]) / len(e["saved"]) if e["saved"] else None
        labels[key] = {"indices": e["indices"], "saved_ms": saved,
                       "stable": saved is not None and saved > args.min_saved_ms}
    args.output.write_text(json.dumps({"min_saved_ms": args.min_saved_ms,
                                       "source": args.single_user_run.name,
                                       "labels": labels}, indent=1))
    stable = sum(v["stable"] for v in labels.values())
    print(f"{stable} of {len(labels)} prompts stable -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
