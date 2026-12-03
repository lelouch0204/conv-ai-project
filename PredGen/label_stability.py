"""Pre-label LMSYS prompts as stable (drafting helps) or unstable, from the
single-user wait vs interrupt run. Used by the multi-user "oracle" arm.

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
    for line in args.single_user_run.open():
        r = json.loads(line)
        if r.get("type") != "pair":
            continue
        w, d = r["wait"]["ttfs_ms"], r["interrupt"]["ttfs_ms"]
        entry = seen.setdefault(prompt_key(r["prompt"]), {"indices": [], "saved": []})
        entry["indices"].append(r["index"])
        if w is not None and d is not None:
            entry["saved"].append(w - d)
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
