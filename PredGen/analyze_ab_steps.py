"""A's step time in the A + B test, split by what the B users were doing.

Reads <ab-run>.steps.jsonl (written with --save-steps / SAVE_STEPS=1). Every
step in it is inside A's response window. Each step is classified by the B
requests in it:

  no B work       no B request in the step
  B extending     B requests were extends only (cheap decode)
  B verify        at least one B verify of a draft below the cap
  B verify (cap)  at least one B verify of a draft at max_new_tokens (256):
                  B has stopped extending and now only verifies

Usage:
    python -m PredGen.analyze_ab_steps PredGen/ab-full-....jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

CLASSES = ("no B work", "B extending", "B verify", "B verify (cap)")


def main() -> int:
    run_path = Path(sys.argv[1])
    steps_path = run_path.with_suffix(".steps.jsonl")
    config = next(json.loads(l) for l in run_path.open() if '"type": "config"' in l)
    cap = config["settings"]["max_new_tokens"]

    ms = defaultdict(lambda: defaultdict(list))      # (mode, k) -> class -> step ms
    verify_drafts = defaultdict(list)                # (mode, k) -> draft lengths of B verifies
    for line in steps_path.open():
        s = json.loads(line)
        _, _, mode, k = s["run"].rsplit("-", 3)
        key = (mode, int(k))
        b = [r for r in s["reqs"] if not r[0].startswith("A-")]
        verifies = [r for r in b if r[1] == "verify"]
        for r in verifies:
            verify_drafts[key].append(r[4])
        if not b:
            c = "no B work"
        elif any(r[4] >= cap for r in verifies):
            c = "B verify (cap)"
        elif verifies:
            c = "B verify"
        else:
            c = "B extending"
        ms[key][c].append(s["step_ms"])

    alone = [x for c in ms.get(("alone", 0), {}).values() for x in c]
    base = mean(alone) if alone else None
    if base:
        print(f"A alone: {base:.1f} ms per step\n")
    print(f"{'config':12s} {'K':>2s} | " + " | ".join(f"{c:>18s}" for c in CLASSES)
          + " | B verifies at cap | mean verify draft")
    for (mode, k) in sorted(ms, key=lambda x: (x[0], x[1])):
        if mode == "alone":
            continue
        cells = []
        for c in CLASSES:
            v = ms[(mode, k)].get(c, [])
            if not v:
                cells.append(f"{'-':>18s}")
                continue
            extra = f" (+{mean(v) - base:.1f})" if base else ""
            cells.append(f"{len(v):5d} {mean(v):5.1f}{extra:>7s}")
        d = verify_drafts[(mode, k)]
        capped = f"{100 * sum(x >= cap for x in d) / len(d):.0f}%" if d else "-"
        avg = f"{mean(d):.0f} tok" if d else "-"
        print(f"{mode:12s} {k:2d} | " + " | ".join(cells) + f" | {capped:>17s} | {avg:>17s}")
    print("\ncells: steps, mean A step ms (+ms over A alone)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
