"""Reproduce every number in the paper from the run logs in results/.

Usage (from the submission root, plain Python 3, no GPU):
    python analysis/make_tables.py            # all sections
    python analysis/make_tables.py table1     # one section

Sections: single_user, run0, interference, h100_nondrafting,
table1, table2, readiness_breakdown, livekit_cost, equivalence, uncertainty.
The per-step split in Section 5.2 comes from:
    python -m PredGen.analyze_ab_steps results/interference/ab-full-a10-r2-20261202-042531-7476523.jsonl
"""

from __future__ import annotations

import glob
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def rows(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def files(pattern):
    if isinstance(pattern, (tuple, list)):
        combined = {p for part in pattern for p in files(part)}
        return sorted(combined, key=lambda p: int(p.split("poisson-r")[1].split("-")[0]))
    return sorted((p for p in glob.glob(str(RES / pattern)) if not p.endswith(".steps.jsonl")),
                  key=lambda p: int(p.split("poisson-r")[1].split("-")[0]) if "poisson-r" in p else 0)


def pct(v, q):
    """Percentile used in the tables: element at index floor(q * n)."""
    v = sorted(x for x in v if x is not None)
    return v[min(len(v) - 1, int(q * len(v)))]


def nearest(v, q):
    """Nearest-rank percentile used for the millisecond deltas."""
    v = sorted(x for x in v if x is not None)
    return v[round(q * (len(v) - 1))]


def turns_by_arm(path):
    by = defaultdict(list)
    for r in rows(path):
        if r.get("type") == "turn":
            by[r["arm"]].append(r)
    summ = {r["arm"]: r for r in rows(path) if r.get("type") == "arm_summary"}
    return by, summ


def faster(by, arm):
    """(p50 %, p95 %) faster than the wait arm of the same job."""
    w = [t["ttfs_ms"] for t in by["wait"]]
    a = [t["ttfs_ms"] for t in by[arm]]
    return 100 * (1 - pct(a, .5) / pct(w, .5)), 100 * (1 - pct(a, .95) / pct(w, .95))


def policy_table(title, sweeps):
    print(f"\n{title}  (p50 / p95 % faster than No drafting; tokens drafted)")
    for name, pattern, arms in sweeps:
        print(f"  {name}")
        for path in files(pattern):
            by, summ = turns_by_arm(path)
            rate = by["wait"][0]["rate_per_min"]
            w = [t["ttfs_ms"] for t in by["wait"]]
            cells = [f"wait {pct(w, .5):.0f}/{pct(w, .95):.0f} ms"]
            for arm in arms:
                if arm in by:
                    p50, p95 = faster(by, arm)
                    display_arm = "Semantic readiness" if arm in ("readiness", "oracle") else arm
                    cells.append(f"{display_arm} {p50:.1f}/{p95:.1f} ({summ[arm]['drafted_tokens']} tok)")
            print(f"    {rate:>4g}/min: " + " | ".join(cells))


def single_user():
    p = [r for r in rows(RES / "single_user/lmsys-wait-interrupt-20261130-045912-7424151.jsonl")
         if r.get("type") == "pair"]
    w = [r["wait"]["ttfs_ms"] for r in p]
    d = [r["interrupt"]["ttfs_ms"] for r in p]
    both = [(a, b) for a, b in zip(w, d) if a and b]
    m = 1 - statistics.mean(b for _, b in both) / statistics.mean(a for a, _ in both)
    print(f"\nSingle user, LMSYS, RTX 6000: mean TTFS {100 * m:.1f}% faster; "
          f"saved p50 {nearest(w, .5) - nearest(d, .5):.0f} ms, p95 {nearest(w, .95) - nearest(d, .95):.0f} ms")
    by, _ = turns_by_arm(RES / "single_user/multi-NVIDIA_H100_80GB_HBM3-mtbench-u1-s0-20261202-192344-7493555.jsonl")
    w = statistics.mean(t["ttfs_ms"] for t in by["wait"] if t["ttfs_ms"])
    d = statistics.mean(t["ttfs_ms"] for t in by["interrupt"] if t["ttfs_ms"])
    print(f"Single user, MT-Bench, H100: mean TTFS {100 * (1 - d / w):.1f}% faster")


def run0():
    by, _ = turns_by_arm(RES / "rtx6000/run0/multi-poisson-r2-4-8-20261201-231642-7470188.jsonl")
    print("\nRun 0 (RTX 6000): Always draft p95 saved (negative = slower)")
    for rate in (2, 4, 8):
        w = [t["ttfs_ms"] for t in by["wait"] if t["rate_per_min"] == rate]
        d = [t["ttfs_ms"] for t in by["interrupt"] if t["rate_per_min"] == rate]
        print(f"  {rate}/min: p50 {pct(w, .5) - pct(d, .5):+.0f} ms, p95 {pct(w, .95) - pct(d, .95):+.0f} ms")


def interference():
    runs = [r for r in rows(RES / "interference/ab-a10-r2-20261201-230203-7470019.jsonl")
            if r.get("type") == "run"]
    alone = {(r["rep"], r["a_index"]): r for r in runs if r["b_mode"] == "alone"}
    print("\nA + B test (RTX 6000): delay added to A's TTFS vs A alone, K drafting users")
    for k in (1, 2, 4, 8):
        d = [r["a_ttfs_ms"] - alone[(r["rep"], r["a_index"])]["a_ttfs_ms"] for r in runs
             if r["b_mode"] == "check_write" and r["b_count"] == k and r["a_ttfs_ms"]
             and alone[(r["rep"], r["a_index"])]["a_ttfs_ms"]]
        print(f"  K={k}: p50 {nearest(d, .5):+.0f} ms, p95 {nearest(d, .95):+.0f} ms (n={len(d)})")


def h100_nondrafting():
    """Turns that got no draft of their own under Always draft, bucketed by
    how many other users were drafting while they waited."""
    by_bucket = defaultdict(list)
    paths = files("h100/sweepB_policies/*.jsonl") + [
        str(RES / "single_user/multi-NVIDIA_H100_80GB_HBM3-mtbench-u1-s0-20261202-192344-7493555.jsonl")]
    for path in paths:
        T = [r for r in rows(path) if r.get("type") == "turn"]
        W = {r["key"]: r for r in T if r["arm"] == "wait"}
        I = [r for r in T if r["arm"] == "interrupt"]
        for a in I:
            if a["final_candidate_len"] != 0 or not a["ttfs_ms"] or not W[a["key"]]["ttfs_ms"]:
                continue
            t0, t1 = a["input_end_s"], a["input_end_s"] + a["ttfs_ms"] / 1000
            k = sum(1 for o in I if o is not a and o["input_end_s"] > t0
                    and o["arrival_s"] + min(5, o["input_end_s"] - o["arrival_s"]) < t1)
            b = "0" if k == 0 else "1" if k == 1 else "2-3" if k <= 3 else "4-7" if k <= 7 else "8+"
            by_bucket[b].append(a["ttfs_ms"] - W[a["key"]]["ttfs_ms"])
    print("\nH100 MT-Bench: delay added to turns without a draft, by other drafters")
    for b in ("1", "2-3", "4-7", "8+"):
        v = by_bucket[b]
        print(f"  {b:>4}: p50 {nearest(v, .5):+.0f} ms, p95 {nearest(v, .95):+.0f} ms (n={len(v)})")


def table1():
    policy_table("Table 1: RTX 6000, LMSYS", [
        ("Always draft, Semantic readiness jobs", "rtx6000/sweepA_live_readiness/*.jsonl", ["interrupt", "readiness"]),
        ("Priority, Probabilistic jobs", "rtx6000/sweepB_policies/*.jsonl", ["priochange", "changegated0.25"]),
    ])


def table2():
    policy_table("Table 2: H100, MT-Bench", [
        ("Always draft jobs (16/min: earlier priority-engine job 7493605)",
         ("h100/sweepA_live_readiness/*.jsonl", "h100/sweepB_policies/*r16-*.jsonl"), ["interrupt"]),
        ("Semantic readiness jobs (author-confirmed legacy arm mapping)", "h100/oracle_offline_labels/*.jsonl", ["oracle"]),
        ("Priority, Probabilistic jobs", "h100/sweepB_policies/*.jsonl", ["priochange", "changegated0.25"]),
    ])


def readiness_breakdown():
    print("\nPer-turn breakdown (successful draft = >= 10 tokens accepted at end of speech)")
    for name, pattern, policy in (("RTX 6000", "rtx6000/sweepA_live_readiness/*.jsonl", "readiness"),
                                  ("H100 semantic readiness", "h100/oracle_offline_labels/*.jsonl", "oracle")):
        for path in files(pattern):
            by, summ = turns_by_arm(path)
            w = {t["key"]: t for t in by["wait"]}
            print(f"  {name} {by['wait'][0]['rate_per_min']:g}/min")
            for arm in ("interrupt", policy):
                if arm not in by:
                    continue
                drafted = [t for t in by[arm] if t["drafted_tokens"] > 0]
                skipped = [w[t["key"]]["ttfs_ms"] - t["ttfs_ms"] for t in by[arm]
                           if t["drafted_tokens"] == 0 and t["ttfs_ms"] and w[t["key"]]["ttfs_ms"]]
                step = summ[arm]["step_ms"]["mean"] if isinstance(summ[arm]["step_ms"], dict) else summ[arm]["step_ms"]
                display_arm = "Semantic readiness" if arm in ("readiness", "oracle") else arm
                print(f"    {display_arm:18s} drafted turns {len(drafted):3d}, "
                      f"tokens/drafted turn {statistics.median(t['drafted_tokens'] for t in drafted):5.0f}, "
                      f"successful {sum((t['final_accepted'] or 0) >= 10 for t in drafted):3d}, "
                      f"verifies {summ[arm].get('verifies')}, mean step {step:.1f} ms, "
                      f"undrafted turns median saving {statistics.median(skipped) if skipped else 0:+.0f} ms")


def livekit_cost():
    print("\nLiveKit calls per run (readiness arm)")
    for pattern in ("rtx6000/sweepA_live_readiness/*.jsonl", "h100/sweepA_live_readiness/*.jsonl"):
        for path in files(pattern):
            s = turns_by_arm(path)[1]["readiness"]["readiness"]
            print(f"  {Path(path).name[:48]}: calls {s['calls']}, service p50 {s['service_ms']['p50']:.1f} ms, "
                  f"p95 {s['service_ms']['p95']:.1f} ms, queue p95 {s['queue_ms']['p95']:.1f} ms, stale {s['stale']}")


def equivalence():
    print("\nResponses token-identical to No drafting in the same job")
    for pattern in ("rtx6000/sweepA_live_readiness/*.jsonl", "h100/sweepA_live_readiness/*.jsonl",
                    "h100/sweepB_policies/*.jsonl"):
        for path in files(pattern):
            by, _ = turns_by_arm(path)
            w = {t["key"]: t["response_tokens"] for t in by["wait"]}
            cells = [f"{arm} {sum(t['response_tokens'] == w[t['key']] for t in by[arm])}/{len(by[arm])}"
                     for arm in by if arm != "wait"]
            print(f"  {Path(path).name[:48]}: " + ", ".join(cells))


def uncertainty():
    """Conditional cluster bootstrap on pairs with identical complete outputs.

    Seed 6256; 10,000 resamples of scheduled conversations. These intervals
    describe prompt heterogeneity in one arrival schedule, not run variation.
    """
    print("\nSelection: full-output-matching paired TTFS savings, conditional 95% CI (RTX live; H100 semantic readiness)")
    for gpu, pattern, policy in [('RTX', 'rtx6000/sweepA_live_readiness/*.jsonl', 'readiness'),
                                 ('H100', 'h100/oracle_offline_labels/*.jsonl', 'oracle')]:
        for path in files(pattern):
            by, _ = turns_by_arm(path)
            wait = {t['key']: t for t in by['wait']}
            groups = defaultdict(list)
            for t in by[policy]:
                w = wait[t['key']]
                if (t['ttfs_ms'] is not None and w['ttfs_ms'] is not None
                        and t['response_tokens'] == w['response_tokens']):
                    groups[t['user']].append(w['ttfs_ms'] - t['ttfs_ms'])
            groups = list(groups.values())
            rng = random.Random(6256)
            estimates = []
            for _ in range(10000):
                sample = [groups[rng.randrange(len(groups))] for _ in groups]
                estimates.append(sum(map(sum, sample)) / sum(map(len, sample)))
            estimates.sort()
            values = [v for group in groups for v in group]
            def quantile(q):
                index = q * (len(estimates) - 1)
                lo = int(index)
                return estimates[lo] + (estimates[min(lo + 1,len(estimates)-1)] - estimates[lo]) * (index-lo)
            rate = by['wait'][0]['rate_per_min']
            print(f"  {gpu} {rate:g}/min: n={len(values)}, saved {statistics.mean(values):.1f} "
                  f"[{quantile(.025):.1f}, {quantile(.975):.1f}] ms")


def observation_counts():
    """Missing punctuation TTFS counts behind the reported H100 policy cells in Section 4."""
    print("\nH100 missing TTFS / total by policy and rate (Section 4)")
    sweeps = [
        ("Always draft", ("h100/sweepA_live_readiness/*.jsonl", "h100/sweepB_policies/*r16-*.jsonl"), "interrupt"),
        ("Priority", "h100/sweepB_policies/*.jsonl", "priochange"),
        ("Probabilistic", "h100/sweepB_policies/*.jsonl", "changegated0.25"),
        ("Semantic readiness", "h100/oracle_offline_labels/*.jsonl", "oracle")]
    for label, pattern, arm in sweeps:
        for path in files(pattern):
            by, _ = turns_by_arm(path)
            n = len(by[arm])
            missing = sum(t['ttfs_ms'] is None for t in by[arm])
            wait_missing = sum(t['ttfs_ms'] is None for t in by['wait'])
            rate = by['wait'][0]['rate_per_min']
            print(f"  {label} {rate:g}/min: {missing}/{n} missing; wait {wait_missing}/{len(by['wait'])} missing")


SECTIONS = {f.__name__: f for f in (single_user, run0, interference, h100_nondrafting,
                                     table1, table2, readiness_breakdown, livekit_cost, equivalence, uncertainty, observation_counts)}

if __name__ == "__main__":
    for name in sys.argv[1:] or SECTIONS:
        SECTIONS[name]()
