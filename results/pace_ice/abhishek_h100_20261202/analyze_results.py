#!/usr/bin/env python3
"""Audit saved PredGen H100 results; no model inference or GPU is used.

Run with --tokenizer SNAPSHOT on PACE to create sentence_audit.json, then
rerun locally with that cached audit (standard library only). Percentiles use
the replay's nearest-index convention: round(q * (n - 1)).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


ARMS = ("wait", "priochange", "changegated0.25", "oracle")
ABBREVIATIONS = ("dr.", "mr.", "ms.", "mrs.", "p.m.", "a.m.", "e.g.", "i.e.")


def pct(values, quantile):
    ordered = sorted(values)
    return ordered[round(quantile * (len(ordered) - 1))]


def stats(values):
    return {"mean": mean(values), "median": median(values),
            "p90": pct(values, .9), "p95": pct(values, .95), "p99": pct(values, .99)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "raw")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "analysis.json")
    parser.add_argument("--sentence-audit", type=Path)
    parser.add_argument("--tokenizer", help="Optional pinned local tokenizer snapshot; CPU only")
    args = parser.parse_args()
    audit_path = args.sentence_audit or args.output.with_name("sentence_audit.json")
    files = sorted(p for p in (args.root / "PredGen").glob("multi-*H100*.jsonl")
                   if ".steps." not in p.name)
    assert len(files) == 4, f"Expected four result files, found {files}"
    contents = {p.name: [json.loads(line) for line in p.open()] for p in files}
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        sentence_audit = {}
        for filename, records in contents.items():
            annotations = {}
            for r in records:
                if r["type"] != "turn":
                    continue
                tokens = r["response_tokens"]
                end = None
                text = ""
                for i in range(len(tokens)):
                    text = tokenizer.decode(tokens[:i + 1], skip_special_tokens=True).strip()
                    if text.endswith((".", "?", "!")) and not text.lower().endswith(ABBREVIATIONS):
                        end = i + 1
                        break
                annotations[f"{r['arm']}:{r['key']}"] = {
                    "token_count": end, "tokens": tokens[:end] if end is not None else None,
                    "text": text if end is not None else None,
                }
            sentence_audit[filename] = {"file_sha256": digest(args.root / "PredGen" / filename),
                                        "turns": annotations}
        audit_path.write_text(json.dumps(sentence_audit, indent=2) + "\n")
    else:
        sentence_audit = json.loads(audit_path.read_text())

    result = {"percentile_method": "nearest index round(q*(n-1)); median uses statistics.median",
              "correctness_reference": "paired wait response; no independent greedy-reference run",
              "loads": [], "summary_checks_passed": True}
    for path in files:
        records = contents[path.name]
        config = next(r for r in records if r["type"] == "config")
        calibration = next(r for r in records if r["type"] == "calibration")
        summaries = {r["arm"]: r for r in records if r["type"] == "arm_summary"}
        assert set(summaries) == set(ARMS)
        by_arm = {arm: {r["key"]: r for r in records if r["type"] == "turn" and r["arm"] == arm}
                  for arm in ARMS}
        assert all(len(rows) == config["prompt_count"] == 96 for rows in by_arm.values())
        annotations = sentence_audit[path.name]
        assert annotations["file_sha256"] == digest(path), "Sentence audit input changed"
        annotations = annotations["turns"]

        def segment(arm, key):
            return annotations[f"{arm}:{key}"]["tokens"]

        keys = set(by_arm["wait"])
        assert all(set(rows) == keys for rows in by_arm.values())
        for key in keys:
            ref = by_arm["wait"][key]
            for arm in ARMS:
                r = by_arm[arm][key]
                for field in ("prompt_index", "arrival_s", "input_end_s", "input_seconds", "user"):
                    assert r[field] == ref[field], (path.name, key, arm, field)
                assert (r["ttfs_ms"] is None) == (segment(arm, key) is None)
                assert 0 <= r["final_accepted"] <= r["final_candidate_len"] <= 256

        common = sorted(key for key in keys if segment("wait", key) is not None and all(
            segment(arm, key) == segment("wait", key) for arm in ARMS))
        rate = float(config["rates"])
        job = path.stem.rsplit("-", 1)[-1]
        load = {"rate_conversations_per_minute": rate, "offered_turns_per_second": rate * 3 / 60,
                "job_id": job, "file": path.name, "sha256": digest(path),
                "config": config, "calibration": calibration, "turns_per_arm": len(keys),
                "common_sentence_matched_turns": len(common),
                "common_excluded_keys": sorted(keys - set(common)), "arms": []}
        for arm in ARMS:
            rows = list(by_arm[arm].values())
            source = summaries[arm]
            values = [r["ttfs_ms"] for r in rows if r["ttfs_ms"] is not None]
            recomputed = stats(values)
            assert source["turns"] == len(rows)
            assert source["missing_sentence"] == len(rows) - len(values)
            for key, value in source["ttfs_ms"].items():
                assert abs(recomputed[key] - value) < 1e-8, (path.name, arm, key)
            row = {"arm": arm, "reported_ttfs_ms": recomputed,
                   "common_ttfs_ms": stats([by_arm[arm][k]["ttfs_ms"] for k in common]),
                   "missing_sentence": len(rows) - len(values),
                   "missing_sentence_keys": sorted(r["key"] for r in rows if r["ttfs_ms"] is None),
                   "drafted_tokens": sum(r["drafted_tokens"] for r in rows),
                   "final_candidate_tokens": sum(r["final_candidate_len"] for r in rows),
                   "final_accepted_tokens": sum(r["final_accepted"] for r in rows),
                   "foreground_output_tokens": sum(len(r["response_tokens"]) for r in rows),
                   "gate_skips": sum(r["gate_skips"] for r in rows),
                   "verifies_skipped": sum(r["verifies_skipped"] for r in rows),
                   "mode_counts": dict(Counter(r["mode"] for r in rows)),
                   "mean_final_poll_ms": mean(r["final_poll_delay_ms"] for r in rows),
                   "mean_completion_ms": mean(r["post_input_completion_ms"] for r in rows),
                   "wall_seconds": source["wall_seconds"],
                   "virtual_makespan_s": source["virtual_makespan_s"],
                   "load_gate_busy_fraction": source["busy_fraction"],
                   "engine_steps": source["engine_steps"],
                   "step_ms": source["step_ms"], "tick_ms": source["tick_ms"],
                   "ticks_over_150ms": source["ticks_over_slow_ms"]}
            for field in ("drafted_tokens", "gate_skips", "verifies_skipped"):
                assert source[field] == row[field]
            if arm != "wait":
                full = [k for k in keys if by_arm[arm][k]["response_tokens"] != by_arm["wait"][k]["response_tokens"]]
                mismatch = [k for k in keys if segment(arm, k) is not None and
                            segment("wait", k) is not None and segment(arm, k) != segment("wait", k)]
                pairs = [k for k in keys if segment(arm, k) is not None and
                         segment(arm, k) == segment("wait", k)]
                saved = [by_arm["wait"][k]["ttfs_ms"] - by_arm[arm][k]["ttfs_ms"] for k in pairs]
                common_saved = [by_arm["wait"][k]["ttfs_ms"] - by_arm[arm][k]["ttfs_ms"] for k in common]
                check = source["vs_wait"]
                assert check["full_response_mismatches"] == len(full)
                assert check["first_sentence_mismatches"] == len(mismatch)
                assert check["pairs"] == len(pairs)
                assert abs(check["saved_ms"]["mean"] - mean(saved)) < 1e-8
                assert abs(check["saved_ms"]["median"] - median(saved)) < 1e-8
                wtl = [sum(s > 5 for s in common_saved), sum(abs(s) <= 5 for s in common_saved),
                       sum(s < -5 for s in common_saved)]
                assert [sum(s > 5 for s in saved), sum(abs(s) <= 5 for s in saved),
                        sum(s < -5 for s in saved)] == check["wins_ties_losses_5ms"]
                baseline = mean(by_arm["wait"][k]["ttfs_ms"] for k in common)
                row.update({"full_response_mismatches": len(full), "full_mismatch_keys": sorted(full),
                            "first_sentence_mismatches": len(mismatch),
                            "sentence_mismatch_examples": [{"key": k,
                                "wait_text": annotations[f"wait:{k}"]["text"],
                                "policy_text": annotations[f"{arm}:{k}"]["text"]} for k in sorted(mismatch)],
                            "matched_pairs": len(pairs), "paired_common_saved_ms": stats(common_saved),
                            "paired_common_mean_reduction_pct": mean(common_saved) / baseline * 100,
                            "paired_common_wins_ties_losses_5ms": wtl})
            load["arms"].append(row)
        # Recompute all frontend-step distributions from the raw step ledger.
        steps_by_arm = defaultdict(list)
        for line in path.with_suffix(".steps.jsonl").open():
            r = json.loads(line)
            steps_by_arm[r["arm"]].append(r)
        for row in load["arms"]:
            steps = steps_by_arm[row["arm"]]
            assert len(steps) == row["engine_steps"]
            for kind in ("step_ms", "tick_ms"):
                vals = [s[kind] for s in steps]
                for key, val in row[kind].items():
                    independent = max(vals) if key == "max" else mean(vals) if key == "mean" else pct(vals, {"p50": .5, "p99": .99}[key])
                    assert abs(independent - val) < 1e-8
            assert row["ticks_over_150ms"] == sum(s["tick_ms"] > 150 for s in steps)
        telemetry = args.root / "pace_h100" / f"job-{job}" / "gpu_telemetry.csv"
        with telemetry.open() as f:
            reader = csv.reader(f)
            next(reader)
            samples = list(reader)
        def column(index):
            return [float(s[index].strip().split()[0]) for s in samples]
        load["job_telemetry"] = {"samples": len(samples), "scope": "all available post-preflight samples, including model startup and warmup; not per arm",
                                 "mean_gpu_busy_pct": mean(column(2)),
                                 "mean_memory_activity_pct": mean(column(3)),
                                 "mean_memory_used_mib": mean(column(4)),
                                 "mean_power_watts": mean(column(5))}
        result["loads"].append(load)
    result["loads"].sort(key=lambda r: r["rate_conversations_per_minute"])
    all_rows = [row for load in result["loads"] for row in load["arms"]]
    result["totals"] = {"responses": 16 * 96, "paired_comparisons": 12 * 96,
                        "full_response_mismatches": sum(r.get("full_response_mismatches", 0) for r in all_rows),
                        "first_sentence_mismatches": sum(r.get("first_sentence_mismatches", 0) for r in all_rows),
                        "missing_sentence_responses": sum(r["missing_sentence"] for r in all_rows),
                        "matched_sentence_pairs": sum(r.get("matched_pairs", 0) for r in all_rows)}
    with (args.root / "pace_h100/slurm_accounting.psv").open() as f:
        accounting = [r for r in csv.DictReader(f, delimiter="|") if "." not in r["JobID"]]
    assert len(accounting) == 4 and all(r["State"] == "COMPLETED" and r["ExitCode"] == "0:0" for r in accounting)
    result["accounting"] = accounting
    result["totals"]["allocated_gpu_seconds"] = sum(int(r["ElapsedRaw"]) for r in accounting)
    result["totals"]["allocated_gpu_hours"] = result["totals"]["allocated_gpu_seconds"] / 3600
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["totals"], indent=2))
    print("All counts, offered schedules, latency summaries, paired checks and step statistics independently recomputed.")


if __name__ == "__main__":
    main()
