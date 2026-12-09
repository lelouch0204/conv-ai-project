"""Controlled A + B interference test on one shared vLLM engine.

User A finishes speaking at a fixed time and is served in ``wait`` mode, so A's
own GPU work is identical in every configuration. K background users (B) are
mid-speech for A's whole response and do one of:

  alone        no B users
  check        B verifies its draft against each newer partial, never extends
               (prefill-only background work)
  check_write  B runs PredGen-Greedy (verify + extend; decode as well)
  wait         B never drafts (baseline for --full)
  onchange     PredGen that verifies only when B's transcript changed

A's TTFS, completion time and the duration of the engine steps during A's
response are compared against A alone.

With --full the replay continues until every B has its answer too, and each
drafting config is compared with the same people in B=wait (nobody drafts):
A's loss, each B's gain, and the mean TTFS over everyone. This is a controlled
overlap pattern (all B start together, long prompts, B finals close together),
not the average case; the Poisson runs are the average case.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean, median

from PredGen.multi_user import (
    PROMPT_RECORDS, MultiUserReplay, Settings, Turn, first_sentence,
)
from PredGen.vllm_predgen import PredGenEngine

B_MODES = {"check": "check", "check_write": "interrupt", "wait": "wait",
           "onchange": "onchange"}


def scenario(a_prompt: str, a_index: int, b_prompts: list[tuple[int, str]], b_mode: str | None,
             settings: Settings, lead_seconds: float) -> list[Turn]:
    """A ends speaking at ``t_a``; each B starts ``lead_seconds`` earlier."""
    cps = settings.chars_per_minute / 60
    a_duration = len(a_prompt) / cps
    t_a = max(a_duration, lead_seconds) + 1.0
    turns = [Turn(key=f"A-p{a_index}", prompt_index=a_index, prompt=a_prompt, user=0,
                  mode="wait", arrival=t_a - a_duration, input_end=t_a)]
    for k, (index, prompt) in enumerate(b_prompts if b_mode else []):
        arrival = t_a - lead_seconds
        turns.append(Turn(key=f"B{k}-p{index}", prompt_index=index, prompt=prompt, user=k + 1,
                          mode=B_MODES[b_mode], arrival=arrival,
                          input_end=arrival + len(prompt) / cps))
    return turns


def run_config(engine, turns: list[Turn], settings: Settings, full: bool = False,
               steps_out=None, run_id: str = "") -> dict:
    engine.reset_prefix_cache()
    replay = MultiUserReplay(engine, turns, settings)
    a = turns[0]
    if full:
        replay.run()  # every B gets its answer too
    else:
        replay.run(until=lambda: a.phase == "done")  # B's later behaviour cannot affect A
    window = [s for s in replay.step_log if a.input_end <= s["t"] < a.done_time]
    if steps_out is not None:
        for s in window:  # A's response window only
            steps_out.write(json.dumps({"run": run_id, "a_key": a.key, **s}) + "\n")
    b_still_speaking = all(t.input_end > a.done_time for t in turns[1:])
    kinds: dict[str, float] = {}
    for s in window:
        for kind, n in s["kinds"].items():
            kinds[kind] = kinds.get(kind, 0) + n / len(window)
    return {
        "a_ttfs_ms": None if a.ttfs is None else (a.ttfs - a.input_end) * 1000,
        "a_completion_ms": (a.done_time - a.input_end) * 1000,
        "a_response_tokens": a.response,
        "steps_in_window": len(window),
        "mean_step_ms": mean(s["step_ms"] for s in window) if window else None,
        "mean_tick_ms": mean(s["tick_ms"] for s in window) if window else None,
        "mean_requests_by_kind": kinds,
        "b_speaking_throughout": b_still_speaking,
        "b_keys": [t.key for t in turns[1:]],
        "b_ttfs_ms": [None if t.ttfs is None else (t.ttfs - t.input_end) * 1000
                      for t in turns[1:]] if full else [],
        "b_completion_ms": [None if t.done_time is None else (t.done_time - t.input_end) * 1000
                            for t in turns[1:]] if full else [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--a-prompts", type=int, default=10, help="Number of A prompts")
    parser.add_argument("--b-counts", default="1,2,4")
    parser.add_argument("--b-modes", default="check,check_write")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--lead-seconds", type=float, default=12.0,
                        help="B starts speaking this long before A finishes")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--save-steps", action="store_true",
                        help="Write every step of A's response window to <output>.steps.jsonl")
    parser.add_argument("--full", action="store_true",
                        help="Run until every B is answered; compare against B=wait")
    args = parser.parse_args()

    settings = Settings(max_new_tokens=args.max_new_tokens)
    cps = settings.chars_per_minute / 60
    b_counts = [int(x) for x in args.b_counts.split(",")]
    b_modes = [m.strip() for m in args.b_modes.split(",")]
    if not set(b_modes) <= set(B_MODES):
        parser.error(f"--b-modes must be from {sorted(B_MODES)}")
    if args.full and "wait" not in b_modes:
        b_modes = ["wait"] + b_modes  # the no-drafting reference for the ledger

    prompts = [r["prompt"] for r in json.loads(PROMPT_RECORDS.read_bytes())["all_responses"]]
    # A: ordinary prompts (2-30 s of speech). B: long prompts so B is still
    # speaking well after A's response ends; capped to avoid the 2,560-char outlier.
    a_pool = [(i, p) for i, p in enumerate(prompts) if 2 <= len(p) / cps <= 30][: args.a_prompts]
    b_pool = sorted(
        [(i, p) for i, p in enumerate(prompts) if len(p) / cps >= args.lead_seconds + 30
         and len(p) <= 1500],
        key=lambda x: len(x[1]),
    )
    if len(b_pool) < max(b_counts):
        parser.error(f"only {len(b_pool)} long prompts available for B users")

    configs = [("alone", 0)] + [(m, k) for m in b_modes for k in b_counts]
    engine = PredGenEngine(model_name=args.model, dtype=args.dtype, max_model_len=4096)

    steps_out = (args.output.with_suffix(".steps.jsonl").open("x", encoding="utf-8")
                 if args.save_steps else None)
    with args.output.open("x", encoding="utf-8") as out:
        def save(record: dict) -> None:
            out.write(json.dumps(record) + "\n")
            out.flush()

        save({"type": "config", **{k: str(v) if isinstance(v, Path) else v
                                   for k, v in vars(args).items()},
              "settings": vars(settings), "a_prompt_indices": [i for i, _ in a_pool],
              "b_prompt_indices": [i for i, _ in b_pool[: max(b_counts)]],
              "vllm_version": version("vllm")})

        # Warm up every configuration type once.
        warm = Settings(max_new_tokens=32)
        for mode, k in [("alone", 0)] + [(m, 1) for m in b_modes]:
            run_config(engine, scenario(a_pool[0][1], a_pool[0][0], b_pool[:k],
                                        None if mode == "alone" else mode, warm,
                                        args.lead_seconds), warm, full=args.full)

        rows = []
        for rep in range(args.reps):
            for a_index, a_prompt in a_pool:
                # Rotate configuration order to spread any drift over time.
                shift = (rep + a_index) % len(configs)
                for mode, k in configs[shift:] + configs[:shift]:
                    turns = scenario(a_prompt, a_index, b_pool[:k],
                                     None if mode == "alone" else mode, settings,
                                     args.lead_seconds)
                    row = {"type": "run", "rep": rep, "a_index": a_index, "b_mode": mode,
                           "b_count": k, **run_config(
                               engine, turns, settings, full=args.full, steps_out=steps_out,
                               run_id=f"{rep}-{a_index}-{mode}-{k}")}
                    save(row)
                    rows.append(row)
            print(f"rep {rep + 1}/{args.reps} done", flush=True)

        # Compare every run with A alone (same prompt, same rep).
        alone = {(r["rep"], r["a_index"]): r for r in rows if r["b_mode"] == "alone"}
        summary = []
        for mode, k in configs:
            group = [r for r in rows if r["b_mode"] == mode and r["b_count"] == k]
            deltas, fs_mismatch, full_mismatch = [], 0, 0
            for r in group:
                ref = alone[(r["rep"], r["a_index"])]
                full_mismatch += r["a_response_tokens"] != ref["a_response_tokens"]
                a_fs = first_sentence(r["a_response_tokens"], engine.tokens_to_text)
                ref_fs = first_sentence(ref["a_response_tokens"], engine.tokens_to_text)
                fs_mismatch += a_fs != ref_fs
                if r["a_ttfs_ms"] is not None and ref["a_ttfs_ms"] is not None:
                    deltas.append(r["a_ttfs_ms"] - ref["a_ttfs_ms"])
            ttfs = [r["a_ttfs_ms"] for r in group if r["a_ttfs_ms"] is not None]
            line = {
                "type": "summary", "b_mode": mode, "b_count": k, "runs": len(group),
                "a_ttfs_ms_mean": mean(ttfs), "a_ttfs_ms_median": median(ttfs),
                "a_ttfs_added_ms_mean": mean(deltas) if deltas else 0.0,
                "a_ttfs_added_ms_median": median(deltas) if deltas else 0.0,
                "a_completion_ms_mean": mean(r["a_completion_ms"] for r in group),
                "mean_step_ms": mean(r["mean_step_ms"] for r in group if r["mean_step_ms"]),
                "mean_tick_ms": mean(r["mean_tick_ms"] for r in group if r["mean_tick_ms"]),
                "first_sentence_mismatches": fs_mismatch,
                "full_response_mismatches": full_mismatch,
                "b_speaking_throughout": all(r["b_speaking_throughout"] for r in group),
            }
            save(line)
            summary.append(line)

    if args.full:
        ledger = full_ledger(rows, b_modes, b_counts)
        with args.output.open("a", encoding="utf-8") as out:
            for line in ledger:
                out.write(json.dumps(line) + "\n")
        print_ledger(ledger)

    print(f"\n{'config':14s} {'K':>2s} {'A TTFS mean':>12s} {'added mean':>11s} "
          f"{'added med':>10s} {'step ms':>8s} {'tick ms':>8s} {'A done ms':>10s}")
    for s in summary:
        print(f"{s['b_mode']:14s} {s['b_count']:2d} {s['a_ttfs_ms_mean']:12.0f} "
              f"{s['a_ttfs_added_ms_mean']:11.0f} {s['a_ttfs_added_ms_median']:10.0f} "
              f"{s['mean_step_ms']:8.1f} {s['mean_tick_ms']:8.1f} "
              f"{s['a_completion_ms_mean']:10.0f}")
    return 0


def full_ledger(rows: list[dict], b_modes: list[str], b_counts: list[int]) -> list[dict]:
    """Each drafting config vs the same people with B=wait (same prompt, rep, K)."""
    ref = {(r["rep"], r["a_index"], r["b_count"]): r for r in rows if r["b_mode"] == "wait"}
    out = []
    for mode in b_modes:
        if mode == "wait":
            continue
        for k in b_counts:
            a_loss, b_gain, sys_wait, sys_draft, net = [], [], [], [], []
            for r in rows:
                if r["b_mode"] != mode or r["b_count"] != k:
                    continue
                w = ref.get((r["rep"], r["a_index"], k))
                if w is None or r["a_ttfs_ms"] is None or w["a_ttfs_ms"] is None:
                    continue
                pairs = [(x, y) for x, y in zip(r["b_ttfs_ms"], w["b_ttfs_ms"])
                         if x is not None and y is not None]
                loss = r["a_ttfs_ms"] - w["a_ttfs_ms"]
                gains = [y - x for x, y in pairs]
                a_loss.append(loss)
                b_gain.extend(gains)
                net.append(sum(gains) - loss)  # total ms saved across everyone in the run
                sys_draft.append(mean([r["a_ttfs_ms"]] + [x for x, _ in pairs]))
                sys_wait.append(mean([w["a_ttfs_ms"]] + [y for _, y in pairs]))
            if not a_loss:
                continue
            out.append({
                "type": "ledger", "b_mode": mode, "b_count": k, "runs": len(a_loss),
                "a_ttfs_added_ms_mean": mean(a_loss),
                "b_ttfs_saved_ms_mean": mean(b_gain) if b_gain else 0.0,
                "b_ttfs_saved_ms_median": median(b_gain) if b_gain else 0.0,
                "net_saved_ms_per_run_mean": mean(net),
                "everyone_ttfs_ms_mean_wait": mean(sys_wait),
                "everyone_ttfs_ms_mean_draft": mean(sys_draft),
            })
    return out


def print_ledger(ledger: list[dict]) -> None:
    print("\nFull ledger vs the same people with nobody drafting (B=wait):")
    print(f"{'config':14s} {'K':>2s} {'A loses':>8s} {'each B saves':>13s} {'B med':>6s} "
          f"{'net/run':>8s} {'everyone wait':>14s} {'everyone draft':>15s}")
    for x in ledger:
        print(f"{x['b_mode']:14s} {x['b_count']:2d} {x['a_ttfs_added_ms_mean']:8.0f} "
              f"{x['b_ttfs_saved_ms_mean']:13.0f} {x['b_ttfs_saved_ms_median']:6.0f} "
              f"{x['net_saved_ms_per_run_mean']:8.0f} {x['everyone_ttfs_ms_mean_wait']:14.0f} "
              f"{x['everyone_ttfs_ms_mean_draft']:15.0f}")


if __name__ == "__main__":
    raise SystemExit(main())
