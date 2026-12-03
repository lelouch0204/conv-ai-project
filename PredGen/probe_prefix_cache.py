"""Probe how vLLM's prefix cache treats the request patterns PredGen uses.

Each case resets the prefix cache, sends a short sequence of requests built from
exact token IDs, and prints how many prompt tokens vLLM served from the cache
(`num_cached_tokens`) next to the most it could have reused.

Usage (on a GPU node):
    uv run --no-sync python -m PredGen.probe_prefix_cache
"""

from __future__ import annotations

import argparse

from PredGen.vllm_predgen import SYSTEM_MESSAGE, PredGenEngine

TEXT = (
    "I am planning a two week trip through Japan in the spring and would like "
    "advice on which cities to visit, how to get between them by train, what "
    "kind of budget to expect for food and lodging, and which neighborhoods "
    "are best for someone who enjoys quiet walks, small museums and local food."
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dtype", default="float16")
    args = parser.parse_args()

    engine = PredGenEngine(model_name=args.model, dtype=args.dtype, collect_request_metrics=True)
    llm = engine.llm
    try:
        block = llm.llm_engine.vllm_config.cache_config.block_size
    except AttributeError:
        block = 16
    print(f"block_size={block}")

    def full_blocks(n: int) -> int:
        return (n // block) * block

    history = [{"role": "system", "content": SYSTEM_MESSAGE}]
    prompt = engine._format_prompt_ids(history, TEXT)
    short = engine._format_prompt_ids(history, " ".join(TEXT.split()[:-6]))
    system_only = engine._format_prompt_ids(history, "")
    shared = next((i for i, (a, b) in enumerate(zip(short, prompt)) if a != b), len(short))
    print(f"prompt={len(prompt)} tokens, shorter transcript={len(short)}, "
          f"system+template={len(system_only)}\n")

    def send(ids: list[int], *, max_tokens: int = 1, verify_from: int | None = None):
        if verify_from is None:
            params = engine._greedy_params(max_tokens=max_tokens)
        else:
            params = engine.verification_params(verify_from, len(ids) - verify_from)
        out = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
        return out.num_cached_tokens, list(out.outputs[0].token_ids)

    rows = []

    def case(name: str, steps) -> None:
        engine.reset_prefix_cache()
        for label, ids, expect, kwargs in steps(send):
            cached, _ = send(ids, **kwargs)
            ok = "OK " if cached == expect else "LOW" if cached < expect else "HIGH"
            rows.append((name, label, len(ids), expect, cached, ok))

    # Generated tokens used by several cases.
    engine.reset_prefix_cache()
    _, gen = send(prompt, max_tokens=40)
    cand = gen[:30]

    case("A identical plain", lambda s: [
        ("1st", prompt, 0, {}),
        ("2nd same", prompt, full_blocks(len(prompt) - 1), {}),
    ])
    case("B prefix then longer", lambda s: [
        ("P", prompt, 0, {}),
        ("P+cand", prompt + cand, full_blocks(len(prompt)), {}),
    ])
    case("C verify writes?", lambda s: [
        ("verify P+cand", prompt + cand, 0, {"verify_from": len(prompt)}),
        ("plain P+cand", prompt + cand, full_blocks(len(prompt + cand) - 1), {}),
    ])
    case("D verify reads?", lambda s: [
        ("plain P", prompt, 0, {}),
        ("verify P+cand", prompt + cand,
         full_blocks(len(prompt) - 1), {"verify_from": len(prompt)}),
    ])
    case("E generated tokens cached?", lambda s: [
        ("gen 40 from P", prompt, 0, {"max_tokens": 40}),
        ("P+gen[:30]+plain", prompt + cand, full_blocks(len(prompt + cand) - 1), {}),
    ])
    case("F verify twice", lambda s: [
        ("verify P+cand", prompt + cand, 0, {"verify_from": len(prompt)}),
        ("verify again", prompt + cand, full_blocks(len(prompt) - 1),
         {"verify_from": len(prompt)}),
    ])
    case("G PredGen update", lambda s: [
        # Draft on a shorter transcript, then verify on the longer one.
        ("draft gen on short", short, 0, {"max_tokens": 30}),
        ("verify long+cand", prompt + cand,
         full_blocks(min(shared, len(prompt) - 1)), {"verify_from": len(prompt)}),
        ("continuation long+prefix", prompt + cand[:10],
         full_blocks(len(prompt) + 10 - 1), {"max_tokens": 10}),
    ])

    print(f"{'case':28s} {'request':26s} {'len':>5s} {'expect':>7s} {'cached':>7s}")
    for name, label, n, expect, cached, ok in rows:
        print(f"{name:28s} {label:26s} {n:5d} {expect:7d} {cached:7d}  {ok}")
    print("\nexpect = most a correct prefix cache could reuse (full blocks of the shared "
          "prefix, never the last prompt token). For G's continuation the bound assumes "
          "the preceding verify wrote its blocks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
