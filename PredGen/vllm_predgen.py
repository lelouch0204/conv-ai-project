"""Single-conversation PredGen-Greedy replay using vLLM's offline engine.

Modes:
  wait       generate only after the full input arrives (non-speculative baseline)
  draft      PredGen-Greedy: draft blocks run to completion, even past input end
  interrupt  PredGen-Greedy plus self-interrupt: a draft block that is still
             running when the input ends is aborted, and the tokens it produced
             so far become the candidate for the final verification
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import math
import time
from collections.abc import Callable, Iterator
from typing import Any
from uuid import uuid4

from src.engine.base import find_first_sentence_token_index
from src.engine.vllm_engine import VLLMEngine


SYSTEM_MESSAGE = (
    "You are a helpful assistant. The instruction given by user may be truncated. "
    "In this case, you should give answers based on your best guesses of the "
    "incomplete instruction. Do not complain about incomplete prompts. "
)


@dataclass
class Update:
    tokens: list[int]
    accepted: int
    next_token: int | None
    verification_ms: float
    continuation_ms: float
    verification_metrics: dict | None = None
    continuation_metrics: dict | None = None
    interrupted: bool = False


class PredGenEngine(VLLMEngine):
    """Share the harness's rank-1 verifier and use multi-token continuations."""

    def _stream_answer(self, prompt_ids: list[int], budget: int) -> Iterator[Any]:
        """Observe incremental output from one ongoing vLLM request.

        Closing the generator before the request finishes aborts the request,
        so vLLM stops computing it at the next engine step.
        """
        engine = self.llm.llm_engine
        request_id = f"predgen-answer-{uuid4().hex}"
        engine.add_request(
            request_id, {"prompt_token_ids": prompt_ids},
            self._greedy_params(max_tokens=budget),
        )
        finished = False
        try:
            while engine.has_unfinished_requests():
                for output in engine.step():
                    if output.request_id == request_id:
                        finished = bool(getattr(output, "finished", False))
                        yield output
            finished = True
        finally:
            if not finished:
                engine.abort_request([request_id])

    def update(
        self,
        history: list[dict[str, str]],
        text: str,
        candidate: list[int],
        output_limit: int,
        continuation_limit: int,
        *,
        observe_answer: Callable[[list[int]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Update:
        """Verify ``candidate`` against ``text`` and extend it.

        ``should_stop`` (interrupt mode, partial input only) is polled after
        every engine step of the extension; when it returns True the request
        is aborted and the tokens generated so far are returned. They are an
        unverified candidate like any other draft and are checked by the next
        call's verification.
        """
        prompt_ids = self._format_prompt_ids(history, text)
        prefix = []
        accepted = 0
        next_token = None
        verification_ms = 0.0
        verification_metrics = None
        if candidate:
            result, state = self.verify_and_prefill_final(
                "predgen", history, text, candidate, max_new_tokens=output_limit,
                reuse_prompt_cache=True,
            )
            prefix = state.generated_tokens
            accepted = result.accepted_count
            next_token = result.bonus_token
            verification_ms = result.prefill_time_ms
            verification_metrics = result.request_metrics
            if observe_answer is not None:
                observe_answer(prefix)
            if state.finished:
                return Update(prefix, accepted, next_token, verification_ms, 0.0, verification_metrics)

        budget = min(continuation_limit, output_limit - len(prefix))
        if budget == 0:
            return Update(prefix, accepted, next_token, verification_ms, 0.0, verification_metrics)

        # Supply only the verified prefix. The rejected suffix belongs to the
        # completed scoring request and never enters this continuation.
        interrupted = False
        if should_stop is not None and should_stop():
            # The input ended during verification: skip the extension.
            return Update(prefix, accepted, next_token, verification_ms, 0.0,
                          verification_metrics, interrupted=True)
        if should_stop is not None:
            started = time.perf_counter()
            generated = []
            output = None
            stream = self._stream_answer(prompt_ids + prefix, budget)
            try:
                for output in stream:
                    generated = list(output.outputs[0].token_ids)
                    if should_stop():
                        interrupted = not getattr(output, "finished", False)
                        break
            finally:
                stream.close()  # aborts the request if it is still running
            elapsed_ms = (time.perf_counter() - started) * 1000
        elif observe_answer is None:
            outputs, elapsed_ms = self._timed_generate(
                [{"prompt_token_ids": prompt_ids + prefix}],
                self._greedy_params(max_tokens=budget),
            )
            output = outputs[0]
            generated = list(output.outputs[0].token_ids)
        else:
            started = time.perf_counter()
            generated = []
            output = None
            for output in self._stream_answer(prompt_ids + prefix, budget):
                generated = list(output.outputs[0].token_ids)
                observe_answer(prefix + generated)
            elapsed_ms = (time.perf_counter() - started) * 1000
            if output is None:
                raise RuntimeError("vLLM returned no output for the final request.")
        if output is None:
            raise RuntimeError("vLLM returned no output for the draft request.")
        for index, token in enumerate(generated):
            if token in self.stop_token_ids:
                generated = generated[:index]
                break
        return Update(
            prefix + generated, accepted, next_token, verification_ms, elapsed_ms,
            verification_metrics,
            self._request_metrics(output) if self.collect_request_metrics else None,
            interrupted,
        )


MODES = ("wait", "draft", "interrupt")


def replay(
    engine: PredGenEngine,
    prompt: str,
    *,
    chars_per_minute: float = 600,
    start_seconds: float = 5,
    initial_tokens: int = 30,
    update_tokens: int = 10,
    max_new_tokens: int = 128,
    mode: str = "draft",
    validate_reference: bool = True,
    clock=time.perf_counter,
) -> dict:
    """Advance the simulated input clock by each measured update duration."""
    if not prompt.strip():
        raise ValueError("Provide a nonempty prompt.")
    if not math.isfinite(chars_per_minute) or chars_per_minute <= 0:
        raise ValueError("The character rate must be positive and finite.")
    if not math.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("The start time must be nonnegative and finite.")
    if min(initial_tokens, update_tokens, max_new_tokens) < 1:
        raise ValueError("Token budgets must be positive.")
    if mode not in MODES:
        raise ValueError(f"Mode must be one of {MODES}.")

    history = [{"role": "system", "content": SYSTEM_MESSAGE}]
    chars_per_second = chars_per_minute / 60
    input_end = len(prompt) / chars_per_second
    now = input_end if mode == "wait" else min(start_seconds, input_end)
    candidate = []
    trace = []
    ttfs_ms = None
    checked_tokens = 0
    while True:
        final = now >= input_end
        if final:
            partial = prompt
        else:
            words = prompt[: int(now * chars_per_second)].split()
            partial = " ".join(words[:-1])

        budget = max_new_tokens if final else initial_tokens if not trace else update_tokens
        start = clock()

        def observe_answer(tokens: list[int]) -> None:
            nonlocal ttfs_ms, checked_tokens
            if ttfs_ms is not None or not tokens:
                return
            # Preserve the shared punctuation rule without treating the token
            # cap or full response completion as a sentence boundary.
            if find_first_sentence_token_index(
                tokens, engine.tokens_to_text, min_tokens=1,
                fallback_tokens=len(tokens) + 1, start_index=checked_tokens,
            ) is not None:
                ttfs_ms = (now - input_end + clock() - start) * 1000
            checked_tokens = len(tokens)

        def input_ended() -> bool:
            # Simulated time at this instant, on the same clock as `now`.
            return now + clock() - start >= input_end

        update = engine.update(
            history, partial, candidate, max_new_tokens, budget,
            observe_answer=observe_answer if final else None,
            should_stop=input_ended if mode == "interrupt" and not final else None,
        )
        elapsed = clock() - start
        trace.append({
            "input_seconds": now,
            "final": final,
            "transcript": partial,
            "candidate_before": candidate,
            "elapsed_ms": elapsed * 1000,
            **asdict(update),
        })
        candidate = update.tokens
        now += elapsed
        if final:
            break

    # Keep the independent reference outside all replay timings.
    reference = None
    if validate_reference:
        engine.reset_prefix_cache()
        reference = engine.generate_greedy_reference(history, prompt, max_new_tokens)
    return {
        "mode": mode,
        "input_end_seconds": input_end,
        "final_poll_delay_ms": (trace[-1]["input_seconds"] - input_end) * 1000,
        "ttfs_ms": ttfs_ms,
        "post_input_completion_ms": (now - input_end) * 1000,
        "response": engine.tokens_to_text(candidate),
        "response_tokens": candidate,
        "reference_tokens": reference,
        "matches_greedy_reference": candidate == reference if reference is not None else None,
        "updates": trace,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--mode", choices=MODES, default="draft")
    parser.add_argument("--chars-per-minute", type=float, default=600)
    parser.add_argument("--start-seconds", type=float, default=5)
    parser.add_argument("--initial-tokens", type=int, default=30)
    parser.add_argument("--update-tokens", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    engine = PredGenEngine(
        model_name=args.model, dtype=args.dtype, revision=args.revision
    )
    result = replay(
        engine, args.prompt,
        chars_per_minute=args.chars_per_minute,
        start_seconds=args.start_seconds,
        initial_tokens=args.initial_tokens,
        update_tokens=args.update_tokens,
        max_new_tokens=args.max_new_tokens,
        mode=args.mode,
    )
    result["config"] = {**vars(args), "vllm_version": version("vllm")}
    print(json.dumps(result, indent=2))
    return 0 if result["matches_greedy_reference"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
