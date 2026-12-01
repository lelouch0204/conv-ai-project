"""Persistent vLLM continuous-batching replay backend with prefix-cached verification.

When backed by a real vLLM instance exposing ``llm.llm_engine`` (``add_request``,
``step``, ``abort_request``, ``has_unfinished_requests``), ``VLLMEngine`` keeps active
decode sequences resident across steps and aborts paused/canceled/evicted requests
explicitly. For lightweight unit-test stubs that only implement ``llm.generate()``,
it falls back to batched one-token ``generate()`` calls. Prompt scoring and generation
can still differ numerically on fp16 hardware; validate outputs before interpreting a
run as a greedy-equivalent latency comparison.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.engine.base import (
    ActiveSequenceState,
    BaseLLMEngine,
    PendingPrefill,
    VerificationResult,
)


@dataclass
class _VLLMBackendState:
    context_ids: List[int]
    max_new_tokens: int
    engine_req_id: Optional[str] = None
    engine_emitted_count: int = 0


class VLLMEngine(BaseLLMEngine):
    """Single-GPU serving engine backed by vLLM with Automatic Prefix Caching."""

    def __init__(
        self,
        model_name: str = "microsoft/Phi-4-mini-instruct",
        dtype: str = "bfloat16",
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 4096,
        llm: Any = None,
        sampling_params_cls: Any = None,
        revision: Optional[str] = None,
        collect_request_metrics: bool = False,
        max_num_batched_tokens: int = 512,
        max_num_seqs: int = 8,
    ) -> None:
        if llm is None or sampling_params_cls is None:
            from vllm import LLM, SamplingParams

            if sampling_params_cls is None:
                sampling_params_cls = SamplingParams
            if llm is None:
                llm = LLM(
                    model=model_name,
                    dtype=dtype,
                    enable_prefix_caching=True,
                    gpu_memory_utilization=gpu_memory_utilization,
                    max_model_len=max_model_len,
                    revision=revision,
                    tokenizer_revision=revision,
                    generation_config="vllm",
                    disable_log_stats=not collect_request_metrics,
                    enable_chunked_prefill=True,
                    max_num_batched_tokens=max_num_batched_tokens,
                    max_num_seqs=max_num_seqs,
                )

        self.llm = llm
        self.collect_request_metrics = collect_request_metrics
        self._sampling_params_cls = sampling_params_cls
        self.tokenizer = self.llm.get_tokenizer()
        self.eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        self.stop_token_ids: Set[int] = self._collect_stop_token_ids()
        self._engine_req_counter: int = 0
        self._active_engine_reqs: Dict[str, ActiveSequenceState] = {}
        self._pending_engine_reqs: Dict[str, PendingPrefill] = {}

    @property
    def supports_batch_prefill(self) -> bool:
        return self._has_persistent_engine()

    def estimate_prompt_tokens(self, history: Sequence[Dict[str, str]], text: str) -> int:
        return len(self._format_prompt_ids(history, text))

    def needs_resume_prefill(self, seq: ActiveSequenceState) -> bool:
        return seq.backend_state.engine_req_id is None and not seq.finished

    def _has_persistent_engine(self) -> bool:
        engine_obj = getattr(self.llm, "llm_engine", None)
        return bool(
            engine_obj is not None
            and callable(getattr(engine_obj, "add_request", None))
            and callable(getattr(engine_obj, "step", None))
            and callable(getattr(engine_obj, "abort_request", None))
            and callable(getattr(engine_obj, "has_unfinished_requests", None))
        )

    def _next_engine_req_id(self) -> str:
        self._engine_req_counter += 1
        return f"vllm-req-{self._engine_req_counter}"

    def _abort_engine_req_ids(self, req_ids: Sequence[str]) -> None:
        ids = [rid for rid in req_ids if rid]
        if not ids:
            return
        for rid in ids:
            seq = self._active_engine_reqs.pop(rid, None)
            if seq is not None and isinstance(seq.backend_state, _VLLMBackendState):
                seq.backend_state.engine_req_id = None
                seq.backend_state.engine_emitted_count = 0
        if self._has_persistent_engine():
            self.llm.llm_engine.abort_request(ids)

    def _abort_all_engine_requests(self) -> None:
        if self._active_engine_reqs:
            self._abort_engine_req_ids(list(self._active_engine_reqs.keys()))
        for pending in list(self._pending_engine_reqs.values()):
            self.cancel_prefill(pending)

    def release_sequence(self, seq: Optional[ActiveSequenceState]) -> None:
        if seq is None or not isinstance(seq.backend_state, _VLLMBackendState):
            return
        rid = seq.backend_state.engine_req_id
        if rid is not None:
            self._abort_engine_req_ids([rid])

    def _greedy_params(self, max_tokens: int, **kwargs: Any) -> Any:
        """Keep sampling identical to raw argmax prompt scoring."""
        return self._sampling_params_cls(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            min_p=0.0,
            repetition_penalty=1.0,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            stop_token_ids=sorted(self.stop_token_ids),
            max_tokens=max_tokens,
            **kwargs,
        )

    def reset_prefix_cache(self) -> None:
        self._abort_all_engine_requests()
        reset = getattr(self.llm, "reset_prefix_cache", None)
        if reset is None:
            reset = getattr(getattr(self.llm, "llm_engine", None), "reset_prefix_cache", None)
        if reset is None:
            raise RuntimeError("This vLLM version cannot reset prefix caches for paired runs.")
        if reset() is False:
            raise RuntimeError("vLLM prefix cache reset failed; refusing a cache-biased run.")

    def _collect_stop_token_ids(self) -> Set[int]:
        stop_ids: Set[int] = set()
        if self.eos_token_id is not None:
            stop_ids.add(int(self.eos_token_id))

        # Inspect HuggingFace / generation configs on vLLM if exposed
        engine_obj = getattr(self.llm, "llm_engine", None)
        model_cfg = getattr(engine_obj, "model_config", None)
        for cfg in (
            getattr(model_cfg, "hf_config", None),
            getattr(model_cfg, "generation_config", None),
        ):
            eos_val = getattr(cfg, "eos_token_id", None)
            if isinstance(eos_val, int):
                stop_ids.add(eos_val)
            elif isinstance(eos_val, (list, tuple, set)):
                stop_ids.update(int(x) for x in eos_val if isinstance(x, int))

        # Collect standard chat turn-end tokens if present in tokenizer vocabulary
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if hasattr(self.tokenizer, "convert_tokens_to_ids"):
            for tok_str in ("<|end|>", "<|eot_id|>", "<|im_end|>", "<|endoftext|>", "</s>"):
                tid = self.tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    stop_ids.add(tid)
        return stop_ids

    def _format_prompt_ids(
        self,
        history: Sequence[Dict[str, str]],
        text: str,
    ) -> List[int]:
        messages = [dict(m) for m in history] + [{"role": "user", "content": text}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return list(self.tokenizer.encode(rendered, add_special_tokens=False))
        joined = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        return list(self.tokenizer.encode(joined, add_special_tokens=True))

    def _timed_generate(
        self,
        prompts: Sequence[Dict[str, Any]],
        sampling_params: Any,
    ) -> Tuple[List[Any], float]:
        t0 = time.perf_counter()
        outputs = self.llm.generate(list(prompts), sampling_params, use_tqdm=False)
        return list(outputs), (time.perf_counter() - t0) * 1000.0

    def _run_single_request(
        self,
        prompt_ids: Sequence[int],
        sampling_params: Any,
    ) -> Tuple[Any, float]:
        """Run one standalone request, using ``llm_engine`` when persistent mode is active."""
        if not self._has_persistent_engine():
            outputs, elapsed_ms = self._timed_generate(
                [{"prompt_token_ids": list(prompt_ids)}], sampling_params
            )
            return outputs[0], elapsed_ms

        self._abort_all_engine_requests()
        llm_engine = self.llm.llm_engine
        rid = self._next_engine_req_id()
        req_out: Any = None
        t0 = time.perf_counter()
        llm_engine.add_request(rid, {"prompt_token_ids": list(prompt_ids)}, sampling_params)
        try:
            while llm_engine.has_unfinished_requests():
                for out in llm_engine.step():
                    if getattr(out, "request_id", None) == rid:
                        req_out = out
                        if getattr(out, "finished", False):
                            elapsed_ms = (time.perf_counter() - t0) * 1000.0
                            return req_out, elapsed_ms
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if req_out is None:
                raise RuntimeError(f"vLLM llm_engine produced no output for request {rid}.")
            return req_out, elapsed_ms
        except Exception:
            llm_engine.abort_request([rid])
            raise

    @staticmethod
    def _request_metrics(output: Any) -> Dict[str, Any]:
        stats = getattr(output, "metrics", None)

        def elapsed_ms(start: str, end: str) -> Optional[float]:
            first = getattr(stats, start, None)
            last = getattr(stats, end, None)
            if first is None or last is None or first <= 0 or last < first:
                return None
            return (last - first) * 1000.0

        return {
            "request_id": getattr(output, "request_id", None),
            "queue_ms": elapsed_ms("queued_ts", "scheduled_ts"),
            "prefill_ms": elapsed_ms("scheduled_ts", "first_token_ts"),
            "decode_ms": elapsed_ms("first_token_ts", "last_token_ts"),
            "cached_prompt_tokens": getattr(output, "num_cached_tokens", None),
        }

    @staticmethod
    def _extract_greedy_prompt_token(logprob_entry: Optional[Dict[int, Any]]) -> Optional[int]:
        if not logprob_entry:
            return None
        for tok_id, info in logprob_entry.items():
            if getattr(info, "rank", None) == 1:
                return int(tok_id)
        # A candidate's own logprob can be present without the actual top token.
        # Do not interpret a truncated or malformed entry as proof of argmax.
        return None

    def warmup(self, num_passes: int = 2) -> None:
        """Warm up vLLM CUDA graphs, prefix cache, and batched decode path."""
        for idx in range(max(1, int(num_passes))):
            seq_a, _ = self.prefill_prompt(
                f"__warmup_a_{idx}", [], "Warm up the voice assistant serving kernels.", True, 4
            )
            seq_b, _ = self.prefill_prompt(
                f"__warmup_b_{idx}", [], "Second sequence for batched decode warmup.", False, 4
            )
            self.decode_step([seq_a, seq_b])
            _, seq_ver = self.verify_and_prefill_final(
                f"__warmup_a_{idx}:final",
                [],
                "Warm up the voice assistant serving kernels.",
                seq_a.generated_tokens,
                max_new_tokens=4,
            )
            self.release_sequence(seq_a)
            self.release_sequence(seq_b)
            self.release_sequence(seq_ver)

    def prefill_prompt(
        self,
        request_id: str,
        history: Sequence[Dict[str, str]],
        text: str,
        is_foreground: bool,
        max_new_tokens: int = 48,
    ) -> Tuple[ActiveSequenceState, float]:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        prompt_ids = self._format_prompt_ids(history, text)

        if self._has_persistent_engine():
            self._abort_all_engine_requests()
            llm_engine = self.llm.llm_engine
            rid = self._next_engine_req_id()
            params = self._greedy_params(max_tokens=max_new_tokens)
            req_out: Any = None
            t0 = time.perf_counter()
            llm_engine.add_request(rid, {"prompt_token_ids": list(prompt_ids)}, params)
            try:
                while llm_engine.has_unfinished_requests():
                    for out in llm_engine.step():
                        if getattr(out, "request_id", None) == rid:
                            req_out = out
                    if req_out is not None:
                        toks_so_far = req_out.outputs[0].token_ids
                        if toks_so_far or getattr(req_out, "finished", False):
                            break
            except Exception:
                llm_engine.abort_request([rid])
                raise
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if req_out is None:
                llm_engine.abort_request([rid])
                raise RuntimeError(f"vLLM llm_engine produced no prefill output for {rid}.")

            out_toks = list(req_out.outputs[0].token_ids)
            out_finished = bool(getattr(req_out, "finished", False))
            first_tok = int(out_toks[0]) if out_toks else None
            hit_eos = first_tok is None or first_tok in self.stop_token_ids
            generated = [] if hit_eos else [first_tok]
            context_ids = list(prompt_ids) if hit_eos else (list(prompt_ids) + [first_tok])
            finished = out_finished or hit_eos or max_new_tokens <= 1
            if finished and not out_finished:
                llm_engine.abort_request([rid])

            backend = _VLLMBackendState(
                context_ids=context_ids,
                max_new_tokens=max_new_tokens,
                engine_req_id=None if finished else rid,
                engine_emitted_count=0 if finished else len(out_toks),
            )
            state = ActiveSequenceState(
                request_id=request_id,
                is_foreground=is_foreground,
                prompt_tokens_len=len(prompt_ids),
                generated_tokens=generated,
                backend_state=backend,
                finished=finished,
            )
            if not finished:
                self._active_engine_reqs[rid] = state
            return state, elapsed_ms

        params = self._greedy_params(max_tokens=1)
        outputs, elapsed_ms = self._timed_generate([{"prompt_token_ids": prompt_ids}], params)

        out_toks = outputs[0].outputs[0].token_ids
        first_tok = int(out_toks[0]) if out_toks else None
        hit_eos = first_tok is None or first_tok in self.stop_token_ids
        generated = [] if hit_eos else [first_tok]
        context_ids = prompt_ids if hit_eos else (prompt_ids + [first_tok])

        state = ActiveSequenceState(
            request_id=request_id,
            is_foreground=is_foreground,
            prompt_tokens_len=len(prompt_ids),
            generated_tokens=generated,
            backend_state=_VLLMBackendState(
                context_ids=context_ids,
                max_new_tokens=max_new_tokens,
            ),
            finished=hit_eos or max_new_tokens <= 1,
        )
        return state, elapsed_ms

    def verify_and_prefill_final(
        self,
        request_id: str,
        history: Sequence[Dict[str, str]],
        final_text: str,
        draft_tokens: Sequence[Any],
        max_new_tokens: int = 48,
        *,
        reuse_prompt_cache: bool = True,
        is_foreground: bool = True,
    ) -> Tuple[VerificationResult, ActiveSequenceState]:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        prompt_ids = self._format_prompt_ids(history, final_text)
        all_draft_ids = [int(t) for t in draft_tokens]
        draft_ids = all_draft_ids[:max_new_tokens]
        full_ids = prompt_ids + draft_ids

        prompt_len = len(prompt_ids)
        scoring_options: Dict[str, Any] = {"prompt_logprobs": 1}
        if reuse_prompt_cache and prompt_len and draft_ids:
            # The final prompt position predicts the first draft token.
            # vLLM can reuse whole KV blocks before this position.
            scoring_options.update(
                prompt_logprob_start=prompt_len - 1,
                skip_reading_prefix_cache=False,
            )
        params = self._greedy_params(max_tokens=1, **scoring_options)
        req_out, elapsed_ms = self._run_single_request(full_ids, params)

        return self._verified_state(request_id, prompt_ids, all_draft_ids,
                                    max_new_tokens, req_out, elapsed_ms, is_foreground)

    def _verified_state(self, request_id: str, prompt_ids: List[int],
                        all_draft_ids: List[int], max_new_tokens: int,
                        req_out: Any, elapsed_ms: float, is_foreground: bool
                        ) -> Tuple[VerificationResult, ActiveSequenceState]:
        prompt_len = len(prompt_ids)
        draft_ids = all_draft_ids[:max_new_tokens]

        prompt_lps = getattr(req_out, "prompt_logprobs", None) or []
        accepted_count = 0
        mismatched_greedy: Optional[int] = None

        for idx, d_tok in enumerate(draft_ids):
            pos = prompt_len + idx
            lp_entry = prompt_lps[pos] if pos < len(prompt_lps) else None
            greedy_tok = self._extract_greedy_prompt_token(lp_entry)
            if greedy_tok is None:
                raise RuntimeError(
                    f"Missing rank-1 prompt logprob at draft position {idx}; "
                    "cannot safely verify this draft."
                )
            if d_tok == greedy_tok and d_tok not in self.stop_token_ids:
                accepted_count += 1
            else:
                mismatched_greedy = greedy_tok
                break

        accepted_tokens = draft_ids[:accepted_count]
        out_toks = req_out.outputs[0].token_ids
        bonus_raw: Optional[int]
        if accepted_count >= max_new_tokens:
            bonus_raw = None
        elif accepted_count < len(draft_ids):
            bonus_raw = mismatched_greedy
        else:
            bonus_raw = int(out_toks[0]) if out_toks else None

        hit_eos = bonus_raw is None or bonus_raw in self.stop_token_ids
        bonus_token = None if hit_eos else bonus_raw

        validated = list(accepted_tokens)
        if bonus_token is not None and len(validated) < max_new_tokens:
            validated.append(bonus_token)

        state = ActiveSequenceState(
            request_id=request_id,
            is_foreground=is_foreground,
            prompt_tokens_len=prompt_len,
            generated_tokens=validated,
            backend_state=_VLLMBackendState(
                context_ids=prompt_ids + validated,
                max_new_tokens=max_new_tokens,
            ),
            finished=hit_eos or len(validated) >= max_new_tokens,
        )
        ver_res = VerificationResult(
            accepted_tokens=accepted_tokens,
            bonus_token=bonus_token,
            accepted_count=accepted_count,
            drafted_count=len(all_draft_ids),
            prefill_time_ms=elapsed_ms,
            request_metrics=self._request_metrics(req_out) if self.collect_request_metrics else None,
        )
        return ver_res, state

    def begin_prefill(self, request_id, history, text, is_foreground,
                      max_new_tokens, draft_tokens=None) -> PendingPrefill:
        if not self.supports_batch_prefill:
            raise RuntimeError("Native batched prefill requires vLLM llm_engine.")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        prompt_ids = self._format_prompt_ids(history, text)
        drafts = None if draft_tokens is None else list(draft_tokens)
        params = self._greedy_params(max_tokens=max_new_tokens)
        full_ids = prompt_ids
        if drafts is not None:
            options = {"prompt_logprobs": 1}
            if prompt_ids and drafts:
                options.update(prompt_logprob_start=len(prompt_ids) - 1,
                               skip_reading_prefix_cache=False)
            params = self._greedy_params(max_tokens=1, **options)
            full_ids = prompt_ids + drafts[:max_new_tokens]
        rid = self._next_engine_req_id()
        pending = PendingPrefill(request_id, {
            "rid": rid, "prompt_ids": prompt_ids, "drafts": drafts,
            "max_new_tokens": max_new_tokens, "foreground": is_foreground,
            "elapsed_ms": 0.0,
        })
        self.llm.llm_engine.add_request(rid, {"prompt_token_ids": full_ids}, params)
        self._pending_engine_reqs[rid] = pending
        return pending

    def cancel_prefill(self, pending: PendingPrefill) -> None:
        rid = pending.backend_state["rid"]
        if self._pending_engine_reqs.pop(rid, None) is not None:
            self.llm.llm_engine.abort_request([rid])

    def _consume_decode(self, seq: ActiveSequenceState, out: Any) -> None:
        backend = seq.backend_state
        tokens = list(out.outputs[0].token_ids)
        for token in tokens[backend.engine_emitted_count:]:
            if token in self.stop_token_ids:
                seq.finished = True
                break
            if len(seq.generated_tokens) >= backend.max_new_tokens:
                seq.finished = True
                break
            seq.generated_tokens.append(int(token))
            backend.context_ids.append(int(token))
        backend.engine_emitted_count = len(tokens)
        seq.finished = (seq.finished or bool(getattr(out, "finished", False))
                        or len(seq.generated_tokens) >= backend.max_new_tokens)
        if seq.finished:
            rid = backend.engine_req_id
            self._active_engine_reqs.pop(rid, None)
            backend.engine_req_id = None
            backend.engine_emitted_count = 0
            if not getattr(out, "finished", False):
                self.llm.llm_engine.abort_request([rid])

    def advance_batch(self, sequences, prefills) -> float:
        """One native tick: prefills coexist with resident foreground decodes.

        Unselected background sequences are explicitly aborted. Their subsequent
        resumption needs a prefill and must pass the gateway's prefill gate.
        """
        live = [s for s in sequences if not s.finished]
        wanted = {s.backend_state.engine_req_id for s in live}
        self._abort_engine_req_ids([rid for rid in self._active_engine_reqs if rid not in wanted])
        wanted_pending = {p.backend_state["rid"] for p in prefills}
        for rid, pending in list(self._pending_engine_reqs.items()):
            if rid not in wanted_pending:
                self.cancel_prefill(pending)
        for seq in live:
            backend = seq.backend_state
            if backend.engine_req_id is None:
                rid = self._next_engine_req_id()
                self.llm.llm_engine.add_request(
                    rid, {"prompt_token_ids": list(backend.context_ids)},
                    self._greedy_params(max_tokens=max(1, backend.max_new_tokens - len(seq.generated_tokens))),
                )
                backend.engine_req_id = rid
                backend.engine_emitted_count = 0
                self._active_engine_reqs[rid] = seq
        if not live and not prefills:
            return 0.0
        started = time.perf_counter()
        outputs = self.llm.llm_engine.step()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        for pending in prefills:
            pending.backend_state["elapsed_ms"] += elapsed_ms
        for out in outputs:
            rid = out.request_id
            seq = self._active_engine_reqs.get(rid)
            if seq is not None:
                self._consume_decode(seq, out)
                continue
            pending = self._pending_engine_reqs.get(rid)
            if pending is None:
                raise RuntimeError(f"Unexpected native vLLM request {rid}")
            tokens = list(out.outputs[0].token_ids)
            if not tokens and not getattr(out, "finished", False):
                continue  # chunked prefill has not produced a token yet
            info = pending.backend_state
            if info["drafts"] is not None:
                if not getattr(out, "finished", False):
                    continue
                pending.verification, pending.sequence = self._verified_state(
                    pending.request_id, info["prompt_ids"], info["drafts"],
                    info["max_new_tokens"], out, info["elapsed_ms"], info["foreground"],
                )
            else:
                backend = _VLLMBackendState(list(info["prompt_ids"]), info["max_new_tokens"], rid)
                seq = ActiveSequenceState(pending.request_id, info["foreground"],
                                          len(info["prompt_ids"]), backend_state=backend)
                self._active_engine_reqs[rid] = seq
                self._consume_decode(seq, out)
                pending.sequence = seq
            self._pending_engine_reqs.pop(rid, None)
        return elapsed_ms

    def decode_step(
        self,
        active_sequences: Sequence[ActiveSequenceState],
    ) -> Tuple[List[Optional[Any]], float]:
        if not active_sequences:
            return [], 0.0

        emitted: List[Optional[Any]] = [None] * len(active_sequences)
        live: List[Tuple[int, ActiveSequenceState]] = []
        for idx, seq in enumerate(active_sequences):
            backend: _VLLMBackendState = seq.backend_state
            if seq.finished or len(seq.generated_tokens) >= backend.max_new_tokens:
                seq.finished = True
                self.release_sequence(seq)
            else:
                live.append((idx, seq))

        if not live:
            return emitted, 0.0

        if self._has_persistent_engine():
            llm_engine = self.llm.llm_engine
            desired_req_ids = {
                seq.backend_state.engine_req_id
                for _, seq in live
                if seq.backend_state.engine_req_id is not None
            }
            stale_req_ids = [
                rid for rid in self._active_engine_reqs.keys() if rid not in desired_req_ids
            ]
            if stale_req_ids:
                self._abort_engine_req_ids(stale_req_ids)

            for _, seq in live:
                backend = seq.backend_state
                if backend.engine_req_id is None:
                    remaining = max(1, backend.max_new_tokens - len(seq.generated_tokens))
                    rid = self._next_engine_req_id()
                    params = self._greedy_params(max_tokens=remaining)
                    llm_engine.add_request(
                        rid, {"prompt_token_ids": list(backend.context_ids)}, params
                    )
                    backend.engine_req_id = rid
                    backend.engine_emitted_count = 0
                    self._active_engine_reqs[rid] = seq

            t0 = time.perf_counter()
            step_outputs = llm_engine.step()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            outputs_by_id = {
                getattr(out, "request_id", None): out for out in step_outputs
            }

            for orig_idx, seq in live:
                backend = seq.backend_state
                rid = backend.engine_req_id
                out = outputs_by_id.get(rid)
                if out is None:
                    continue
                out_toks = list(out.outputs[0].token_ids)
                new_toks = out_toks[backend.engine_emitted_count :]
                backend.engine_emitted_count = len(out_toks)
                out_finished = bool(getattr(out, "finished", False))

                if new_toks:
                    next_tok = int(new_toks[0])
                    if next_tok in self.stop_token_ids:
                        seq.finished = True
                    else:
                        seq.generated_tokens.append(next_tok)
                        backend.context_ids.append(next_tok)
                        emitted[orig_idx] = next_tok
                        if len(seq.generated_tokens) >= backend.max_new_tokens:
                            seq.finished = True

                if out_finished:
                    seq.finished = True

                if seq.finished and rid is not None:
                    self._active_engine_reqs.pop(rid, None)
                    backend.engine_req_id = None
                    backend.engine_emitted_count = 0
                    if not out_finished:
                        llm_engine.abort_request([rid])

            return emitted, elapsed_ms

        prompts = [{"prompt_token_ids": seq.backend_state.context_ids} for _, seq in live]
        params = self._greedy_params(max_tokens=1)
        outputs, elapsed_ms = self._timed_generate(prompts, params)

        for (orig_idx, seq), out in zip(live, outputs):
            backend = seq.backend_state
            out_toks = out.outputs[0].token_ids
            if not out_toks:
                seq.finished = True
                continue
            next_tok = int(out_toks[0])
            if next_tok in self.stop_token_ids:
                seq.finished = True
                continue
            seq.generated_tokens.append(next_tok)
            backend.context_ids.append(next_tok)
            if len(seq.generated_tokens) >= backend.max_new_tokens:
                seq.finished = True
            emitted[orig_idx] = next_tok

        return emitted, elapsed_ms

    def tokens_to_text(self, tokens: Sequence[Any]) -> str:
        if not tokens:
            return ""
        return self.tokenizer.decode([int(t) for t in tokens], skip_special_tokens=True).strip()

    def generate_greedy_reference(
        self,
        history: Sequence[Dict[str, str]],
        final_text: str,
        max_new_tokens: int = 48,
    ) -> List[Any]:
        prompt_ids = self._format_prompt_ids(history, final_text)
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        params = self._greedy_params(max_tokens=max_new_tokens)
        req_out, _ = self._run_single_request(prompt_ids, params)
        gen_ids = [int(t) for t in req_out.outputs[0].token_ids]
        for idx, tok in enumerate(gen_ids):
            if tok in self.stop_token_ids:
                return gen_ids[:idx]
        return gen_ids
