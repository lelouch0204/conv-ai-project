"""Shared-GPU Priority Gateway managing Foreground (P0) and Draft (P1) queues."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from src.controllers.base import (
    ActiveDraftInfo,
    BaseController,
    ConversationState,
    QueuedDraftInfo,
    ServerState,
)
from src.engine.base import (
    ActiveSequenceState,
    BaseLLMEngine,
    VerificationResult,
    find_first_sentence_token_index,
)


@dataclass
class _ForegroundRequest:
    request_id: str
    conversation_id: str
    turn_id: int
    family: str
    pacing: str
    synthetic_revision: bool
    history: List[Dict[str, str]]
    final_text: str
    utterance_start_ms: float
    utterance_end_ms: float
    draft_tokens: List[Any]
    drafted_tokens_total: int
    canceled_tokens_total: int
    seq_state: Optional[ActiveSequenceState] = None
    queue_wait_ms: float = 0.0
    ttft_ms: Optional[float] = None
    ttfs_ms: Optional[float] = None
    verification_result: Optional[VerificationResult] = None


@dataclass
class _DraftRequest:
    request_id: str
    conversation_id: str
    turn_id: int
    partial_version: int
    history: List[Dict[str, str]]
    partial_text: str
    remaining_budget: int
    prior_draft_tokens: List[Any] = field(default_factory=list)
    seq_state: Optional[ActiveSequenceState] = None
    canceled: bool = False
    enqueued_ms: float = 0.0


@dataclass
class TurnCompletionRecord:
    """Raw completion record returned by PriorityGateway when a P0 turn finishes."""

    conversation_id: str
    turn_id: int
    family: str
    pacing: str
    synthetic_revision: bool
    utterance_start_ms: float
    utterance_end_ms: float
    completion_ms: float
    ttft_ms: float
    ttfs_ms: float
    total_response_ms: float
    p0_queue_wait_ms: float
    drafted_tokens: int
    accepted_tokens: int
    canceled_tokens: int
    acceptance_rate: float
    response_tokens: List[Any]
    response_text: str


@dataclass
class StepRecord:
    """Single GPU execution step emitted when ``PriorityGateway(record_trace=True)``."""

    start_ms: float
    end_ms: float
    step_ms: float
    kind: str
    p0_active: int
    p1_active: int
    p0_queue_len: int
    p1_queue_len: int
    max_batch_size: int
    p0_convs: List[str]
    p1_convs: List[str]


class PriorityGateway:
    """Gateway enforcing P0 > P1 priority, <=1 active draft/conv, and greedy verification."""

    def __init__(
        self,
        engine: BaseLLMEngine,
        controller: BaseController,
        max_batch_size: int = 8,
        max_new_tokens: int = 48,
        min_sentence_tokens: int = 4,
        sentence_fallback_tokens: int = 24,
        record_trace: bool = False,
        verify_on_partial: bool = True,
    ) -> None:
        self.engine = engine
        self.controller = controller
        self.max_batch_size = int(max_batch_size)
        self.max_new_tokens = int(max_new_tokens)
        self.min_sentence_tokens = int(min_sentence_tokens)
        self.sentence_fallback_tokens = int(sentence_fallback_tokens)
        self.record_trace = bool(record_trace)
        self.verify_on_partial = bool(verify_on_partial)
        if self.max_batch_size < 1 or self.max_new_tokens < 1:
            raise ValueError("max_batch_size and max_new_tokens must be positive")
        self.step_trace: List[StepRecord] = []

        self.conversations: Dict[str, ConversationState] = {}
        self._turn_drafted_counts: Dict[Tuple[str, int], int] = {}
        self._turn_canceled_counts: Dict[Tuple[str, int], int] = {}

        self.p0_waiting_prefill: Deque[_ForegroundRequest] = deque()
        self.p0_decoding: List[_ForegroundRequest] = []
        self.p1_waiting_prefill: Deque[_DraftRequest] = deque()
        self.p1_decoding: List[_DraftRequest] = []
        self._recent_step_ms: float = 0.0
        self._ema_decode_step_ms: float = 0.0
        self._ema_p1_write_ms: float = 0.0

    @staticmethod
    def _update_ema(prev: float, sample: float, alpha: float = 0.25) -> float:
        if prev <= 0.0:
            return float(sample)
        return (1.0 - alpha) * prev + alpha * float(sample)

    def _get_or_create_conv(self, conv_id: str) -> ConversationState:
        if conv_id not in self.conversations:
            self.conversations[conv_id] = ConversationState(conversation_id=conv_id)
        return self.conversations[conv_id]

    def get_server_state(self, now_ms: float) -> ServerState:
        return ServerState(
            now_ms=now_ms,
            p0_queue_len=len(self.p0_waiting_prefill),
            p0_active_count=len(self.p0_decoding),
            p1_queue_len=len(self.p1_waiting_prefill),
            p1_active_drafts=len(self.p1_decoding),
            current_batch_size=len(self.p0_decoding) + len(self.p1_decoding),
            max_batch_size=self.max_batch_size,
            recent_step_ms=self._recent_step_ms,
            ema_decode_step_ms=self._ema_decode_step_ms,
            ema_p1_write_ms=self._ema_p1_write_ms,
        )

    def has_work(self) -> bool:
        return bool(
            self.p0_waiting_prefill
            or self.p0_decoding
            or self.p1_waiting_prefill
            or self.p1_decoding
        )

    def _cancel_draft_for_conversation(
        self,
        conv_id: str,
        turn_id: int,
        discard_generated_tokens: bool,
        cancel_decoding: bool = True,
    ) -> None:
        """Remove queued (and optionally active decoding) P1 drafts for ``conv_id``."""
        conv_state = self.conversations.get(conv_id)
        key = (conv_id, turn_id)

        kept_wait: Deque[_DraftRequest] = deque()
        while self.p1_waiting_prefill:
            req = self.p1_waiting_prefill.popleft()
            if req.conversation_id == conv_id:
                req.canceled = True
            else:
                kept_wait.append(req)
        self.p1_waiting_prefill = kept_wait

        if cancel_decoding:
            kept_dec: List[_DraftRequest] = []
            for req in self.p1_decoding:
                if req.conversation_id == conv_id:
                    req.canceled = True
                    self.engine.release_sequence(req.seq_state)
                else:
                    kept_dec.append(req)
            self.p1_decoding = kept_dec

        if discard_generated_tokens and conv_state is not None and conv_state.active_draft_tokens:
            self._turn_canceled_counts[key] = self._turn_canceled_counts.get(key, 0) + len(
                conv_state.active_draft_tokens
            )
            conv_state.active_draft_tokens = []
            conv_state.active_draft_version = -1
            conv_state.active_draft_partial_text = ""

    def on_partial_arrive(
        self,
        conversation_id: str,
        turn_id: int,
        history: Sequence[Dict[str, str]],
        partial_text: str,
        utterance_start_ms: float,
        now_ms: float,
    ) -> None:
        """Handle an incoming streaming partial transcript chunk."""
        conv = self._get_or_create_conv(conversation_id)
        if conv.turn_id != turn_id or conv.partial_version == 0:
            conv.start_new_turn(turn_id=turn_id, history=history, utterance_start_ms=utterance_start_ms)
            self._turn_drafted_counts[(conversation_id, turn_id)] = 0
            self._turn_canceled_counts[(conversation_id, turn_id)] = 0

        conv.update_partial(partial_text, timestamp_ms=now_ms)
        server_state = self.get_server_state(now_ms)
        decision = self.controller.decide(conv, server_state)

        if decision.should_draft and decision.draft_budget_tokens > 0:
            keep_prior = (
                self.verify_on_partial
                and not getattr(decision, "discard_existing_draft", False)
                and bool(conv.active_draft_tokens)
            )
            self._cancel_draft_for_conversation(
                conversation_id, turn_id, discard_generated_tokens=not keep_prior
            )
            prior_tokens = list(conv.active_draft_tokens) if keep_prior else []
            conv.last_draft_trigger_ms = now_ms
            conv.active_draft_version = conv.partial_version
            draft_req = _DraftRequest(
                request_id=f"{conversation_id}:t{turn_id}:v{conv.partial_version}",
                conversation_id=conversation_id,
                turn_id=turn_id,
                partial_version=conv.partial_version,
                history=[dict(m) for m in history],
                partial_text=partial_text,
                remaining_budget=int(decision.draft_budget_tokens),
                prior_draft_tokens=prior_tokens,
                enqueued_ms=now_ms,
            )
            self.p1_waiting_prefill.append(draft_req)
        else:
            discard = bool(decision.discard_existing_draft)
            keep_decoding = bool(getattr(decision, "keep_active_decoding", False)) and not discard
            # Stop extending an obsolete P1 draft unless controller opts to keep active decode running
            self._cancel_draft_for_conversation(
                conversation_id,
                turn_id,
                discard_generated_tokens=discard,
                cancel_decoding=not keep_decoding,
            )

    def on_final_arrive(
        self,
        conversation_id: str,
        turn_id: int,
        history: Sequence[Dict[str, str]],
        final_text: str,
        utterance_start_ms: float,
        utterance_end_ms: float,
        family: str = "daily",
        pacing: str = "fast",
        synthetic_revision: bool = False,
    ) -> None:
        """Handle utterance_end by harvesting any latest draft and queueing P0 work."""
        conv = self._get_or_create_conv(conversation_id)
        if conv.turn_id != turn_id or (conv.partial_version == 0 and not conv.current_partial_text):
            conv.start_new_turn(turn_id=turn_id, history=history, utterance_start_ms=utterance_start_ms)
            self._turn_drafted_counts.setdefault((conversation_id, turn_id), 0)
            self._turn_canceled_counts.setdefault((conversation_id, turn_id), 0)

        # Stop any still-running P1 draft work without deleting candidate tokens already generated
        self._cancel_draft_for_conversation(
            conversation_id, turn_id, discard_generated_tokens=False
        )
        candidate_draft = list(conv.active_draft_tokens)
        key = (conversation_id, turn_id)
        if candidate_draft and not self.controller.should_verify_draft(conv, final_text):
            self._turn_canceled_counts[key] = self._turn_canceled_counts.get(key, 0) + len(candidate_draft)
            candidate_draft = []

        conv.active_draft_tokens = []
        conv.active_draft_version = -1
        conv.active_draft_partial_text = ""

        key = (conversation_id, turn_id)
        drafted_total = self._turn_drafted_counts.get(key, 0)
        canceled_total = self._turn_canceled_counts.get(key, 0)

        fg_req = _ForegroundRequest(
            request_id=f"{conversation_id}:t{turn_id}:final",
            conversation_id=conversation_id,
            turn_id=turn_id,
            family=family,
            pacing=pacing,
            synthetic_revision=synthetic_revision,
            history=[dict(m) for m in history],
            final_text=final_text,
            utterance_start_ms=utterance_start_ms,
            utterance_end_ms=utterance_end_ms,
            draft_tokens=candidate_draft,
            drafted_tokens_total=drafted_total,
            canceled_tokens_total=canceled_total,
        )
        self.p0_waiting_prefill.append(fg_req)

    def _check_sentence_and_ttft(self, req: _ForegroundRequest, now_ms: float) -> None:
        assert req.seq_state is not None
        tokens = req.seq_state.generated_tokens
        if req.ttft_ms is None and len(tokens) >= 1:
            req.ttft_ms = max(0.0, now_ms - req.utterance_end_ms)
        if req.ttfs_ms is None:
            sent_idx = find_first_sentence_token_index(
                tokens,
                self.engine.tokens_to_text,
                min_tokens=self.min_sentence_tokens,
                fallback_tokens=self.sentence_fallback_tokens,
            )
            if sent_idx is not None:
                req.ttfs_ms = max(0.0, now_ms - req.utterance_end_ms)
            elif req.seq_state.finished and tokens:
                req.ttfs_ms = max(0.0, now_ms - req.utterance_end_ms)

    def _finalize_foreground_request(
        self,
        req: _ForegroundRequest,
        completion_ms: float,
    ) -> TurnCompletionRecord:
        assert req.seq_state is not None
        self._check_sentence_and_ttft(req, completion_ms)

        out_tokens = list(req.seq_state.generated_tokens)
        out_text = self.engine.tokens_to_text(out_tokens)

        accepted = req.verification_result.accepted_count if req.verification_result else 0
        latest_draft_len = len(req.draft_tokens)
        rejected_at_verify = max(0, latest_draft_len - accepted)
        total_canceled = req.canceled_tokens_total + rejected_at_verify
        total_drafted = req.drafted_tokens_total

        conv = self.conversations.get(req.conversation_id)
        if conv is not None and total_drafted > 0:
            conv.update_accepted_ema(accepted)
            self.controller.on_turn_verified(conv, accepted, total_drafted)
        if conv is not None:
            self.controller.on_turn_completed(
                conv,
                accepted_tokens=accepted,
                drafted_tokens=total_drafted,
                queue_wait_ms=req.queue_wait_ms,
                final_text=req.final_text,
            )

        ttft_val = req.ttft_ms if req.ttft_ms is not None else max(0.0, completion_ms - req.utterance_end_ms)
        ttfs_val = req.ttfs_ms if req.ttfs_ms is not None else max(0.0, completion_ms - req.utterance_end_ms)
        acc_rate = (accepted / total_drafted) if total_drafted > 0 else 0.0

        return TurnCompletionRecord(
            conversation_id=req.conversation_id,
            turn_id=req.turn_id,
            family=req.family,
            pacing=req.pacing,
            synthetic_revision=req.synthetic_revision,
            utterance_start_ms=req.utterance_start_ms,
            utterance_end_ms=req.utterance_end_ms,
            completion_ms=completion_ms,
            ttft_ms=ttft_val,
            ttfs_ms=ttfs_val,
            total_response_ms=max(0.0, completion_ms - req.utterance_end_ms),
            p0_queue_wait_ms=req.queue_wait_ms,
            drafted_tokens=total_drafted,
            accepted_tokens=accepted,
            canceled_tokens=total_canceled,
            acceptance_rate=acc_rate,
            response_tokens=out_tokens,
            response_text=out_text,
        )

    def _evict_p1_if_needed_for_p0(self, now_ms: float) -> None:
        """Evict background P1 drafts when foreground P0 needs batch capacity."""
        while self.p1_decoding and (
            len(self.p0_decoding) + len(self.p1_decoding) >= self.max_batch_size
        ):
            server_state = self.get_server_state(now_ms)
            infos = [
                ActiveDraftInfo(
                    conversation_id=d.conversation_id,
                    turn_id=d.turn_id,
                    partial_version=d.partial_version,
                    partial_text=d.partial_text,
                    generated_len=len(d.seq_state.generated_tokens) if d.seq_state else 0,
                    remaining_budget=d.remaining_budget,
                    tier=(
                        self.conversations[d.conversation_id].draft_tier
                        if d.conversation_id in self.conversations
                        else "probation"
                    ),
                )
                for d in self.p1_decoding
            ]
            idx = self.controller.select_p1_eviction_index(infos, self.conversations, server_state)
            idx = max(0, min(len(self.p1_decoding) - 1, int(idx)))
            evicted = self.p1_decoding.pop(idx)
            evicted.canceled = True
            self.engine.release_sequence(evicted.seq_state)
            conv = self.conversations.get(evicted.conversation_id)
            if conv is not None:
                self.controller.on_p1_evicted(conv, infos[idx], server_state)

    def _record_step(
        self,
        start_ms: float,
        end_ms: float,
        step_ms: float,
        kind: str,
        p0_convs: List[str],
        p1_convs: List[str],
    ) -> None:
        if not self.record_trace:
            return
        self.step_trace.append(
            StepRecord(
                start_ms=start_ms,
                end_ms=end_ms,
                step_ms=step_ms,
                kind=kind,
                p0_active=len(p0_convs),
                p1_active=len(p1_convs),
                p0_queue_len=len(self.p0_waiting_prefill),
                p1_queue_len=len(self.p1_waiting_prefill),
                max_batch_size=self.max_batch_size,
                p0_convs=p0_convs,
                p1_convs=p1_convs,
            )
        )

    def step(self, now_ms: float) -> Tuple[float, List[TurnCompletionRecord]]:
        """Execute one GPU scheduling step and return ``(step_ms, completions)``."""
        completions: List[TurnCompletionRecord] = []

        # 1. Strict Priority 0 prefill/verification when batch capacity is available
        if self.p0_waiting_prefill:
            self._evict_p1_if_needed_for_p0(now_ms)
            if len(self.p0_decoding) < self.max_batch_size:
                req = self.p0_waiting_prefill.popleft()
                req.queue_wait_ms = max(0.0, now_ms - req.utterance_end_ms)

                if req.draft_tokens:
                    ver_res, seq_state = self.engine.verify_and_prefill_final(
                        request_id=req.request_id,
                        history=req.history,
                        final_text=req.final_text,
                        draft_tokens=req.draft_tokens,
                        max_new_tokens=self.max_new_tokens,
                        reuse_prompt_cache=True,
                        is_foreground=True,
                    )
                    req.verification_result = ver_res
                    req.seq_state = seq_state
                    step_ms = max(0.1, ver_res.prefill_time_ms)
                else:
                    seq_state, prefill_ms = self.engine.prefill_prompt(
                        request_id=req.request_id,
                        history=req.history,
                        text=req.final_text,
                        is_foreground=True,
                        max_new_tokens=self.max_new_tokens,
                    )
                    req.seq_state = seq_state
                    step_ms = max(0.1, prefill_ms)

                end_ms = now_ms + step_ms
                self._recent_step_ms = step_ms
                self._record_step(
                    start_ms=now_ms,
                    end_ms=end_ms,
                    step_ms=step_ms,
                    kind="p0_verify" if req.draft_tokens else "p0_prefill",
                    p0_convs=[f"{req.conversation_id}:t{req.turn_id}"],
                    p1_convs=[],
                )
                self._check_sentence_and_ttft(req, end_ms)
                if req.seq_state.finished:
                    self.engine.release_sequence(req.seq_state)
                    completions.append(self._finalize_foreground_request(req, end_ms))
                else:
                    self.p0_decoding.append(req)
                return step_ms, completions

        server_state = self.get_server_state(now_ms)

        # Purge stale/low-value queued P1 drafts before deciding whether to run Step 2
        if self.p1_waiting_prefill:
            kept_p1: Deque[_DraftRequest] = deque()
            while self.p1_waiting_prefill:
                dreq = self.p1_waiting_prefill.popleft()
                q_info = QueuedDraftInfo(
                    conversation_id=dreq.conversation_id,
                    turn_id=dreq.turn_id,
                    partial_version=dreq.partial_version,
                    partial_text=dreq.partial_text,
                    enqueued_ms=dreq.enqueued_ms,
                    prior_draft_len=len(dreq.prior_draft_tokens),
                    remaining_budget=dreq.remaining_budget,
                )
                if self.controller.should_drop_queued_p1(
                    self.conversations.get(dreq.conversation_id), q_info, server_state
                ):
                    dreq.canceled = True
                else:
                    kept_p1.append(dreq)
            self.p1_waiting_prefill = kept_p1
            server_state = self.get_server_state(now_ms)

        p1_prefill_allowed = self.controller.allow_p1_prefill(server_state)
        p1_decode_allowed = self.controller.allow_p1_decode(server_state)

        # 2. P1 prefills may contend with P0 under load-blind policies. Controllers may
        # gate blocking P1 writes separately from piggybacked P1 decode steps.
        if (
            p1_prefill_allowed
            and not self.p0_waiting_prefill
            and self.p1_waiting_prefill
            and (len(self.p0_decoding) + len(self.p1_decoding)) < self.max_batch_size
        ):
            if len(self.p1_waiting_prefill) == 1:
                draft_req = self.p1_waiting_prefill.popleft()
            else:
                q_infos = [
                    QueuedDraftInfo(
                        conversation_id=d.conversation_id,
                        turn_id=d.turn_id,
                        partial_version=d.partial_version,
                        partial_text=d.partial_text,
                        enqueued_ms=d.enqueued_ms,
                        prior_draft_len=len(d.prior_draft_tokens),
                        remaining_budget=d.remaining_budget,
                    )
                    for d in self.p1_waiting_prefill
                ]
                sel_idx = self.controller.select_p1_prefill_index(
                    q_infos, self.conversations, server_state
                )
                sel_idx = max(0, min(len(self.p1_waiting_prefill) - 1, int(sel_idx)))
                if sel_idx == 0:
                    draft_req = self.p1_waiting_prefill.popleft()
                else:
                    q_list = list(self.p1_waiting_prefill)
                    draft_req = q_list.pop(sel_idx)
                    self.p1_waiting_prefill = deque(q_list)

            conv = self.conversations.get(draft_req.conversation_id)
            key = (draft_req.conversation_id, draft_req.turn_id)

            if draft_req.prior_draft_tokens:
                ver_res, seq_state = self.engine.verify_and_prefill_final(
                    request_id=draft_req.request_id,
                    history=draft_req.history,
                    final_text=draft_req.partial_text,
                    draft_tokens=draft_req.prior_draft_tokens,
                    max_new_tokens=self.max_new_tokens,
                    reuse_prompt_cache=True,
                    is_foreground=False,
                )
                draft_req.seq_state = seq_state
                step_ms = max(0.1, ver_res.prefill_time_ms)
                self._recent_step_ms = step_ms
                self._ema_p1_write_ms = self._update_ema(self._ema_p1_write_ms, step_ms)
                self._record_step(
                    start_ms=now_ms,
                    end_ms=now_ms + step_ms,
                    step_ms=step_ms,
                    kind="p1_verify",
                    p0_convs=[],
                    p1_convs=[f"{draft_req.conversation_id}:t{draft_req.turn_id}"],
                )
                prior_cnt = len(draft_req.prior_draft_tokens)
                rejected = max(0, prior_cnt - ver_res.accepted_count)
                bonus_emitted = max(0, len(seq_state.generated_tokens) - ver_res.accepted_count)
                self._turn_canceled_counts[key] = self._turn_canceled_counts.get(key, 0) + rejected
                self._turn_drafted_counts[key] = self._turn_drafted_counts.get(key, 0) + bonus_emitted
                if conv is not None:
                    conv.last_intermediate_acceptance = ver_res.accepted_count / prior_cnt
                    conv.turn_refresh_count += 1
                    conv.last_draft_word_count = len(draft_req.partial_text.split())
                    if conv.active_draft_version == draft_req.partial_version:
                        conv.active_draft_tokens = list(seq_state.generated_tokens)
                        conv.active_draft_partial_text = draft_req.partial_text
                    self.controller.on_p1_write_complete(
                        conv,
                        is_verify=True,
                        step_ms=step_ms,
                        accepted_count=ver_res.accepted_count,
                        prior_count=prior_cnt,
                        emitted_count=bonus_emitted,
                        server_state=self.get_server_state(now_ms + step_ms),
                    )
                draft_req.remaining_budget = max(
                    0,
                    min(
                        draft_req.remaining_budget - bonus_emitted,
                        self.max_new_tokens - len(seq_state.generated_tokens),
                    ),
                )
            else:
                p1_max = min(self.max_new_tokens, max(1, draft_req.remaining_budget))
                seq_state, prefill_ms = self.engine.prefill_prompt(
                    request_id=draft_req.request_id,
                    history=draft_req.history,
                    text=draft_req.partial_text,
                    is_foreground=False,
                    max_new_tokens=p1_max,
                )
                draft_req.seq_state = seq_state
                step_ms = max(0.1, prefill_ms)
                self._recent_step_ms = step_ms
                self._ema_p1_write_ms = self._update_ema(self._ema_p1_write_ms, step_ms)
                self._record_step(
                    start_ms=now_ms,
                    end_ms=now_ms + step_ms,
                    step_ms=step_ms,
                    kind="p1_prefill",
                    p0_convs=[],
                    p1_convs=[f"{draft_req.conversation_id}:t{draft_req.turn_id}"],
                )

                emitted_n = len(seq_state.generated_tokens)
                self._turn_drafted_counts[key] = self._turn_drafted_counts.get(key, 0) + emitted_n
                if conv is not None:
                    conv.turn_refresh_count += 1
                    conv.last_draft_word_count = len(draft_req.partial_text.split())
                    if conv.active_draft_version == draft_req.partial_version:
                        conv.active_draft_tokens = list(seq_state.generated_tokens)
                        conv.active_draft_partial_text = draft_req.partial_text
                    self.controller.on_p1_write_complete(
                        conv,
                        is_verify=False,
                        step_ms=step_ms,
                        accepted_count=0,
                        prior_count=0,
                        emitted_count=emitted_n,
                        server_state=self.get_server_state(now_ms + step_ms),
                    )
                draft_req.remaining_budget = max(
                    0,
                    min(
                        draft_req.remaining_budget - emitted_n,
                        self.max_new_tokens - len(seq_state.generated_tokens),
                    ),
                )

            if draft_req.remaining_budget > 0 and not seq_state.finished:
                self.p1_decoding.append(draft_req)
            else:
                self.engine.release_sequence(seq_state)
            return step_ms, completions

        # 3. Run one batched decode step over active P0 + P1 sequences
        batch_seqs: List[ActiveSequenceState] = []
        p0_active = list(self.p0_decoding)
        for req in p0_active:
            assert req.seq_state is not None
            batch_seqs.append(req.seq_state)

        remaining_slots = max(0, self.max_batch_size - len(batch_seqs)) if p1_decode_allowed else 0
        p1_active = list(self.p1_decoding[:remaining_slots])
        for dreq in p1_active:
            assert dreq.seq_state is not None
            batch_seqs.append(dreq.seq_state)

        if not batch_seqs:
            return 0.0, completions

        emitted_tokens, step_ms = self.engine.decode_step(batch_seqs)
        step_ms = max(0.1, step_ms)
        self._recent_step_ms = step_ms
        self._ema_decode_step_ms = self._update_ema(self._ema_decode_step_ms, step_ms)
        end_ms = now_ms + step_ms
        self._record_step(
            start_ms=now_ms,
            end_ms=end_ms,
            step_ms=step_ms,
            kind="decode",
            p0_convs=[f"{r.conversation_id}:t{r.turn_id}" for r in p0_active],
            p1_convs=[f"{d.conversation_id}:t{d.turn_id}" for d in p1_active],
        )

        # Update P0 requests
        still_p0: List[_ForegroundRequest] = []
        for req in p0_active:
            assert req.seq_state is not None
            self._check_sentence_and_ttft(req, end_ms)
            if req.seq_state.finished:
                self.engine.release_sequence(req.seq_state)
                completions.append(self._finalize_foreground_request(req, end_ms))
            else:
                still_p0.append(req)
        self.p0_decoding = still_p0

        # Update P1 drafts
        p1_active_ids = {id(d) for d in p1_active}
        still_p1: List[_DraftRequest] = []
        for idx, dreq in enumerate(self.p1_decoding):
            if id(dreq) not in p1_active_ids:
                still_p1.append(dreq)
                continue
            assert dreq.seq_state is not None
            tok_idx = len(p0_active) + p1_active.index(dreq)
            new_tok = emitted_tokens[tok_idx]
            if new_tok is not None:
                key = (dreq.conversation_id, dreq.turn_id)
                self._turn_drafted_counts[key] = self._turn_drafted_counts.get(key, 0) + 1
                conv = self.conversations.get(dreq.conversation_id)
                if conv is not None and conv.active_draft_version == dreq.partial_version:
                    conv.active_draft_tokens.append(new_tok)
                dreq.remaining_budget -= 1
            if dreq.remaining_budget > 0 and not dreq.seq_state.finished:
                still_p1.append(dreq)
            else:
                self.engine.release_sequence(dreq.seq_state)
        self.p1_decoding = still_p1

        return step_ms, completions
