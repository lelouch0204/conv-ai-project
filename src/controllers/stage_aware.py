"""Stage-aware speculation: conservative prefill admission, opportunistic decode."""

from __future__ import annotations

import math
from typing import Mapping, Optional

from src.controllers.base import ConversationState, ServerState
from src.controllers.policies import FixedIntervalController


class StageAwareController(FixedIntervalController):
    """Defer/coalesce background prefills while allowing capped mixed decoding.

    An optional measured decode profile maps total batch size to milliseconds.
    Without a profile, one background sequence is permitted as a bounded probe
    when foreground is active. Observations update the profile; thresholds are
    heuristics, not a hard GPU deadline guarantee.
    """

    name = "stage_aware"
    defer_prefills = True

    def __init__(self, interval_ms: float = 500, budget_tokens: int = 20,
                 min_words: int = 3, max_background_sequences: int = 2,
                 prefill_token_budget: int = 256, max_decode_step_ms: float = 100,
                 max_decode_slowdown: float = 0.10,
                 max_foreground_wait_ms: float = 50,
                 decode_profile: Optional[Mapping[int, float]] = None) -> None:
        super().__init__(interval_ms, budget_tokens, min_words)
        if not math.isfinite(self.interval_ms):
            raise ValueError("interval_ms must be finite")
        if max_background_sequences < 1 or prefill_token_budget < 1:
            raise ValueError("Background sequence and prefill budgets must be positive")
        if any(not math.isfinite(v) or v < 0 for v in
               (max_decode_step_ms, max_decode_slowdown, max_foreground_wait_ms)):
            raise ValueError("Stage timing thresholds must be finite and nonnegative")
        if max_decode_step_ms == 0:
            raise ValueError("max_decode_step_ms must be positive")
        self.max_background_sequences = int(max_background_sequences)
        self.prefill_token_budget = int(prefill_token_budget)
        self.max_decode_step_ms = float(max_decode_step_ms)
        self.max_decode_slowdown = float(max_decode_slowdown)
        self.max_foreground_wait_ms = float(max_foreground_wait_ms)
        self.decode_costs = {int(k): float(v) for k, v in (decode_profile or {}).items()}
        if any(k < 1 or not math.isfinite(v) or v <= 0 for k, v in self.decode_costs.items()):
            raise ValueError("Decode profile needs positive batch sizes and finite positive times")

    def allow_background_prefill(self, state: ServerState, prompt_tokens: int) -> bool:
        # A paused request's re-admission is a prefill too. Token estimates count
        # the whole context rather than claiming unobserved cache hits.
        return (state.p0_queue_len == 0 and state.p0_active_count == 0
                and prompt_tokens <= self.prefill_token_budget
                and state.live_context_tokens + prompt_tokens <= state.max_live_context_tokens)

    def background_decode_limit(self, state: ServerState) -> int:
        if (state.p0_queue_len or state.oldest_foreground_wait_ms > self.max_foreground_wait_ms
                or state.live_context_tokens >= state.max_live_context_tokens):
            return 0
        cap = min(self.max_background_sequences, state.max_batch_size - state.p0_active_count)
        if cap <= 0:
            return 0
        if not state.p0_active_count:
            return cap
        foreground = state.p0_active_count
        baseline = self.decode_costs.get(foreground)
        if baseline is not None and baseline > self.max_decode_step_ms:
            return 0
        best = 0
        for extra in range(1, cap + 1):
            cost = self.decode_costs.get(foreground + extra)
            if cost is None or baseline is None:
                if extra == 1 and (cost is None or cost <= self.max_decode_step_ms):
                    best = 1  # bounded cold-start probe, explicitly recorded in config/docs
                break
            if cost <= min(self.max_decode_step_ms, baseline * (1 + self.max_decode_slowdown)):
                best = extra
            else:
                break
        return best

    def on_decode_step(self, foreground: int, background: int, elapsed_ms: float) -> None:
        size = foreground + background
        if size and elapsed_ms > 0:
            old = self.decode_costs.get(size, elapsed_ms)
            self.decode_costs[size] = 0.7 * old + 0.3 * elapsed_ms


class StageAwareReuseController(StageAwareController):
    """Add within-turn acceptance feedback and reuse-ranked background selection.

    No final transcript, true utterance duration, or reference output is used.
    Intermediate checks are observations, not final-output acceptance claims.
    """

    name = "stage_aware_reuse"

    def __init__(self, min_budget_tokens: int = 4, reuse_alpha: float = 0.4,
                 aging_ms: float = 1000, adaptive_budget: bool = True,
                 reuse_ranking: bool = True, **kwargs) -> None:
        super().__init__(**kwargs)
        if not 1 <= min_budget_tokens <= self.budget_tokens:
            raise ValueError("min_budget_tokens must be within the draft budget")
        if not math.isfinite(reuse_alpha) or not 0 < reuse_alpha <= 1:
            raise ValueError("reuse_alpha must be in (0, 1]")
        if not math.isfinite(aging_ms) or aging_ms <= 0:
            raise ValueError("aging_ms must be finite and positive")
        self.min_budget_tokens = int(min_budget_tokens)
        self.reuse_alpha = float(reuse_alpha)
        self.aging_ms = float(aging_ms)
        self.adaptive_budget = adaptive_budget
        self.reuse_ranking = reuse_ranking

    def decide(self, conv_state: ConversationState, server_state: ServerState):
        decision = super().decide(conv_state, server_state)
        if decision.should_draft and self.adaptive_budget:
            decision.draft_budget_tokens = max(self.min_budget_tokens, min(
                self.budget_tokens, round(conv_state.partial_accepted_ema)))
            decision.reason = "stage_aware_reuse_budget"
        return decision

    def on_partial_verified(self, conv_state, accepted_tokens, drafted_tokens):
        if drafted_tokens < 1 or not 0 <= accepted_tokens <= drafted_tokens:
            raise ValueError("Intermediate acceptance needs 0 <= accepted <= drafted")
        alpha = self.reuse_alpha
        conv_state.partial_accepted_ema = ((1 - alpha) * conv_state.partial_accepted_ema
                                         + alpha * accepted_tokens)
        conv_state.partial_acceptance_ema = ((1 - alpha) * conv_state.partial_acceptance_ema
                                            + alpha * accepted_tokens / drafted_tokens)
        conv_state.partial_verifications += 1

    def draft_priority(self, conv_state, now_ms):
        if not self.reuse_ranking:
            return 0.0
        expected = conv_state.partial_acceptance_ema * min(
            self.budget_tokens, conv_state.partial_accepted_ema)
        # Aging prevents a low-reuse candidate from waiting forever. Trigger
        # time is an observed arrival, never the future end of the utterance.
        waiting_since = conv_state.draft_wait_since_ms
        if waiting_since is None:
            waiting_since = conv_state.last_draft_trigger_ms
        age = max(0, now_ms - waiting_since) / self.aging_ms
        return expected + age
