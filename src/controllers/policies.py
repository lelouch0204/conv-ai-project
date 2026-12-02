"""Partial-arrival draft policies, including load/reuse control and its ablation."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.controllers.base import (
    ActiveDraftInfo,
    BaseController,
    ConversationState,
    DraftDecision,
    QueuedDraftInfo,
    ServerState,
    detect_revision_cue,
)

_SKIP_TAILS = {"a", "an", "the", "for", "in", "of", "on", "to", "with", "at", "by", "from"}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _clean_words(text: str) -> List[str]:
    return [w.strip(".,?!;:\"'").lower() for w in text.split() if w.strip()]


def _has_dangling_tail(words: Sequence[str]) -> bool:
    return bool(words) and words[-1] in _SKIP_TAILS


def _stable_unit_hash(conv_id: str, turn_id: int, partial_version: int, salt: str = "") -> float:
    """Deterministic uniform pseudo-random number in [0, 1) keyed by turn/partial."""
    key = f"{salt}:{conv_id}:{turn_id}:{partial_version}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def _should_verify_stable_draft(
    conv_state: ConversationState,
    final_text: str,
    max_stale_words: int = 12,
    min_acc_for_stale: float = 0.4,
) -> bool:
    """Skip verification for dangling tails or severely stale low-acceptance drafts."""
    draft_text = getattr(conv_state, "active_draft_partial_text", "")
    draft_words = _clean_words(draft_text)
    if not draft_words:
        return True
    if draft_words[-1] in _SKIP_TAILS and conv_state.last_intermediate_acceptance < 0.5:
        return False
    final_words = _clean_words(final_text)
    if (
        len(final_words) - len(draft_words) >= max_stale_words
        and conv_state.last_intermediate_acceptance < min_acc_for_stale
    ):
        return False
    return True


def _reuse_scaled_budget(
    conv_state: ConversationState,
    min_budget: int,
    max_budget: int,
    readiness: float,
) -> int:
    """Compute reuse-and-readiness-scaled token budget clamped to [min_budget, max_budget]."""
    scale = (0.55 + 0.45 * readiness) * (0.4 + 0.6 * conv_state.last_intermediate_acceptance)
    raw = round(conv_state.accepted_draft_ema * scale)
    return max(min_budget, min(max_budget, raw))

class NoDraftController(BaseController):
    """Baseline 1: Never drafts during speech; waits until utterance_end."""

    name = "no_draft"

    def decide(
        self,
        conv_state: ConversationState,
        server_state: ServerState,
    ) -> DraftDecision:
        return DraftDecision(should_draft=False, draft_budget_tokens=0, reason="no_draft")


class FixedIntervalController(BaseController):
    """Load/speech-blind baseline: cooldown between partial-triggered drafts.

    This is evaluated on transcript arrivals, not a periodic timer during silence.
    """

    name = "fixed_interval"

    def __init__(
        self,
        interval_ms: float = 500.0,
        budget_tokens: int = 20,
        min_words: int = 3,
    ) -> None:
        self.interval_ms = float(interval_ms)
        self.budget_tokens = int(budget_tokens)
        self.min_words = int(min_words)
        if self.interval_ms < 0 or self.budget_tokens < 1 or self.min_words < 1:
            raise ValueError("interval_ms must be nonnegative; budgets/min_words must be positive")

    def decide(
        self,
        conv_state: ConversationState,
        server_state: ServerState,
    ) -> DraftDecision:
        if len(conv_state.current_partial_text.split()) < self.min_words:
            return DraftDecision(False, 0, reason="too_short")
        elapsed = server_state.now_ms - conv_state.last_draft_trigger_ms
        if conv_state.last_draft_trigger_ms < 0 or elapsed >= self.interval_ms:
            return DraftDecision(True, self.budget_tokens, reason="fixed_interval")
        return DraftDecision(False, 0, reason="interval_cooldown")


class ReuseOnlyController(FixedIntervalController):
    """Ablation: size drafts using past accepted lengths, without load gating."""

    name = "reuse_only"

    def __init__(
        self,
        interval_ms: float = 500.0,
        budget_tokens: int = 20,
        min_words: int = 3,
        min_budget_tokens: int = 4,
    ) -> None:
        super().__init__(interval_ms, budget_tokens, min_words)
        self.min_budget_tokens = int(min_budget_tokens)
        if not 1 <= self.min_budget_tokens <= self.budget_tokens:
            raise ValueError("min_budget_tokens must be in [1, budget_tokens]")

    def decide(self, conv_state: ConversationState, server_state: ServerState) -> DraftDecision:
        decision = super().decide(conv_state, server_state)
        if not decision.should_draft:
            return decision
        budget = max(self.min_budget_tokens, min(self.budget_tokens, round(conv_state.accepted_draft_ema)))
        return DraftDecision(True, budget, reason="reuse_budget")

class StabilitySkipController(FixedIntervalController):
    name = "stability_skip"
    def should_verify_draft(self, conv_state, final_text):
        words = conv_state.active_draft_partial_text.split()
        if not words:
            return True
        return (words[-1].strip(".,?!;:").lower() not in _SKIP_TAILS or conv_state.last_intermediate_acceptance >= 0.5)
    
class LoadReuseAdaptiveController(ReuseOnlyController):
    """Conservative core controller: draft only while foreground is idle.

    Admission is capped at one queued/active background request globally. Existing
    drafts pause at execution boundaries whenever P0 work appears, then resume
    when foreground drains. The inherited budget uses only observed past reuse.
    """

    name = "load_reuse_adaptive"

    def allow_background_work(self, server_state: ServerState) -> bool:
        return server_state.p0_queue_len == 0 and server_state.p0_active_count == 0

    def decide(self, conv_state: ConversationState, server_state: ServerState) -> DraftDecision:
        decision = super().decide(conv_state, server_state)
        if not decision.should_draft:
            return decision
        if not self.allow_background_work(server_state):
            return DraftDecision(False, 0, reason="foreground_busy")
        if server_state.p1_queue_len + server_state.p1_active_drafts >= 1:
            return DraftDecision(False, 0, reason="background_cap")
        if server_state.current_batch_size >= server_state.max_batch_size:
            return DraftDecision(False, 0, reason="batch_full")
        return DraftDecision(True, decision.draft_budget_tokens, reason="idle_gpu_reuse_budget")


class _DecoupledPiggybackMixin(BaseController):
    """Shared execution gate: block heavy P1 writes during P0 work, allow free decode."""

    def allow_p1_prefill(self, server_state: ServerState) -> bool:
        return server_state.p0_queue_len == 0 and server_state.p0_active_count == 0

    def allow_p1_decode(self, server_state: ServerState) -> bool:
        return server_state.p0_queue_len == 0

    def should_verify_draft(self, conv_state: ConversationState, final_text: str) -> bool:
        return _should_verify_stable_draft(conv_state, final_text)

    @staticmethod
    def _gpu_fully_idle(server_state: ServerState) -> bool:
        return (
            server_state.p0_queue_len == 0
            and server_state.p0_active_count == 0
            and server_state.p1_queue_len == 0
            and server_state.p1_active_drafts == 0
        )

    @staticmethod
    def _passes_readiness_gate(
        words: Sequence[str],
        readiness: float,
        conv_state: ConversationState,
        server_state: ServerState,
        min_readiness: float,
    ) -> bool:
        if conv_state.turn_refresh_count == 0 and _DecoupledPiggybackMixin._gpu_fully_idle(server_state):
            return not (_has_dangling_tail(words) and len(words) < 5)
        return not _has_dangling_tail(words) and readiness >= min_readiness


class LeaseBackoffGateController(_DecoupledPiggybackMixin):
    """Write-coalescing lease + P1-write token bucket + free-decode piggybacking.

    Treats speculative drafts as a write-heavy cache:
    - Exponential refresh lease ``base * factor^refresh`` coalesces partials on
      long utterances so they do not starve short turns with repeated P1 writes.
    - A leaked/refilled GPU-ms token bucket bounds P1 write airtime.
    - When skipping a partial refresh, active P1 decode keeps piggybacking onto P0
      HBM-bound decode steps instead of throwing away in-flight KV state.
    """

    name = "lease_backoff"

    def __init__(
        self,
        base_lease_ms: float = 500.0,
        backoff_factor: float = 1.65,
        max_lease_ms: float = 8000.0,
        min_words: int = 3,
        min_delta_words: int = 3,
        min_budget_tokens: int = 6,
        max_budget_tokens: int = 20,
        max_p1_concurrent: int = 2,
        bucket_capacity_ms: float = 220.0,
        refill_ms_per_sec: float = 140.0,
    ) -> None:
        self.base_lease_ms = float(base_lease_ms)
        self.backoff_factor = float(backoff_factor)
        self.max_lease_ms = float(max_lease_ms)
        self.min_words = int(min_words)
        self.min_delta_words = int(min_delta_words)
        self.min_budget_tokens = int(min_budget_tokens)
        self.max_budget_tokens = int(max_budget_tokens)
        self.max_p1_concurrent = int(max_p1_concurrent)
        self.bucket_capacity_ms = float(bucket_capacity_ms)
        self.refill_ms_per_sec = float(refill_ms_per_sec)
        self._credit_ms: float = self.bucket_capacity_ms
        self._last_refill_ms: Optional[float] = None

    def _refill_bucket(self, now_ms: float) -> float:
        if self._last_refill_ms is None or now_ms < self._last_refill_ms:
            self._credit_ms = self.bucket_capacity_ms
            self._last_refill_ms = now_ms
            return self._credit_ms
        dt_sec = max(0.0, (now_ms - self._last_refill_ms) / 1000.0)
        self._credit_ms = min(self.bucket_capacity_ms, self._credit_ms + dt_sec * self.refill_ms_per_sec)
        self._last_refill_ms = now_ms
        return self._credit_ms

    def allow_p1_prefill(self, server_state: ServerState) -> bool:
        if not super().allow_p1_prefill(server_state):
            return False
        credit = self._refill_bucket(server_state.now_ms)
        est_write = min(self.bucket_capacity_ms * 0.9, server_state.ema_p1_write_ms or 80.0)
        return credit >= est_write

    def on_p1_write_complete(
        self,
        conv_state: ConversationState,
        is_verify: bool,
        step_ms: float,
        accepted_count: int,
        prior_count: int,
        emitted_count: int,
        server_state: ServerState,
    ) -> None:
        self._refill_bucket(server_state.now_ms)
        self._credit_ms = max(-50.0, self._credit_ms - float(step_ms))

    def decide(self, conv_state: ConversationState, server_state: ServerState) -> DraftDecision:
        if self.is_revised(conv_state):
            return DraftDecision(False, 0, discard_existing_draft=True, reason="lease_revision")

        words = _clean_words(conv_state.current_partial_text)
        if len(words) < self.min_words:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="too_short")

        readiness = self.readiness_score(conv_state)
        if not self._passes_readiness_gate(words, readiness, conv_state, server_state, 0.45):
            return DraftDecision(False, 0, keep_active_decoding=True, reason="unready_tail")

        r_eff = conv_state.turn_refresh_count
        lease_ms = min(self.max_lease_ms, self.base_lease_ms * (self.backoff_factor ** r_eff))
        if conv_state.last_intermediate_acceptance < 0.35:
            lease_ms *= 1.5
        elif conv_state.last_intermediate_acceptance >= 0.75 and r_eff >= 1:
            lease_ms *= 0.8

        elapsed = server_state.now_ms - conv_state.last_draft_trigger_ms
        if conv_state.last_draft_trigger_ms >= 0 and elapsed < lease_ms:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="lease_active")

        delta_words = len(words) - conv_state.last_draft_word_count
        if r_eff >= 1 and delta_words < self.min_delta_words and elapsed < 2.0 * lease_ms:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="insufficient_growth")

        if server_state.p0_queue_len > 0 or server_state.p0_active_count > 0:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="foreground_busy")

        if server_state.p1_queue_len + server_state.p1_active_drafts >= self.max_p1_concurrent:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="p1_cap")

        if server_state.current_batch_size >= server_state.max_batch_size:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="batch_full")

        credit = self._refill_bucket(server_state.now_ms)
        est_write = min(self.bucket_capacity_ms * 0.9, server_state.ema_p1_write_ms or 80.0)
        if credit < est_write:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="write_bucket_empty")

        budget = _reuse_scaled_budget(
            conv_state, self.min_budget_tokens, self.max_budget_tokens, readiness
        )
        return DraftDecision(True, budget, reason="lease_backoff_admit")


class ProbabilisticProbationController(_DecoupledPiggybackMixin):
    """ProbCache occupancy-decay admission + 2Q/SLRU Probation->Protected tiers."""

    name = "prob_probation"

    def __init__(
        self,
        cooldown_ms: float = 500.0,
        min_words: int = 3,
        probation_budget: int = 6,
        min_protected_budget: int = 8,
        max_protected_budget: int = 22,
        max_p1_concurrent: int = 2,
        promote_threshold: float = 0.5,
        demote_threshold: float = 0.25,
    ) -> None:
        self.cooldown_ms = float(cooldown_ms)
        self.min_words = int(min_words)
        self.probation_budget = int(probation_budget)
        self.min_protected_budget = int(min_protected_budget)
        self.max_protected_budget = int(max_protected_budget)
        self.max_p1_concurrent = int(max_p1_concurrent)
        self.promote_threshold = float(promote_threshold)
        self.demote_threshold = float(demote_threshold)

    def on_p1_write_complete(
        self,
        conv_state: ConversationState,
        is_verify: bool,
        step_ms: float,
        accepted_count: int,
        prior_count: int,
        emitted_count: int,
        server_state: ServerState,
    ) -> None:
        if not is_verify or prior_count <= 0:
            return
        survival = accepted_count / float(prior_count)
        if survival >= self.promote_threshold:
            conv_state.probation_hits += 1
            conv_state.draft_tier = "protected"
        elif survival < self.demote_threshold:
            conv_state.draft_tier = "probation"

    def select_p1_eviction_index(
        self,
        candidates: Sequence[ActiveDraftInfo],
        conv_states: Dict[str, ConversationState],
        server_state: ServerState,
    ) -> int:
        if not candidates:
            return 0
        # Evict Probation drafts first (fewest tokens first); only touch Protected last
        def _evict_rank(idx: int) -> Tuple[int, float, int]:
            c = candidates[idx]
            tier_rank = 0 if c.tier == "probation" else 1
            conv = conv_states.get(c.conversation_id)
            ema = conv.accepted_draft_ema if conv is not None else 0.0
            return (tier_rank, ema, c.generated_len)

        return min(range(len(candidates)), key=_evict_rank)

    def decide(self, conv_state: ConversationState, server_state: ServerState) -> DraftDecision:
        if self.is_revised(conv_state):
            conv_state.draft_tier = "probation"
            return DraftDecision(False, 0, discard_existing_draft=True, reason="prob_revision")

        words = _clean_words(conv_state.current_partial_text)
        if len(words) < self.min_words:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="too_short")

        readiness = self.readiness_score(conv_state)
        if not self._passes_readiness_gate(words, readiness, conv_state, server_state, 0.40):
            return DraftDecision(False, 0, keep_active_decoding=True, reason="unready_tail")

        elapsed = server_state.now_ms - conv_state.last_draft_trigger_ms
        if conv_state.last_draft_trigger_ms >= 0 and elapsed < self.cooldown_ms:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="cooldown")

        if server_state.p0_queue_len > 0 or server_state.p0_active_count > 0:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="foreground_busy")

        if server_state.p1_queue_len + server_state.p1_active_drafts >= self.max_p1_concurrent:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="p1_cap")

        if server_state.current_batch_size >= server_state.max_batch_size:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="batch_full")

        occupancy = (
            server_state.p0_active_count + server_state.p1_active_drafts + server_state.p1_queue_len
        ) / float(max(1, server_state.max_batch_size))
        decay = 1.0 / (1.0 + 0.6 * conv_state.turn_refresh_count)
        p_admit = _clamp(
            ((1.0 - min(1.0, occupancy)) ** 2.0)
            * (0.35 + 0.65 * readiness)
            * (0.25 + 0.75 * conv_state.last_intermediate_acceptance)
            * decay,
            0.0,
            1.0,
        )
        u_hash = _stable_unit_hash(
            conv_state.conversation_id,
            conv_state.turn_id,
            conv_state.partial_version,
            salt=self.name,
        )
        if u_hash >= p_admit:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="prob_admit_reject")

        if (
            conv_state.turn_refresh_count == 0
            and readiness >= 0.85
            and conv_state.accepted_draft_ema >= 8.0
        ):
            conv_state.draft_tier = "protected"

        if conv_state.draft_tier == "protected":
            budget = _reuse_scaled_budget(
                conv_state, self.min_protected_budget, self.max_protected_budget, readiness
            )
            reason = "protected_admit"
        else:
            budget = (
                self.probation_budget + 4
                if self._gpu_fully_idle(server_state)
                else self.probation_budget
            )
            reason = "probation_admit"
        return DraftDecision(True, budget, reason=reason)


class GDSFUtilitySchedulerController(_DecoupledPiggybackMixin):
    """GreedyDual-Size-Frequency cost-aware utility-per-ms cache scheduler."""

    name = "gdsf_utility"

    def __init__(
        self,
        cooldown_ms: float = 500.0,
        min_words: int = 3,
        min_budget_tokens: int = 6,
        max_budget_tokens: int = 20,
        max_p1_concurrent: int = 2,
        min_roi: float = 0.85,
        max_queue_age_ms: float = 250.0,
    ) -> None:
        self.cooldown_ms = float(cooldown_ms)
        self.min_words = int(min_words)
        self.min_budget_tokens = int(min_budget_tokens)
        self.max_budget_tokens = int(max_budget_tokens)
        self.max_p1_concurrent = int(max_p1_concurrent)
        self.min_roi = float(min_roi)
        self.max_queue_age_ms = float(max_queue_age_ms)
        self.l_clock: float = 0.0

    def _expected_savings_and_cost(
        self,
        conv_state: Optional[ConversationState],
        partial_text: str,
        budget_tokens: int,
        server_state: ServerState,
    ) -> Tuple[float, float]:
        decode_ms = server_state.ema_decode_step_ms or 20.0
        write_ms = server_state.ema_p1_write_ms or 80.0
        readiness = self.readiness_score(conv_state) if conv_state is not None else 0.5
        if conv_state is not None:
            ema = conv_state.accepted_draft_ema
            acc = conv_state.last_intermediate_acceptance
            refresh = conv_state.turn_refresh_count
        else:
            ema = 8.0
            acc = 0.5
            refresh = 0
        e_acc = max(
            1.0,
            min(float(budget_tokens), ema)
            * (0.3 + 0.7 * readiness)
            * (0.25 + 0.75 * acc)
            / (1.0 + 0.5 * refresh),
        )
        v_ms = e_acc * decode_ms
        c_ms = write_ms + (2.0 * decode_ms * server_state.p0_active_count)
        return v_ms, max(1.0, c_ms)

    def _queued_priority(
        self,
        queued: QueuedDraftInfo,
        conv_state: Optional[ConversationState],
        server_state: ServerState,
    ) -> float:
        v_ms, c_ms = self._expected_savings_and_cost(
            conv_state, queued.partial_text, queued.remaining_budget, server_state
        )
        return self.l_clock + max(0.0, v_ms - 0.35 * c_ms) / c_ms

    def _active_priority(
        self,
        active: ActiveDraftInfo,
        conv_state: Optional[ConversationState],
        server_state: ServerState,
    ) -> float:
        decode_ms = server_state.ema_decode_step_ms or 20.0
        acc = conv_state.last_intermediate_acceptance if conv_state is not None else 0.5
        marginal_cost = max(2.0, 0.15 * decode_ms)
        value_ms = max(1.0, float(active.generated_len)) * decode_ms * acc
        return self.l_clock + value_ms / marginal_cost

    def should_drop_queued_p1(
        self,
        conv_state: Optional[ConversationState],
        queued: QueuedDraftInfo,
        server_state: ServerState,
    ) -> bool:
        if server_state.p0_queue_len > 0:
            return True
        if server_state.now_ms - queued.enqueued_ms > self.max_queue_age_ms:
            return True
        if conv_state is not None and conv_state.partial_version > queued.partial_version:
            return True
        return False

    def select_p1_prefill_index(
        self,
        candidates: Sequence[QueuedDraftInfo],
        conv_states: Dict[str, ConversationState],
        server_state: ServerState,
    ) -> int:
        if not candidates:
            return 0
        return max(
            range(len(candidates)),
            key=lambda i: self._queued_priority(
                candidates[i], conv_states.get(candidates[i].conversation_id), server_state
            ),
        )

    def select_p1_eviction_index(
        self,
        candidates: Sequence[ActiveDraftInfo],
        conv_states: Dict[str, ConversationState],
        server_state: ServerState,
    ) -> int:
        if not candidates:
            return 0
        return min(
            range(len(candidates)),
            key=lambda i: self._active_priority(
                candidates[i], conv_states.get(candidates[i].conversation_id), server_state
            ),
        )

    def on_p1_evicted(
        self,
        conv_state: ConversationState,
        active: ActiveDraftInfo,
        server_state: ServerState,
    ) -> None:
        h_val = self._active_priority(active, conv_state, server_state)
        self.l_clock = max(self.l_clock, h_val)

    def decide(self, conv_state: ConversationState, server_state: ServerState) -> DraftDecision:
        if self.is_revised(conv_state):
            return DraftDecision(False, 0, discard_existing_draft=True, reason="gdsf_revision")

        words = _clean_words(conv_state.current_partial_text)
        if len(words) < self.min_words:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="too_short")

        readiness = self.readiness_score(conv_state)
        if not self._passes_readiness_gate(words, readiness, conv_state, server_state, 0.40):
            return DraftDecision(False, 0, keep_active_decoding=True, reason="unready_tail")

        interval_ms = self.cooldown_ms * (1.0 + 0.4 * conv_state.turn_refresh_count)
        elapsed = server_state.now_ms - conv_state.last_draft_trigger_ms
        if conv_state.last_draft_trigger_ms >= 0 and elapsed < interval_ms:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="cooldown")

        budget = _reuse_scaled_budget(
            conv_state, self.min_budget_tokens, self.max_budget_tokens, readiness
        )
        v_ms, _ = self._expected_savings_and_cost(
            conv_state, conv_state.current_partial_text, budget, server_state
        )
        write_ms = server_state.ema_p1_write_ms or 80.0
        if v_ms < self.min_roi * write_ms:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="low_roi")

        if server_state.p0_queue_len > 0 or server_state.p0_active_count > 0:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="foreground_busy")

        if server_state.p1_queue_len + server_state.p1_active_drafts >= self.max_p1_concurrent:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="p1_cap")

        if server_state.current_batch_size >= server_state.max_batch_size:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="batch_full")

        return DraftDecision(True, budget, reason="gdsf_admit")


class ARCShadowCongestionController(_DecoupledPiggybackMixin):
    """ARC ghost-hit tracking + AIMD queue-wait congestion control."""

    name = "arc_shadow"

    def __init__(
        self,
        cooldown_ms: float = 500.0,
        min_words: int = 3,
        min_budget_tokens: int = 6,
        max_budget_tokens: int = 20,
        w_target_ms: float = 20.0,
        initial_p_admit: float = 0.85,
        initial_m_p1: float = 1.5,
        max_queue_age_ms: float = 250.0,
    ) -> None:
        self.cooldown_ms = float(cooldown_ms)
        self.min_words = int(min_words)
        self.min_budget_tokens = int(min_budget_tokens)
        self.max_budget_tokens = int(max_budget_tokens)
        self.w_target_ms = float(w_target_ms)
        self.p_admit = float(initial_p_admit)
        self.m_p1 = float(initial_m_p1)
        self.max_queue_age_ms = float(max_queue_age_ms)
        self.ema_queue_wait_ms: float = 0.0
        self.ema_shadow_hit: float = 0.5
        self.ema_realized_acc: float = 0.35
        self._recent_p1_writes: int = 0
        self._ghost_partials: Dict[Tuple[str, int], str] = {}

    def on_p1_write_complete(
        self,
        conv_state: ConversationState,
        is_verify: bool,
        step_ms: float,
        accepted_count: int,
        prior_count: int,
        emitted_count: int,
        server_state: ServerState,
    ) -> None:
        self._recent_p1_writes = min(8, self._recent_p1_writes + 1)

    def _record_ghost(self, conv_state: ConversationState) -> None:
        if conv_state.turn_refresh_count == 0 and not conv_state.active_draft_tokens:
            self._ghost_partials[(conv_state.conversation_id, conv_state.turn_id)] = (
                conv_state.current_partial_text
            )

    def should_drop_queued_p1(
        self,
        conv_state: Optional[ConversationState],
        queued: QueuedDraftInfo,
        server_state: ServerState,
    ) -> bool:
        if server_state.p0_queue_len > 0:
            return True
        return (server_state.now_ms - queued.enqueued_ms) > self.max_queue_age_ms

    def on_turn_completed(
        self,
        conv_state: ConversationState,
        accepted_tokens: int,
        drafted_tokens: int,
        queue_wait_ms: float,
        final_text: str,
    ) -> None:
        self.ema_queue_wait_ms = 0.75 * self.ema_queue_wait_ms + 0.25 * float(queue_wait_ms)
        ghost_text = self._ghost_partials.pop((conv_state.conversation_id, conv_state.turn_id), None)
        if drafted_tokens == 0 and ghost_text is not None:
            g_words = _clean_words(ghost_text)
            f_words = _clean_words(final_text)
            if detect_revision_cue(ghost_text, final_text) or not f_words:
                ghost_hit = 0.0
            else:
                prefix_match = 0
                for gw, fw in zip(g_words, f_words):
                    if gw == fw:
                        prefix_match += 1
                    else:
                        break
                ghost_hit = 1.0 if (prefix_match / float(len(f_words))) >= 0.65 else 0.0
            self.ema_shadow_hit = 0.75 * self.ema_shadow_hit + 0.25 * ghost_hit
        elif drafted_tokens > 0:
            self.ema_realized_acc = 0.75 * self.ema_realized_acc + 0.25 * (
                accepted_tokens / float(drafted_tokens)
            )

        caused_by_p1 = self._recent_p1_writes > 0
        if self._recent_p1_writes > 0:
            self._recent_p1_writes -= 1

        if queue_wait_ms > self.w_target_ms and caused_by_p1:
            self.p_admit = max(0.10, self.p_admit * 0.80)
            self.m_p1 = max(1.0, self.m_p1 - 0.35)
        elif self.ema_queue_wait_ms <= 0.75 * self.w_target_ms:
            if self.ema_shadow_hit >= 0.45 or self.ema_realized_acc >= 0.30:
                self.p_admit = min(1.0, self.p_admit + 0.04 + 0.06 * self.ema_shadow_hit)
                self.m_p1 = min(2.0, self.m_p1 + 0.15)
            else:
                self.p_admit = max(0.10, self.p_admit * 0.92)

    def decide(self, conv_state: ConversationState, server_state: ServerState) -> DraftDecision:
        if self.is_revised(conv_state):
            return DraftDecision(False, 0, discard_existing_draft=True, reason="arc_revision")

        words = _clean_words(conv_state.current_partial_text)
        if len(words) < self.min_words:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="too_short")

        readiness = self.readiness_score(conv_state)
        if not self._passes_readiness_gate(words, readiness, conv_state, server_state, 0.40):
            return DraftDecision(False, 0, keep_active_decoding=True, reason="unready_tail")

        interval_ms = min(6000.0, self.cooldown_ms * (1.5 ** conv_state.turn_refresh_count))
        elapsed = server_state.now_ms - conv_state.last_draft_trigger_ms
        if conv_state.last_draft_trigger_ms >= 0 and elapsed < interval_ms:
            return DraftDecision(False, 0, keep_active_decoding=True, reason="cooldown")

        cap = max(1, min(2, int(self.m_p1)))
        if (
            server_state.p0_queue_len > 0
            or server_state.p0_active_count > 0
            or (server_state.p1_queue_len + server_state.p1_active_drafts) >= cap
            or server_state.current_batch_size >= server_state.max_batch_size
        ):
            self._record_ghost(conv_state)
            return DraftDecision(False, 0, keep_active_decoding=True, reason="arc_busy")

        p_eff = _clamp(
            self.p_admit * (0.4 + 0.6 * readiness) / (1.0 + 0.4 * conv_state.turn_refresh_count),
            0.0,
            1.0,
        )
        u_hash = _stable_unit_hash(
            conv_state.conversation_id,
            conv_state.turn_id,
            conv_state.partial_version,
            salt=self.name,
        )
        if u_hash >= p_eff:
            self._record_ghost(conv_state)
            return DraftDecision(False, 0, keep_active_decoding=True, reason="arc_shadow_skip")

        raw_budget = round(conv_state.accepted_draft_ema * (0.6 + 0.8 * self.ema_realized_acc))
        budget = max(self.min_budget_tokens, min(self.max_budget_tokens, raw_budget))
        return DraftDecision(True, budget, reason="arc_admit")


_CONTROLLER_REGISTRY: Dict[str, Any] = {
    "no_draft": NoDraftController,
    "fixed_interval": FixedIntervalController,
    "always_draft": FixedIntervalController,
    "reuse_only": ReuseOnlyController,
    "load_reuse_adaptive": LoadReuseAdaptiveController,
    "stability_skip": StabilitySkipController,
    "lease_backoff": LeaseBackoffGateController,
    "prob_probation": ProbabilisticProbationController,
    "gdsf_utility": GDSFUtilitySchedulerController,
    "arc_shadow": ARCShadowCongestionController,
}


def make_controller(name: str, **kwargs: Any) -> BaseController:
    """Instantiate a baseline controller by policy name."""
    key = name.strip().lower()
    if key not in _CONTROLLER_REGISTRY:
        valid = ", ".join(sorted(_CONTROLLER_REGISTRY.keys()))
        raise ValueError(f"Unknown controller {name!r}. Valid names: {valid}")
    cls = _CONTROLLER_REGISTRY[key]
    return cls(**kwargs)

