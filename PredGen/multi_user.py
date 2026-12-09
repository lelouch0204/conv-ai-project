"""Multi-user PredGen replay on one vLLM engine with a shared virtual clock.

Every user turn is a PredGen state machine (wait, draft or interrupt mode, with
the same semantics as ``vllm_predgen.replay``). Each tick runs one batched
``engine.step()`` for all users. The virtual clock advances by the measured
duration of each tick and jumps ahead when the GPU is idle, so speech time
costs nothing but GPU contention between users is measured.

Besides the replay modes there is a ``check`` mode for controlled experiments:
it drafts once, then on every poll only verifies the draft against the newest
partial transcript (prefill work) and never extends it (no decode work).

Turn arrivals follow a fixed schedule (closed-loop N users, or Poisson open-loop
conversation arrivals; independent of the mode), so every arm
sees the same offered load.
"""

from __future__ import annotations

import argparse
from collections import deque
import heapq
from dataclasses import dataclass, field
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, median
import time
from types import SimpleNamespace
from typing import Any, Callable

from PredGen.vllm_predgen import MODES, SYSTEM_MESSAGE, PredGenEngine

ALL_MODES = MODES + ("check",)
# wordskip arm: the partial counts as unfinished if it ends on one of these words
SKIP_TAILS = {"a", "an", "the", "for", "in", "of", "on", "to", "with", "at", "by", "from"}


def parse_policy(name: str, default_eps: float) -> tuple[str, bool, float | None, bool]:
    """Policy name -> (base mode, draft priority, gate eps, verify only on change).

    Plain modes pass through. Draft policies run interrupt mode with extras,
    written in this order and combinable (e.g. "priochangegated0.25"):
      prio         drafts get low vLLM priority (needs --priority-engine)
      onchange     verify only when the transcript changed; with an unchanged
                   transcript keep extending, and stay idle once the draft is
                   finished ("change" is accepted as a short form when combined)
      gated[EPS]   while busy, each new partial drafts with probability EPS
    """
    if name in ("oracle", "readiness", "wordskip"):
        # onchange drafting. oracle: unstable prompts wait (switched per turn by
        # MultiUserReplay). readiness: draft only once LiveKit, run live on CPU
        # workers, has scored the current partial as ready. wordskip: skip the final
        # verify when the draft's partial ends on a SKIP_TAILS word and the last
        # intermediate verify accepted < half the draft.
        return "interrupt", False, None, True
    rest = name
    prio = rest.startswith("prio")
    rest = rest[4:] if prio else rest
    onchange = False
    for word in ("onchange", "change"):
        if rest.startswith(word):
            onchange, rest = True, rest[len(word):]
            break
    eps = None
    if rest.startswith("gated"):
        eps = float(rest[5:]) if rest[5:] else default_eps
        rest = ""
    if prio or onchange or eps is not None:
        if rest:
            raise ValueError(f"unknown policy {name!r}")
        return "interrupt", prio, eps, onchange
    if name not in ALL_MODES:
        raise ValueError(f"unknown policy {name!r}")
    return name, False, None, False
from src.engine.base import find_first_sentence_token_index


@dataclass
class Settings:
    chars_per_minute: float = 600
    start_seconds: float = 5
    initial_tokens: int = 30
    update_tokens: int = 10
    max_new_tokens: int = 256
    # Load gate for "gated" policies: above gate_ms (recent mean engine step
    # time) the GPU counts as busy; it counts as free again below gate_resume_ms.
    gate_ms: float = 35.0
    gate_resume_ms: float = 32.0
    gate_window_s: float = 0.5
    gate_eps: float = 0.25   # default draft probability while busy
    gate_seed: int = 0


@dataclass
class Turn:
    key: str
    prompt_index: int
    prompt: str
    user: int
    mode: str
    arrival: float          # virtual seconds
    input_end: float
    phase: str = "pending"  # pending -> listening -> final -> done
    history: list | None = None  # earlier messages of this conversation (no system)
    candidate: list[int] = field(default_factory=list)
    # In-flight request
    req: str | None = None
    req_kind: str | None = None  # extend | verify | final_verify | final_gen
    req_prompt_ids: list[int] = field(default_factory=list)
    req_prefix: list[int] = field(default_factory=list)
    req_draft: list[int] = field(default_factory=list)
    req_tokens: list[int] = field(default_factory=list)
    req_prompt_logprobs: list = field(default_factory=list)
    req_len: int = 0              # tokens sent with the request
    req_started: bool = False     # has produced output (prefill done)
    # Metrics
    updates: int = 0
    interrupted: int = 0
    drafted_tokens: int = 0
    final_start: float | None = None
    final_candidate_len: int = 0
    final_accepted: int = 0
    ttfs: float | None = None
    checked_tokens: int = 0
    done_time: float | None = None
    response: list[int] = field(default_factory=list)
    # Draft policy (set by MultiUserReplay from the mode name)
    policy: str = ""
    low_priority_drafts: bool = False
    gate_eps: float | None = None
    gate_rng: Any = None
    gate_partial: str | None = None   # partial the current gate decision is for
    gate_skip: bool = False
    gate_skips: int = 0               # partials skipped by the gate
    verify_on_change: bool = False
    last_partial: str | None = None   # transcript of the last verify/extend sent
    draft_finished: bool = False      # draft already ends the answer (EOS/limit)
    verifies_skipped: int = 0         # redundant verifies avoided by onchange
    idle_ticks: int = 0               # ticks spent waiting for a new word
    verifies: int = 0                 # intermediate verify requests sent while speaking
    extends: int = 0                  # draft extend requests sent while speaking
    last_acceptance: float = 1.0      # fraction of draft kept at the last intermediate verify
    final_verify_skipped: bool = False
    # readiness arm: decision from the newest score that has come back (default: don't draft)
    ready: bool = False
    scored_partial: str | None = None  # last partial sent to the scorer
    score_seq: int = 0
    applied_seq: int = -1
    word_times: list[float] | None = None

    def record(self) -> dict:
        def ms(x):
            return None if x is None else x * 1000
        return {
            "type": "turn", "key": self.key, "prompt_index": self.prompt_index,
            "prompt_sha": _prompt_key(self.prompt), "history_messages": len(self.history or []),
            "user": self.user, "mode": self.mode, "policy": self.policy or self.mode,
            "gate_skips": self.gate_skips, "verifies_skipped": self.verifies_skipped,
            "arrival_s": self.arrival, "input_end_s": self.input_end,
            "input_seconds": self.input_end - self.arrival,
            "final_poll_delay_ms": ms(self.final_start - self.input_end),
            "ttfs_ms": ms(None if self.ttfs is None else self.ttfs - self.input_end),
            "post_input_completion_ms": ms(self.done_time - self.input_end),
            "updates": self.updates, "interrupted_blocks": self.interrupted,
            "drafted_tokens": self.drafted_tokens,
            "final_candidate_len": self.final_candidate_len,
            "final_accepted": self.final_accepted,
            "final_verify_skipped": self.final_verify_skipped,
            "verifies": self.verifies, "extends": self.extends,
            "final_verified": self.final_candidate_len > 0 and not self.final_verify_skipped,
            "response_tokens": self.response,
        }


def build_schedule(
    prompts: list[str], users: int, modes: list[str], settings: Settings,
    *, gap_seconds: float, stagger_seconds: float, seed: int,
) -> list[Turn]:
    """Deal prompts round-robin to users; each user speaks turns back to back.

    A user's next turn starts ``gap_seconds`` after their previous speech ends
    (time to hear the reply). Modes are assigned to users round-robin, so
    ``["wait", "interrupt"]`` makes a mixed arm.
    """
    rng = random.Random(seed)
    cps = settings.chars_per_minute / 60
    next_start = [rng.uniform(0, stagger_seconds) for _ in range(users)]
    turns = []
    for index, prompt in enumerate(prompts):
        user = index % users
        arrival = next_start[user]
        input_end = arrival + len(prompt) / cps
        next_start[user] = input_end + gap_seconds
        turns.append(Turn(
            key=f"u{user}-p{index}", prompt_index=index, prompt=prompt, user=user,
            mode=modes[user % len(modes)], arrival=arrival, input_end=input_end,
        ))
    return turns


def poisson_schedule(
    prompts: list[str], rate_per_minute: float, modes: list[str], settings: Settings,
    *, turns_per_conversation: int, gap_seconds: float, seed: int,
) -> list[Turn]:
    """Open-loop load: conversations arrive as a Poisson process.

    Mirrors ``src/simulator/workload.generate_workload_schedule``: conversation
    start times have exponential gaps at ``rate_per_minute``; within a
    conversation, each turn starts ``gap_seconds`` after the previous speech
    ends. LMSYS prompts are single-turn, so consecutive prompts are grouped into
    conversations of ``turns_per_conversation``. Each conversation is one user.
    """
    if rate_per_minute <= 0:
        raise ValueError("rate_per_minute must be > 0")
    rng = random.Random(seed)
    cps = settings.chars_per_minute / 60
    turns, start = [], 0.0
    for conv, first in enumerate(range(0, len(prompts), turns_per_conversation)):
        if conv:
            start += rng.expovariate(rate_per_minute / 60)
        arrival = start
        for index in range(first, min(first + turns_per_conversation, len(prompts))):
            input_end = arrival + len(prompts[index]) / cps
            turns.append(Turn(
                key=f"c{conv}-p{index}", prompt_index=index, prompt=prompts[index], user=conv,
                mode=modes[conv % len(modes)], arrival=arrival, input_end=input_end,
            ))
            arrival = input_end + gap_seconds
    return turns


def conversation_schedule(
    conversations: list[list[tuple[str, list | None]]], modes: list[str], settings: Settings,
    *, arrival: str, gap_seconds: float, seed: int, rate_per_minute: float | None = None,
    users: int | None = None, stagger_seconds: float = 10.0,
) -> list[Turn]:
    """Schedule real multi-turn conversations (e.g. MT-Bench).

    Each conversation is a list of (prompt, history) turns and belongs to one
    user; a turn starts ``gap_seconds`` after the previous turn's speech ends.
    ``arrival="poisson"``: conversations start as a Poisson process at
    ``rate_per_minute``. ``arrival="closed"``: ``users`` users take
    conversations round-robin, back to back.
    """
    rng = random.Random(seed)
    cps = settings.chars_per_minute / 60
    turns: list[Turn] = []
    index = 0
    if arrival == "poisson":
        if not rate_per_minute or rate_per_minute <= 0:
            raise ValueError("rate_per_minute must be > 0")
        starts, t = [], 0.0
        for c in range(len(conversations)):
            if c:
                t += rng.expovariate(rate_per_minute / 60)
            starts.append(t)
        owner = list(range(len(conversations)))
    else:
        if not users:
            raise ValueError("users must be > 0")
        next_start = [rng.uniform(0, stagger_seconds) for _ in range(users)]
        starts, owner = [], []
    for c, conv in enumerate(conversations):
        if arrival == "poisson":
            user, start = owner[c], starts[c]
        else:
            user = c % users
            start = next_start[user]
        t = start
        for ti, (prompt, history) in enumerate(conv):
            input_end = t + len(prompt) / cps
            turns.append(Turn(
                key=f"c{c}t{ti}-p{index}", prompt_index=index, prompt=prompt, user=user,
                mode=modes[user % len(modes)], arrival=t, input_end=input_end,
                history=history or None,
            ))
            index += 1
            t = input_end + gap_seconds
        if arrival != "poisson":
            next_start[user] = t
    return turns


MT_BENCH_DIR = Path(__file__).resolve().parents[1] / "data" / "mt_bench"


def load_mt_bench(splits: list[str]) -> list[list[tuple[str, list | None]]]:
    """MT-Bench traces (from main's data/mt_bench) as conversations of
    (final transcript, fixed history) turns, ordered by conversation and turn."""
    by_conv: dict[str, list[dict]] = {}
    for split in splits:
        for line in (MT_BENCH_DIR / f"{split}.jsonl").open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                by_conv.setdefault(r["conversation_id"], []).append(r)
    convs = []
    for cid in sorted(by_conv):
        rows = sorted(by_conv[cid], key=lambda r: r["turn_id"])
        convs.append([(r["final"]["text"], r["history"]) for r in rows])
    return convs


class MultiUserReplay:
    def __init__(
        self, engine: PredGenEngine, turns: list[Turn], settings: Settings,
        clock: Callable[[], float] = time.perf_counter,
        stable_prompts: set[str] | None = None,
        readiness_fn: Callable[[str], tuple[float, float, float]] | None = None,
        readiness_pool: Any = None,
        readiness_workers: int = 1,
        readiness_threshold: float = 0.5,
    ) -> None:
        self.engine = engine
        # readiness_fn(text) -> (score, service_ms, start wall time), run on readiness_pool
        self.readiness_fn = readiness_fn
        self.readiness_pool = readiness_pool
        self.readiness_threshold = readiness_threshold
        self.worker_free = [0.0] * readiness_workers  # virtual time each CPU worker is free
        self.score_queue: deque = deque()   # submitted, result not collected yet (FIFO)
        self.scheduled: list = []           # heap of (virtual done time, n, request)
        self.n_scheduled = 0
        self.readiness_log: list[dict] = []
        self.core = engine.llm.llm_engine
        self.turns = turns
        self.s = settings
        self.cps = settings.chars_per_minute / 60
        self.clock = clock
        self.history = [{"role": "system", "content": SYSTEM_MESSAGE}]
        self.owner: dict[str, Turn] = {}
        self.counter = 0
        self.now = 0.0
        self.ticks = 0
        self.batch_sizes: list[int] = []
        self.step_log: list[dict] = []  # one entry per engine step
        self.busy = False                 # load gate state (with hysteresis)
        self.busy_ticks = 0
        for turn in turns:
            turn.policy = turn.policy or turn.mode
            (turn.mode, turn.low_priority_drafts, turn.gate_eps,
             turn.verify_on_change) = parse_policy(turn.policy, settings.gate_eps)
            if turn.gate_eps is not None:
                turn.gate_rng = random.Random(f"{settings.gate_seed}-{turn.key}")
            if turn.policy == "oracle":
                if stable_prompts is None:
                    raise ValueError("oracle arm needs stability labels")
                if _prompt_key(turn.prompt) not in stable_prompts:
                    turn.mode, turn.verify_on_change = "wait", False
            if turn.policy == "readiness" and readiness_pool is None:
                raise ValueError("readiness arm needs a LiveKit worker pool")

    # ---------------------------------------------------------------- requests
    def _submit(self, turn: Turn, kind: str, prompt_ids: list[int], params: Any,
                *, prefix: list[int] | None = None, draft: list[int] | None = None) -> None:
        self.counter += 1
        rid = f"{turn.key}-{kind}-{self.counter}"
        if turn.low_priority_drafts:
            # Lower value = scheduled first. Finals 0, drafts 1.
            self.core.add_request(rid, {"prompt_token_ids": prompt_ids}, params,
                                  priority=0 if kind.startswith("final") else 1)
        else:
            self.core.add_request(rid, {"prompt_token_ids": prompt_ids}, params)
        self.owner[rid] = turn
        turn.req, turn.req_kind = rid, kind
        turn.req_prompt_ids = prompt_ids
        turn.req_prefix = list(prefix or [])
        turn.req_draft = list(draft or [])
        turn.req_tokens = []
        turn.req_prompt_logprobs = []
        turn.req_len = len(prompt_ids)
        turn.req_started = False

    def _clear(self, turn: Turn) -> None:
        self.owner.pop(turn.req, None)
        turn.req = turn.req_kind = None

    def _strip(self, tokens: list[int]) -> list[int]:
        for i, tok in enumerate(tokens):
            if tok in self.engine.stop_token_ids:
                return tokens[:i]
        return tokens

    def _partial(self, turn: Turn) -> str:
        words = turn.prompt[: int((self.now - turn.arrival) * self.cps)].split()
        return " ".join(words[:-1])

    def _hist(self, turn: Turn) -> list:
        return self.history + list(turn.history or [])

    # --------------------------------------------------------------- load gate
    def _update_busy(self) -> None:
        cutoff = self.now - self.s.gate_window_s
        recent = []
        for entry in reversed(self.step_log):
            if entry["t"] < cutoff:
                break
            recent.append(entry["step_ms"])
        load = mean(recent) if recent else 0.0
        if self.busy and load < self.s.gate_resume_ms:
            self.busy = False
        elif not self.busy and load > self.s.gate_ms:
            self.busy = True

    def _gate_allows(self, turn: Turn) -> bool:
        """One coin per new partial while busy; free GPU always drafts."""
        if turn.gate_eps is None or not self.busy:
            turn.gate_partial = None
            return True
        partial = self._partial(turn)
        if partial != turn.gate_partial:
            turn.gate_partial = partial
            turn.gate_skip = turn.gate_rng.random() >= turn.gate_eps
            turn.gate_skips += turn.gate_skip
        return not turn.gate_skip

    def _ready(self, turn: Turn) -> bool:
        """Readiness arm: draft/verify/extend only on the latest score that has come back."""
        if turn.policy != "readiness":
            return True
        return turn.ready

    def _skip_final_verify(self, turn: Turn) -> bool:
        """wordskip: the draft's partial ends mid-phrase and was already falling apart."""
        if turn.policy != "wordskip" or not turn.candidate:
            return False
        words = (turn.last_partial or "").split()
        not_ready = bool(words) and words[-1].strip(".,?!;:").lower() in SKIP_TAILS
        return not_ready and turn.last_acceptance < 0.5

    # ------------------------------------------------- live readiness scoring
    def _next_word_time(self, turn: Turn) -> float:
        """Virtual time at which this turn's partial next gains a word."""
        if turn.word_times is None:
            starts = [m.start() for m in re.finditer(r"\S+", turn.prompt)]
            # _partial drops the word being typed, so word i joins once word i+1 starts
            turn.word_times = [turn.arrival + (c + 1) / self.cps + 1e-6 for c in starts[1:]]
        for t in turn.word_times:
            if t > self.now:
                return min(t, turn.input_end)
        return turn.input_end

    def _submit_scores(self, active: list[Turn]) -> None:
        """Send every new partial of a speaking readiness turn to the CPU workers."""
        for turn in active:
            if turn.policy != "readiness" or not turn.arrival <= self.now < turn.input_end:
                continue
            partial = self._partial(turn)
            if partial and partial != turn.scored_partial:
                turn.scored_partial = partial
                self.score_queue.append({
                    "turn": turn, "partial": partial, "seq": turn.score_seq,
                    "submit_v": self.now, "submit_wall": time.time(),
                    "future": self.readiness_pool.submit(self.readiness_fn, partial)})
                turn.score_seq += 1

    def _collect_scores(self, block: bool) -> None:
        """Stamp finished calls with when they become available, in submission order.

        A call starts when its partial arrived or when the earliest CPU worker
        frees up (queue wait), whichever is later, and is available after its
        measured latency. Scoring never advances the virtual clock itself."""
        while self.score_queue and (block or self.score_queue[0]["future"].done()):
            req = self.score_queue.popleft()
            score, service_ms, started_wall = req["future"].result()
            k = min(range(len(self.worker_free)), key=self.worker_free.__getitem__)
            start_v = max(req["submit_v"], self.worker_free[k])
            done_v = start_v + service_ms / 1000
            self.worker_free[k] = done_v
            req.update(score=score, service_ms=service_ms, start_v=start_v, done_v=done_v,
                       wall_queue_ms=max(0.0, (started_wall - req["submit_wall"]) * 1000))
            self.n_scheduled += 1
            heapq.heappush(self.scheduled, (done_v, self.n_scheduled, req))

    def _apply_scores(self, flush: bool = False) -> None:
        """A decision changes only once the virtual clock reaches its score's time.
        flush: at the end of the run, log calls still in flight (never applied)."""
        while self.scheduled and (flush or self.scheduled[0][0] <= self.now):
            _, _, req = heapq.heappop(self.scheduled)
            turn = req["turn"]
            ready = req["score"] >= self.readiness_threshold
            fresh = req["seq"] > turn.applied_seq  # an older partial finishing late is ignored
            if flush and req["done_v"] > self.now:
                fresh = False
            elif fresh:
                turn.applied_seq, turn.ready = req["seq"], ready
            self.readiness_log.append({
                "turn": turn.key, "partial": req["partial"], "words": len(req["partial"].split()),
                "submit_s": req["submit_v"], "start_s": req["start_v"], "done_s": req["done_v"],
                "applied_s": None if req["done_v"] > self.now else self.now,
                "queue_ms": (req["start_v"] - req["submit_v"]) * 1000,
                "service_ms": req["service_ms"], "wall_queue_ms": req["wall_queue_ms"],
                "score": req["score"], "ready": ready, "stale": not fresh,
                "after_speech": req["done_v"] >= turn.input_end,
            })

    # ------------------------------------------------------------ transitions
    def _start_update(self, turn: Turn) -> None:
        partial = self._partial(turn)
        unchanged = partial == turn.last_partial
        if turn.verify_on_change and turn.candidate and unchanged:
            # The draft was already checked against this exact transcript.
            budget_left = self.s.max_new_tokens - len(turn.candidate)
            if turn.draft_finished or budget_left <= 0:
                turn.idle_ticks += 1  # nothing useful to do until a new word
                return
            turn.verifies_skipped += 1
            turn.updates += 1
            prompt_ids = self.engine._format_prompt_ids(self._hist(turn), partial)
            self._extend(turn, prompt_ids, list(turn.candidate),
                         min(self.s.update_tokens, budget_left))
            return
        turn.last_partial = partial
        prompt_ids = self.engine._format_prompt_ids(self._hist(turn), partial)
        turn.updates += 1
        if turn.candidate:
            draft = turn.candidate[: self.s.max_new_tokens]
            turn.verifies += 1
            self._submit(turn, "verify", prompt_ids + draft,
                         self.engine.verification_params(len(prompt_ids), len(draft)),
                         draft=draft)
            turn.req_prompt_ids = prompt_ids  # verify needs the prompt length
        else:
            budget = self.s.initial_tokens if turn.updates == 1 else self.s.update_tokens
            self._extend(turn, prompt_ids, [], budget)

    def _extend(self, turn: Turn, prompt_ids: list[int], prefix: list[int], budget: int,
                kind: str = "extend") -> None:
        if kind == "extend":
            turn.extends += 1
        self._submit(turn, kind, prompt_ids + prefix,
                     self.engine._greedy_params(max_tokens=budget), prefix=prefix)
        turn.req_prompt_ids = prompt_ids

    def _start_final(self, turn: Turn) -> None:
        turn.phase = "final"
        turn.final_start = self.now
        prompt_ids = self.engine._format_prompt_ids(self._hist(turn), turn.prompt)
        turn.final_candidate_len = len(turn.candidate)
        if self._skip_final_verify(turn):
            turn.final_verify_skipped = True
            turn.candidate = []  # answer fresh, no verify
        if turn.candidate:
            draft = turn.candidate[: self.s.max_new_tokens]
            self._submit(turn, "final_verify", prompt_ids + draft,
                         self.engine.verification_params(len(prompt_ids), len(draft)),
                         draft=draft)
            turn.req_prompt_ids = prompt_ids
        else:
            self._extend(turn, prompt_ids, [], self.s.max_new_tokens, kind="final_gen")

    def _interrupt(self, turn: Turn) -> None:
        """Abort the in-flight draft request, keeping tokens generated so far."""
        self.core.abort_request([turn.req])
        if turn.req_kind == "extend":
            partial = self._strip(turn.req_tokens)
            turn.drafted_tokens += len(partial)
            turn.candidate = turn.req_prefix + partial
        # An aborted verify leaves the old candidate; the final verify checks it.
        turn.interrupted += 1
        self._clear(turn)

    def _observe(self, turn: Turn, tokens: list[int], t: float) -> None:
        if turn.ttfs is not None or not tokens:
            return
        if find_first_sentence_token_index(
            tokens, self.engine.tokens_to_text, min_tokens=1,
            fallback_tokens=len(tokens) + 1, start_index=turn.checked_tokens,
        ) is not None:
            turn.ttfs = t
        turn.checked_tokens = len(tokens)

    def _finish(self, turn: Turn, tokens: list[int], t: float) -> None:
        turn.response = tokens
        turn.done_time = t
        turn.phase = "done"
        self._clear(turn)

    def _advance(self, turn: Turn) -> None:
        """Start, interrupt or finalize work for one turn at the current time."""
        if turn.phase == "pending":
            if turn.mode == "wait":
                if self.now >= turn.input_end:
                    self._start_final(turn)
                return
            if self.now >= turn.arrival + min(self.s.start_seconds, turn.input_end - turn.arrival):
                turn.phase = "listening"
            else:
                return
        if turn.phase != "listening":
            return
        if self.now >= turn.input_end:
            if turn.req is not None and turn.mode in ("interrupt", "check"):
                self._interrupt(turn)
            if turn.req is None:  # draft mode waits for the running update
                self._start_final(turn)
        elif turn.req is None and self._gate_allows(turn) and self._ready(turn):
            self._start_update(turn)

    def _route(self, turn: Turn, out: Any, t: float) -> None:
        kind = turn.req_kind
        if kind in ("extend", "final_gen"):
            turn.req_tokens = list(out.outputs[0].token_ids)
            if kind == "final_gen":
                self._observe(turn, turn.req_prefix + turn.req_tokens, t)
            if not out.finished:
                return
            generated = self._strip(turn.req_tokens)
            if kind == "final_gen":
                self._finish(turn, turn.req_prefix + generated, t)
            else:
                turn.drafted_tokens += len(generated)
                turn.candidate = turn.req_prefix + generated
                turn.draft_finished = (len(generated) < len(turn.req_tokens)
                                       or len(turn.candidate) >= self.s.max_new_tokens)
                self._clear(turn)
            return

        # Prompt logprobs may arrive over several chunked-prefill steps,
        # either cumulatively or as deltas; keep the complete list.
        new = getattr(out, "prompt_logprobs", None) or []
        if len(new) >= len(turn.req_prompt_logprobs):
            turn.req_prompt_logprobs = list(new)
        else:
            turn.req_prompt_logprobs += list(new)
        if not out.finished:
            return
        prompt_ids = turn.req_prompt_ids
        scored = SimpleNamespace(prompt_logprobs=turn.req_prompt_logprobs, outputs=out.outputs)
        accepted, _, prefix, finished = self.engine.parse_verification(
            len(prompt_ids), turn.req_draft, scored, self.s.max_new_tokens,
        )
        budget_left = self.s.max_new_tokens - len(prefix)
        if kind == "final_verify":
            turn.final_accepted = accepted
            self._observe(turn, prefix, t)
            if finished or budget_left <= 0:
                self._finish(turn, prefix, t)
            else:
                self._clear(turn)
                self._extend(turn, prompt_ids, prefix, budget_left, kind="final_gen")
            return

        if turn.req_draft:
            turn.last_acceptance = accepted / len(turn.req_draft)
        # Intermediate verify: same rules as PredGenEngine.update().
        stop = finished or budget_left <= 0 or turn.mode == "check"
        if not stop and turn.mode == "interrupt" and self.now >= turn.input_end:
            turn.interrupted += 1
            stop = True
        turn.draft_finished = finished
        if stop:
            turn.candidate = prefix
            self._clear(turn)
        else:
            self._clear(turn)
            self._extend(turn, prompt_ids, prefix, min(self.s.update_tokens, budget_left))

    # -------------------------------------------------------------- main loop
    def _next_event(self, turn: Turn) -> float:
        event = self._turn_event(turn)
        if turn.policy == "readiness" and self.now < turn.input_end:
            # new words must be sent for scoring as they arrive
            event = min(event, turn.arrival if self.now < turn.arrival else self._next_word_time(turn))
        return event

    def _turn_event(self, turn: Turn) -> float:
        if turn.phase == "pending":
            if turn.mode == "wait":
                return turn.input_end
            return turn.arrival + min(self.s.start_seconds, turn.input_end - turn.arrival)
        if turn.phase == "listening" and turn.req is None:
            if (turn.verify_on_change and turn.candidate and turn.draft_finished
                    and self._partial(turn) == turn.last_partial):
                return min(self.now + 0.05, turn.input_end)  # idle until a new word
            if not self._ready(turn):
                return turn.input_end  # wait for a score to become available (a scheduled event)
            return self.now
        if turn.phase == "listening":
            return turn.input_end
        return math.inf

    def run(self, until: Callable[[], bool] | None = None) -> dict:
        """Replay until every turn is done, or until ``until()`` returns True
        (remaining requests are then aborted)."""
        wall_start = self.clock()
        active = list(self.turns)
        while active:
            if until is not None and until():
                if self.owner:
                    self.core.abort_request(list(self.owner))
                    self.owner.clear()
                break
            tick_start = self.clock()
            self._update_busy()
            if self.readiness_pool is not None:
                self._submit_scores(active)
                self._collect_scores(block=False)
                self._apply_scores()
            for turn in active:
                self._advance(turn)
            if self.core.has_unfinished_requests():
                self.batch_sizes.append(len(self.owner))
                self.busy_ticks += self.busy
                kinds: dict[str, int] = {}
                reqs = []  # [turn key, kind, phase, tokens] for every request in this step
                for t in self.owner.values():
                    kinds[t.req_kind] = kinds.get(t.req_kind, 0) + 1
                    phase = "decode" if t.req_started else "prefill"
                    reqs.append([t.key, t.req_kind, phase, 1 if t.req_started else t.req_len,
                                 len(t.req_draft) if t.req_kind.endswith("verify")
                                 else len(t.req_prefix)])  # draft tokens carried
                tick_virtual_start = self.now
                before_step = self.clock()
                outputs = self.core.step()
                after_step = self.clock()
                t_end = self.now + after_step - tick_start
                for out in outputs:
                    turn = self.owner.get(out.request_id)
                    if turn is not None and turn.req == out.request_id:
                        turn.req_started = True
                        self._route(turn, out, t_end)
                self.ticks += 1
                tick_end = self.clock()
                self.now += tick_end - tick_start
                # step_ms: inside engine.step(); tick_ms: whole tick incl. our scheduling.
                self.step_log.append({
                    "t": tick_virtual_start,
                    "step_ms": (after_step - before_step) * 1000,
                    "tick_ms": (tick_end - tick_start) * 1000,
                    "kinds": kinds,
                    "reqs": reqs,
                })
            else:
                # GPU idle: wait (in wall time only) for outstanding scores so the
                # virtual clock can't jump past a decision that is due
                wait_start = self.clock()
                if self.readiness_pool is not None:
                    self._collect_scores(block=True)
                waited = self.clock() - wait_start
                self.now += self.clock() - tick_start - waited
                upcoming = [self._next_event(t) for t in active if t.phase != "done"]
                if self.scheduled:
                    upcoming.append(self.scheduled[0][0])
                if upcoming and min(upcoming) > self.now:
                    self.now = min(upcoming)
            active = [t for t in active if t.phase != "done"]
        if self.readiness_pool is not None:
            self._collect_scores(block=True)
            self._apply_scores(flush=True)
        return {
            "virtual_makespan_s": self.now,
            "wall_seconds": self.clock() - wall_start,
            "engine_steps": self.ticks,
            "mean_batch_requests": mean(self.batch_sizes) if self.batch_sizes else 0,
            "max_batch_requests": max(self.batch_sizes, default=0),
            "busy_fraction": self.busy_ticks / self.ticks if self.ticks else 0.0,
        }


def _prompt_key(prompt: str) -> str:
    import hashlib
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()


def load_stable_prompts(path: Path) -> set[str]:
    labels = json.loads(path.read_text())["labels"]
    return {k for k, v in labels.items() if v["stable"]}


# ------------------------------------------------------------------ analysis
def step_stats(step_log: list[dict], slow_ms: float = 150.0, keep: int = 25) -> dict:
    """Step-time distribution plus the slowest steps (to find stalls)."""
    if not step_log:
        return {}
    steps = sorted(e["step_ms"] for e in step_log)
    ticks = sorted(e["tick_ms"] for e in step_log)
    slow = sorted(step_log, key=lambda e: e["tick_ms"], reverse=True)[:keep]
    return {
        "step_ms": {"mean": mean(steps), "p50": _pct(steps, .5), "p99": _pct(steps, .99),
                    "max": steps[-1]},
        "tick_ms": {"mean": mean(ticks), "p50": _pct(ticks, .5), "p99": _pct(ticks, .99),
                    "max": ticks[-1]},
        "ticks_over_slow_ms": sum(t > slow_ms for t in ticks),
        "slowest_ticks": [{"t": round(e["t"], 3), "step_ms": round(e["step_ms"], 1),
                           "tick_ms": round(e["tick_ms"], 1), "kinds": e["kinds"]}
                          for e in slow if e["tick_ms"] > slow_ms],
    }


def readiness_stats(log: list[dict]) -> dict:
    """LiveKit call latency (service), wait before scoring starts (queue), staleness."""
    def dist(key):
        v = sorted(e[key] for e in log)
        return {"mean": mean(v), "p50": _pct(v, .5), "p95": _pct(v, .95), "max": v[-1]}
    return {"calls": len(log), "service_ms": dist("service_ms"), "queue_ms": dist("queue_ms"),
            "wall_queue_ms": dist("wall_queue_ms"),
            "stale": sum(e["stale"] for e in log), "after_speech": sum(e["after_speech"] for e in log)}


def first_sentence(tokens: list[int], tokens_to_text) -> list[int] | None:
    index = find_first_sentence_token_index(
        tokens, tokens_to_text, min_tokens=1, fallback_tokens=len(tokens) + 1,
    )
    return None if index is None else tokens[: index + 1]


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[round(q * (len(ordered) - 1))]


def summarize_arm(rows: list[dict], wait_rows: dict[int, dict] | None, tokens_to_text) -> dict:
    ttfs = [r["ttfs_ms"] for r in rows if r["ttfs_ms"] is not None]
    polls = [r["final_poll_delay_ms"] for r in rows if r["mode"] != "wait"]
    gated = [r for r in rows if "gated" in r["policy"]]
    summary = {
        "turns": len(rows),
        "missing_sentence": sum(r["ttfs_ms"] is None for r in rows),
        "ttfs_ms": {"mean": mean(ttfs), "median": median(ttfs),
                    "p90": _pct(ttfs, .9), "p99": _pct(ttfs, .99)} if ttfs else {},
        "mean_poll_delay_ms": mean(polls) if polls else 0.0,
        "drafted_tokens": sum(r["drafted_tokens"] for r in rows),
        "interrupted_blocks": sum(r["interrupted_blocks"] for r in rows),
        "gate_skips": sum(r["gate_skips"] for r in gated),
        "verifies_skipped": sum(r.get("verifies_skipped", 0) for r in rows),
        "verifies": sum(r.get("verifies", 0) for r in rows),
        "extends": sum(r.get("extends", 0) for r in rows),
        "final_verifies": sum(r.get("final_verified", False) for r in rows),
        "final_verify_skips": sum(r.get("final_verify_skipped", False) for r in rows),
    }
    by_mode: dict[str, list[float]] = {}
    for r in rows:
        if r["ttfs_ms"] is not None:
            by_mode.setdefault(r["policy"], []).append(r["ttfs_ms"])
    if len(by_mode) > 1:
        summary["ttfs_mean_by_mode_ms"] = {m: mean(v) for m, v in by_mode.items()}
    if wait_rows is not None:
        saved, fs_mismatch, full_mismatch = [], 0, 0
        for r in rows:
            ref = wait_rows.get(r["prompt_index"])
            if ref is None:
                continue
            full_mismatch += r["response_tokens"] != ref["response_tokens"]
            a = first_sentence(r["response_tokens"], tokens_to_text)
            b = first_sentence(ref["response_tokens"], tokens_to_text)
            if a is not None and b is not None and a != b:
                fs_mismatch += 1
                continue
            if r["ttfs_ms"] is not None and ref["ttfs_ms"] is not None:
                saved.append(ref["ttfs_ms"] - r["ttfs_ms"])
        summary["vs_wait"] = {
            "full_response_mismatches": full_mismatch,
            "first_sentence_mismatches": fs_mismatch,
            "pairs": len(saved),
            "saved_ms": {"mean": mean(saved), "median": median(saved)} if saved else {},
            "wins_ties_losses_5ms": [sum(x > 5 for x in saved), sum(abs(x) <= 5 for x in saved),
                                     sum(x < -5 for x in saved)],
        }
    return summary


# ------------------------------------------------------------------- runner
PROMPT_RECORDS = Path(__file__).resolve().parents[1] / "data" / "lmsys" / (
    "lmsys-sentence_task_lmsys_sd_topk_seed_0_len_2048_n_100_speed_600_topk_3.json"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL results file")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--revision")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--users", default="1,2,4", help="Comma-separated user counts")
    parser.add_argument(
        "--arms", default="wait,interrupt",
        help="Comma-separated arms; join modes with + for a mixed arm (e.g. wait+interrupt)",
    )
    parser.add_argument("--limit", type=int, help="Use only the first N prompts")
    parser.add_argument("--max-input-seconds", type=float,
                        help="Skip prompts whose speech is longer than this")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--gap-seconds", type=float, default=8.0,
                        help="Pause between a user's speech end and their next turn")
    parser.add_argument("--stagger-seconds", type=float, default=10.0,
                        help="First arrivals are uniform in [0, this]")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arrival", choices=("closed", "poisson"), default="closed",
                        help="closed: N users talking back to back; poisson: open-loop arrivals")
    parser.add_argument("--rates", default="2,4,8",
                        help="Poisson only: comma-separated conversation arrivals per minute")
    parser.add_argument("--turns-per-conversation", type=int, default=3,
                        help="Poisson only: consecutive prompts grouped into one conversation")
    parser.add_argument("--dataset", choices=("lmsys", "mtbench"), default="lmsys")
    parser.add_argument("--mt-splits", default="dev,held_out",
                        help="MT-Bench splits from data/mt_bench (comma-separated)")
    parser.add_argument("--readiness-workers", type=int, default=6,
                        help="LiveKit CPU worker processes for the readiness arm")
    parser.add_argument("--readiness-threads", type=int, default=2,
                        help="onnxruntime threads per worker")
    parser.add_argument("--readiness-threshold", type=float, default=None,
                        help="Default: LiveKit's English threshold")
    parser.add_argument("--stability-labels", type=Path,
                        default=Path(__file__).with_name("stability_labels.json"),
                        help="Labels for the oracle arm (from PredGen.label_stability)")
    parser.add_argument("--save-steps", action="store_true",
                        help="Also write every engine step to <output>.steps.jsonl")
    parser.add_argument("--priority-engine", action="store_true",
                        help="Start vLLM with scheduling_policy=priority (needed for prio arms)")
    parser.add_argument("--max-num-batched-tokens", type=int,
                        help="vLLM per-step token budget (default: vLLM's)")
    parser.add_argument("--gate-ms", type=float,
                        help="Busy above this recent mean step time (ms). Default: "
                             "--gate-ratio x this GPU's measured one-user step time")
    parser.add_argument("--gate-resume-ms", type=float,
                        help="Free again below this (ms). Default: --gate-resume-ratio x base")
    parser.add_argument("--gate-ratio", type=float, default=1.19,
                        help="Relative gate (35/29.5 ms on the RTX 6000)")
    parser.add_argument("--gate-resume-ratio", type=float, default=1.08,
                        help="Relative resume (32/29.5 ms on the RTX 6000)")
    parser.add_argument("--gate-window-s", type=float, default=0.5,
                        help="Window for the recent mean step time (virtual s)")
    parser.add_argument("--gate-eps", type=float, default=0.25,
                        help="Draft probability while busy for arms named plain 'gated'")
    args = parser.parse_args()

    settings = Settings(max_new_tokens=args.max_new_tokens,
                        gate_ms=args.gate_ms or 35.0,
                        gate_resume_ms=args.gate_resume_ms or 32.0,
                        gate_window_s=args.gate_window_s,
                        gate_eps=args.gate_eps, gate_seed=args.seed)
    users = [int(x) for x in args.users.split(",")]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        for name in arm.split("+"):
            try:
                _, prio, _, _ = parse_policy(name, settings.gate_eps)
            except ValueError as err:
                parser.error(f"{err}; modes are {ALL_MODES}, prio, gated<eps>, priogated<eps>")
            if prio and not args.priority_engine:
                parser.error(f"arm {arm!r} needs --priority-engine")
    if "wait" not in arms:
        parser.error("--arms must include a plain wait arm as the baseline")

    cps = settings.chars_per_minute / 60
    conversations = None
    if args.dataset == "mtbench":
        conversations = load_mt_bench([x.strip() for x in args.mt_splits.split(",")])
        if args.max_input_seconds is not None:  # keep conversations whole
            conversations = [c for c in conversations
                             if all(len(p) / cps <= args.max_input_seconds for p, _ in c)]
        conversations = conversations[: args.limit]
        prompts = [p for c in conversations for p, _ in c]
    else:
        contents = PROMPT_RECORDS.read_bytes()
        prompts = [row["prompt"] for row in json.loads(contents)["all_responses"]]
        if args.max_input_seconds is not None:
            prompts = [p for p in prompts if len(p) / cps <= args.max_input_seconds]
        prompts = prompts[: args.limit]

    pool = readiness_fn = None
    if any("readiness" in arm.split("+") for arm in arms):
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        from PredGen import livekit_worker
        print(f"readiness: LiveKit model at {livekit_worker.download()}", flush=True)
        readiness_fn = livekit_worker.score
        pool = ProcessPoolExecutor(args.readiness_workers,
                                   mp_context=multiprocessing.get_context("spawn"),
                                   initializer=livekit_worker.init,
                                   initargs=(args.readiness_threads,))
        list(pool.map(readiness_fn, ["start every worker"] * (2 * args.readiness_workers)))
        if args.readiness_threshold is None:
            args.readiness_threshold = livekit_worker.english_threshold()
        print(f"readiness: {args.readiness_workers} LiveKit workers x {args.readiness_threads} "
              f"threads, threshold {args.readiness_threshold}", flush=True)

    stable = None
    if any("oracle" in arm.split("+") for arm in arms):
        stable = load_stable_prompts(args.stability_labels)
    engine_kwargs = {}
    if args.priority_engine:
        engine_kwargs["scheduling_policy"] = "priority"
    if args.max_num_batched_tokens:
        engine_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    engine = PredGenEngine(model_name=args.model, revision=args.revision, dtype=args.dtype,
                           max_model_len=4096, **engine_kwargs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        def save(record: dict) -> None:
            output.write(json.dumps(record) + "\n")
            output.flush()

        save({"type": "config", **{k: str(v) if isinstance(v, Path) else v
                                   for k, v in vars(args).items()},
              "prompt_count": len(prompts),
              "conversation_count": len(conversations) if conversations else None,
              "settings": vars(settings),
              "vllm_version": version("vllm")})

        # Warm every mode once on a short single-user schedule.
        warm = Settings(max_new_tokens=32)
        for mode in MODES:
            engine.reset_prefix_cache()
            MultiUserReplay(engine, build_schedule(
                prompts[:1], 1, [mode], warm, gap_seconds=0, stagger_seconds=0, seed=0,
            ), warm).run()

        # One-user decode step time on this GPU; sets the gate unless given in ms.
        engine.reset_prefix_cache()
        calib = MultiUserReplay(engine, build_schedule(
            prompts[:1], 1, ["wait"], Settings(max_new_tokens=64),
            gap_seconds=0, stagger_seconds=0, seed=0), Settings(max_new_tokens=64))
        calib.run()
        base_ms = median(e["step_ms"] for e in calib.step_log[1:]) if len(calib.step_log) > 1 \
            else median(e["step_ms"] for e in calib.step_log)
        if args.gate_ms is None:
            settings.gate_ms = base_ms * args.gate_ratio
        if args.gate_resume_ms is None:
            settings.gate_resume_ms = base_ms * args.gate_resume_ratio
        save({"type": "calibration", "one_user_step_ms": base_ms,
              "gate_ms": settings.gate_ms, "gate_resume_ms": settings.gate_resume_ms})
        print(json.dumps({"one_user_step_ms": round(base_ms, 2),
                          "gate_ms": round(settings.gate_ms, 2),
                          "gate_resume_ms": round(settings.gate_resume_ms, 2)}), flush=True)

        if args.arrival == "poisson":
            loads = [("rate_per_min", float(x)) for x in args.rates.split(",")]
        else:
            loads = [("users", n) for n in users]

        def schedule(load_key, load, modes):
            if conversations is not None:
                return conversation_schedule(
                    conversations, modes, settings,
                    arrival="poisson" if load_key == "rate_per_min" else "closed",
                    rate_per_minute=load if load_key == "rate_per_min" else None,
                    users=load if load_key == "users" else None,
                    gap_seconds=args.gap_seconds, stagger_seconds=args.stagger_seconds,
                    seed=args.seed)
            if load_key == "users":
                return build_schedule(prompts, load, modes, settings,
                                      gap_seconds=args.gap_seconds,
                                      stagger_seconds=args.stagger_seconds, seed=args.seed)
            return poisson_schedule(prompts, load, modes, settings,
                                    turns_per_conversation=args.turns_per_conversation,
                                    gap_seconds=args.gap_seconds, seed=args.seed)

        for load_key, n in loads:
            wait_rows = None
            for arm in sorted(arms, key=lambda a: a != "wait"):  # wait first: it is the reference
                turns = schedule(load_key, n, arm.split("+"))
                engine.reset_prefix_cache()
                replay = MultiUserReplay(engine, turns, settings, stable_prompts=stable,
                                         readiness_fn=readiness_fn, readiness_pool=pool,
                                         readiness_workers=args.readiness_workers,
                                         readiness_threshold=args.readiness_threshold or 0.5)
                stats = {**replay.run(), **step_stats(replay.step_log)}
                if replay.readiness_log:
                    stats["readiness"] = readiness_stats(replay.readiness_log)
                    for e in replay.readiness_log:
                        save({"type": "readiness_call", load_key: n, "arm": arm, **e})
                rows = [{**t.record(), load_key: n, "arm": arm} for t in turns]
                if args.save_steps:
                    with args.output.with_suffix(".steps.jsonl").open("a", encoding="utf-8") as f:
                        for e in replay.step_log:
                            f.write(json.dumps({load_key: n, "arm": arm, **e}) + "\n")
                for row in rows:
                    save(row)
                summary = summarize_arm(rows, None if arm == "wait" else wait_rows,
                                        engine.tokens_to_text)
                save({"type": "arm_summary", load_key: n, "arm": arm, **stats, **summary})
                print(json.dumps({load_key: n, "arm": arm, **stats,
                                  "ttfs_ms": summary["ttfs_ms"],
                                  "vs_wait": summary.get("vs_wait")}), flush=True)
                if arm == "wait":
                    wait_rows = {r["prompt_index"]: r for r in rows}
    if pool is not None:
        pool.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())