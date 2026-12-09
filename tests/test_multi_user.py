
"""Multi-user PredGen replay: outputs stay greedy-exact under concurrency."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PredGen.multi_user import MultiUserReplay, Settings, build_schedule
from PredGen.vllm_predgen import SYSTEM_MESSAGE, PredGenEngine


class Params:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(map(str, tokens))


def next_token(ids):
    return (sum(ids) + 7 * len(ids)) % 25 + 10


class ConcurrentStub:
    """Continuous-batching stand-in: every live request gets one token per step."""

    def __init__(self):
        self.llm_engine = self
        self.requests = {}
        self.aborted = []
        self.max_batch = 0

    def get_tokenizer(self):
        return Tokenizer()

    def reset_prefix_cache(self):
        return True

    def add_request(self, request_id, prompt, params, priority=None):
        self.priorities = getattr(self, "priorities", {})
        self.priorities[request_id] = priority
        self.requests[request_id] = {"ids": list(prompt["prompt_token_ids"]),
                                     "params": params, "tokens": [], "first": True}

    def abort_request(self, request_ids):
        for rid in request_ids:
            self.aborted.append(rid)
            self.requests.pop(rid, None)

    def has_unfinished_requests(self):
        return bool(self.requests)

    def step(self):
        self.max_batch = max(self.max_batch, len(self.requests))
        outputs = []
        for rid, req in list(self.requests.items()):
            params, ids = req["params"], req["ids"]
            logs = None
            if req["first"] and getattr(params, "prompt_logprobs", None):
                start = getattr(params, "prompt_logprob_start", 0)
                logs = [None] * (start + 1) + [
                    {next_token(ids[:i]): SimpleNamespace(rank=1, logprob=-.1)}
                    for i in range(start + 1, len(ids))
                ]
            req["first"] = False
            token = next_token(ids + req["tokens"])
            req["tokens"].append(token)
            finished = token == 0 or len(req["tokens"]) >= params.max_tokens
            outputs.append(SimpleNamespace(
                request_id=rid, finished=finished, prompt_logprobs=logs,
                outputs=[SimpleNamespace(token_ids=list(req["tokens"]))],
            ))
            if finished:
                del self.requests[rid]
        return outputs


class FakeClock:
    def __init__(self, step=0.01):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


PROMPTS = [
    "one two three four five six seven",
    "please tell me about the weather today",
    "what is a good recipe for dinner tonight",
    "explain how the moon changes phases",
]


class TestMultiUser(unittest.TestCase):
    def setUp(self):
        self.llm = ConcurrentStub()
        self.engine = PredGenEngine(llm=self.llm, sampling_params_cls=Params)
        self.engine.tokens_to_text = lambda t: "Sure." if len(t) >= 2 else "Sure"
        self.settings = Settings(start_seconds=0.5, initial_tokens=6, update_tokens=3,
                                 max_new_tokens=12)

    def reference(self, prompt):
        history = [{"role": "system", "content": SYSTEM_MESSAGE}]
        ids = self.engine._format_prompt_ids(history, prompt)
        out = []
        for _ in range(self.settings.max_new_tokens):
            tok = next_token(ids + out)
            if tok == 0:
                break
            out.append(tok)
        return out

    def run_turns(self, prompts, users, modes):
        turns = build_schedule(prompts, users, modes, self.settings,
                               gap_seconds=0.5, stagger_seconds=1.0, seed=3)
        stats = MultiUserReplay(self.engine, turns, self.settings, clock=FakeClock()).run()
        return turns, stats

    def test_single_user_each_mode_matches_greedy_reference(self):
        for mode in ("wait", "draft", "interrupt"):
            with self.subTest(mode=mode):
                turns, _ = self.run_turns(PROMPTS[:1], 1, [mode])
                turn = turns[0]
                self.assertEqual(turn.phase, "done")
                self.assertEqual(turn.response, self.reference(turn.prompt))
                self.assertIsNotNone(turn.ttfs)
                if mode == "wait":
                    self.assertEqual(turn.updates, 0)
                    self.assertAlmostEqual(turn.final_start, turn.input_end, delta=0.05)
                else:
                    self.assertGreater(turn.updates, 1)

    def test_interrupt_aborts_and_keeps_poll_delay_small(self):
        # A large budget keeps an extension in flight when speech ends.
        self.settings = Settings(start_seconds=0.5, initial_tokens=6, update_tokens=30,
                                 max_new_tokens=400)
        turns, _ = self.run_turns(PROMPTS[:1], 1, ["interrupt"])
        turn = turns[0]
        self.assertEqual(turn.response, self.reference(turn.prompt))
        self.assertGreaterEqual(turn.interrupted, 1)
        self.assertTrue(self.llm.aborted)
        self.assertLess(turn.final_start - turn.input_end, 0.05)  # about one tick

    def test_concurrent_mixed_users_all_match_reference_and_share_steps(self):
        turns, stats = self.run_turns(PROMPTS, 3, ["wait", "draft", "interrupt"])
        for turn in turns:
            self.assertEqual(turn.phase, "done")
            self.assertEqual(turn.response, self.reference(turn.prompt), turn.key)
        self.assertGreater(self.llm.max_batch, 1)  # requests really were batched together
        self.assertEqual(stats["max_batch_requests"], self.llm.max_batch)

    def test_schedule_is_identical_across_modes(self):
        a = build_schedule(PROMPTS, 2, ["wait"], self.settings,
                           gap_seconds=1, stagger_seconds=2, seed=7)
        b = build_schedule(PROMPTS, 2, ["interrupt"], self.settings,
                           gap_seconds=1, stagger_seconds=2, seed=7)
        self.assertEqual([(t.user, t.arrival, t.input_end) for t in a],
                         [(t.user, t.arrival, t.input_end) for t in b])
        self.assertEqual([t.user for t in a], [0, 1, 0, 1])
        self.assertGreater(a[2].arrival, a[0].input_end)  # user's next turn follows the gap


if __name__ == "__main__":
    unittest.main()


class TestControlledInterference(unittest.TestCase):
    def setUp(self):
        self.llm = ConcurrentStub()
        self.engine = PredGenEngine(llm=self.llm, sampling_params_cls=Params)
        self.engine.tokens_to_text = lambda t: "Sure." if len(t) >= 2 else "Sure"
        self.settings = Settings(start_seconds=0.5, initial_tokens=6, update_tokens=3,
                                 max_new_tokens=12)

    def test_check_mode_drafts_once_then_only_verifies(self):
        submitted = []
        original = self.llm.add_request
        self.llm.add_request = lambda rid, prompt, params: (submitted.append(rid),
                                                            original(rid, prompt, params))
        turns = build_schedule(PROMPTS[:1], 1, ["check"], self.settings,
                               gap_seconds=0, stagger_seconds=0, seed=0)
        replay = MultiUserReplay(self.engine, turns, self.settings, clock=FakeClock())
        replay.run()
        speech = [r for r in submitted if "-final" not in r]
        self.assertEqual(sum("-extend-" in r for r in speech), 1)  # only the first draft
        self.assertGreater(sum("-verify-" in r for r in speech), 1)
        self.assertEqual(turns[0].response, TestMultiUser.reference(self, turns[0].prompt))
        self.assertTrue(replay.step_log)
        self.assertIn("step_ms", replay.step_log[0])

    def test_ab_scenario_places_b_mid_speech_and_keeps_a_exact(self):
        from PredGen.ab_interference import run_config, scenario
        a_prompt = PROMPTS[0]
        b_prompts = [(9, "word " * 12), (8, "other " * 12)]
        for mode in (None, "check", "check_write"):
            with self.subTest(mode=mode):
                turns = scenario(a_prompt, 0, b_prompts, mode, self.settings, lead_seconds=2.0)
                self.assertEqual(len(turns), 1 if mode is None else 3)
                a = turns[0]
                self.assertEqual(a.mode, "wait")
                for b in turns[1:]:
                    self.assertAlmostEqual(b.arrival, a.input_end - 2.0)
                    self.assertGreater(b.input_end, a.input_end)
                result = run_config(self.engine, turns, self.settings)
                self.assertEqual(result["a_response_tokens"],
                                 TestMultiUser.reference(self, a_prompt))
                self.assertGreater(result["steps_in_window"], 0)
                if mode:
                    self.assertTrue(result["b_speaking_throughout"])


class TestPoissonSchedule(unittest.TestCase):
    def test_poisson_is_seeded_mode_independent_and_runs_exact(self):
        from PredGen.multi_user import poisson_schedule
        settings = Settings(start_seconds=0.5, initial_tokens=6, update_tokens=3,
                            max_new_tokens=12)
        kw = dict(turns_per_conversation=2, gap_seconds=0.5, seed=4)
        a = poisson_schedule(PROMPTS, 30.0, ["wait"], settings, **kw)
        b = poisson_schedule(PROMPTS, 30.0, ["interrupt"], settings, **kw)
        self.assertEqual([(t.user, t.arrival, t.input_end) for t in a],
                         [(t.user, t.arrival, t.input_end) for t in b])
        self.assertEqual([t.user for t in a], [0, 0, 1, 1])
        self.assertGreater(a[1].arrival, a[0].input_end)  # next turn follows the gap
        self.assertGreater(a[2].arrival, 0)  # second conversation arrives later
        llm = ConcurrentStub()
        engine = PredGenEngine(llm=llm, sampling_params_cls=Params)
        engine.tokens_to_text = lambda t: "Sure." if len(t) >= 2 else "Sure"
        MultiUserReplay(engine, b, settings, clock=FakeClock()).run()
        ref = TestMultiUser("run")
        ref.engine, ref.settings = engine, settings
        for t in b:
            self.assertEqual(t.response, ref.reference(t.prompt))


class TestDraftPolicies(unittest.TestCase):
    def setUp(self):
        self.llm = ConcurrentStub()
        self.engine = PredGenEngine(llm=self.llm, sampling_params_cls=Params)
        self.engine.tokens_to_text = lambda t: "Sure." if len(t) >= 2 else "Sure"

    def run_policy(self, policies, **gate):
        settings = Settings(start_seconds=0.5, initial_tokens=6, update_tokens=3,
                            max_new_tokens=12, **gate)
        turns = build_schedule(PROMPTS[:3], 3, policies, settings,
                               gap_seconds=0.5, stagger_seconds=0.2, seed=1)
        replay = MultiUserReplay(self.engine, turns, settings, clock=FakeClock())
        stats = replay.run()
        ref = TestMultiUser("run")
        ref.engine, ref.settings = self.engine, settings
        for t in turns:
            self.assertEqual(t.response, ref.reference(t.prompt), t.key)
        return turns, stats

    def test_parse_policy(self):
        from PredGen.multi_user import parse_policy
        self.assertEqual(parse_policy("wait", .25), ("wait", False, None, False))
        self.assertEqual(parse_policy("prio", .25), ("interrupt", True, None, False))
        self.assertEqual(parse_policy("gated", .25), ("interrupt", False, .25, False))
        self.assertEqual(parse_policy("priogated0.5", .25), ("interrupt", True, .5, False))
        self.assertEqual(parse_policy("onchange", .25), ("interrupt", False, None, True))
        self.assertEqual(parse_policy("priochangegated0.25", .5),
                         ("interrupt", True, .25, True))
        with self.assertRaises(ValueError):
            parse_policy("gatedx", .25)

    def test_gate_skips_drafts_when_busy_and_stays_exact(self):
        # Stub steps take 10 ms, so gate_ms=5 means busy after the first step.
        turns, stats = self.run_policy(["gated0"], gate_ms=5, gate_resume_ms=4)
        self.assertGreater(sum(t.gate_skips for t in turns), 0)
        self.assertGreater(stats["busy_fraction"], 0)
        self.assertTrue(all(t.policy == "gated0" and t.mode == "interrupt" for t in turns))

    def test_gate_never_skips_when_free(self):
        turns, stats = self.run_policy(["gated0"], gate_ms=1000, gate_resume_ms=900)
        self.assertEqual(sum(t.gate_skips for t in turns), 0)
        self.assertEqual(stats["busy_fraction"], 0)

    def test_prio_marks_drafts_low_and_finals_high(self):
        self.run_policy(["prio"])
        pr = self.llm.priorities
        self.assertTrue(all(v == 1 for k, v in pr.items() if "-final" not in k))
        self.assertTrue(all(v == 0 for k, v in pr.items() if "-final" in k))
        self.assertTrue(any("-final" in k for k in pr) and any("-final" not in k for k in pr))


class TestFullLedger(unittest.TestCase):
    def test_full_runs_b_to_completion_and_ledger_compares_with_wait(self):
        from PredGen.ab_interference import full_ledger, run_config, scenario
        llm = ConcurrentStub()
        engine = PredGenEngine(llm=llm, sampling_params_cls=Params)
        engine.tokens_to_text = lambda t: "Sure." if len(t) >= 2 else "Sure"
        settings = Settings(start_seconds=0.5, initial_tokens=6, update_tokens=3,
                            max_new_tokens=12)
        b_prompts = [(9, "word " * 12), (8, "other " * 12)]
        ref = TestMultiUser("run")
        ref.engine, ref.settings = engine, settings
        rows = []
        for mode in ("wait", "check_write"):
            turns = scenario(PROMPTS[0], 0, b_prompts, mode, settings, lead_seconds=2.0)
            r = run_config(engine, turns, settings, full=True)
            self.assertTrue(all(t.phase == "done" for t in turns))
            self.assertEqual(len(r["b_ttfs_ms"]), 2)
            self.assertTrue(all(x is not None for x in r["b_ttfs_ms"]))
            for t in turns:
                self.assertEqual(t.response, ref.reference(t.prompt))
            rows.append({"rep": 0, "a_index": 0, "b_mode": mode, "b_count": 2, **r})
        ledger = full_ledger(rows, ["wait", "check_write"], [2])
        self.assertEqual(len(ledger), 1)
        self.assertEqual(ledger[0]["b_mode"], "check_write")
        self.assertIn("net_saved_ms_per_run_mean", ledger[0])


class TestOnChange(unittest.TestCase):
    def test_onchange_skips_redundant_verifies_and_stays_exact(self):
        counts = {}
        for policy in ("interrupt", "onchange"):
            llm = ConcurrentStub()
            engine = PredGenEngine(llm=llm, sampling_params_cls=Params)
            engine.tokens_to_text = lambda t: "Sure." if len(t) >= 2 else "Sure"
            settings = Settings(start_seconds=0.5, initial_tokens=6, update_tokens=3,
                                max_new_tokens=40)
            submitted = []
            orig = llm.add_request
            llm.add_request = lambda rid, p, params, priority=None, o=orig: (
                submitted.append(rid), o(rid, p, params))
            turns = build_schedule(PROMPTS[:2], 2, [policy], settings,
                                   gap_seconds=0.5, stagger_seconds=0.2, seed=1)
            MultiUserReplay(engine, turns, settings, clock=FakeClock()).run()
            ref = TestMultiUser("run")
            ref.engine, ref.settings = engine, settings
            for t in turns:
                self.assertEqual(t.response, ref.reference(t.prompt), t.key)
            counts[policy] = sum("-verify-" in r for r in submitted)
            if policy == "onchange":
                self.assertTrue(all(t.policy == "onchange" for t in turns))
        self.assertLess(counts["onchange"], counts["interrupt"])


class TestOracle(unittest.TestCase):
    def test_oracle_drafts_only_stable_prompts(self):
        import hashlib
        llm = ConcurrentStub()
        engine = PredGenEngine(llm=llm, sampling_params_cls=Params)
        engine.tokens_to_text = lambda t: "Sure." if len(t) >= 2 else "Sure"
        settings = Settings(start_seconds=0.5, initial_tokens=6, update_tokens=3,
                            max_new_tokens=12)
        stable = {hashlib.sha1(PROMPTS[0].encode()).hexdigest()}
        turns = build_schedule(PROMPTS[:2], 2, ["oracle"], settings,
                               gap_seconds=0.5, stagger_seconds=0.2, seed=1)
        MultiUserReplay(engine, turns, settings, clock=FakeClock(),
                        stable_prompts=stable).run()
        by_prompt = {t.prompt: t for t in turns}
        self.assertEqual(by_prompt[PROMPTS[0]].mode, "interrupt")
        self.assertTrue(by_prompt[PROMPTS[0]].verify_on_change)
        self.assertGreater(by_prompt[PROMPTS[0]].updates, 0)
        self.assertEqual(by_prompt[PROMPTS[1]].mode, "wait")
        self.assertEqual(by_prompt[PROMPTS[1]].updates, 0)
        ref = TestMultiUser("run")
        ref.engine, ref.settings = engine, settings
        for t in turns:
            self.assertEqual(t.policy, "oracle")
            self.assertEqual(t.response, ref.reference(t.prompt))


class TestMultiTurn(unittest.TestCase):
    def test_mt_bench_loads_as_two_turn_conversations_with_history(self):
        from PredGen.multi_user import load_mt_bench
        convs = load_mt_bench(["dev", "held_out"])
        self.assertEqual(len(convs), 80)
        self.assertTrue(all(len(c) == 2 for c in convs))
        first, second = convs[0]
        self.assertFalse(first[1])                      # turn 1: no history
        self.assertEqual([m["role"] for m in second[1]], ["user", "assistant"])

    def test_history_is_in_the_prompt_and_outputs_stay_exact(self):
        from PredGen.multi_user import conversation_schedule
        llm = ConcurrentStub()
        engine = PredGenEngine(llm=llm, sampling_params_cls=Params)
        engine.tokens_to_text = lambda t: "Sure." if len(t) >= 2 else "Sure"
        settings = Settings(start_seconds=0.5, initial_tokens=6, update_tokens=3,
                            max_new_tokens=12)
        hist = [{"role": "user", "content": PROMPTS[0]},
                {"role": "assistant", "content": "an earlier answer"}]
        convs = [[(PROMPTS[0], None), (PROMPTS[1], hist)],
                 [(PROMPTS[2], None), (PROMPTS[3], hist)]]
        for arrival, kw in (("poisson", {"rate_per_minute": 30.0}), ("closed", {"users": 1})):
            for mode in ("wait", "onchange"):
                turns = conversation_schedule(convs, [mode], settings, arrival=arrival,
                                              gap_seconds=0.5, seed=2, **kw)
                self.assertEqual(len(turns), 4)
                self.assertGreater(turns[1].arrival, turns[0].input_end)  # turn 2 after turn 1
                MultiUserReplay(engine, turns, settings, clock=FakeClock()).run()
                for t in turns:
                    history = [{"role": "system", "content": SYSTEM_MESSAGE}] + list(t.history or [])
                    ids = engine._format_prompt_ids(history, t.prompt)
                    ref = []
                    for _ in range(settings.max_new_tokens):
                        tok = next_token(ids + ref)
                        if tok == 0:
                            break
                        ref.append(tok)
                    self.assertEqual(t.response, ref, (arrival, mode, t.key))
                    self.assertEqual(t.record()["history_messages"], len(t.history or []))


class FakeScorer:
    """Stands in for the LiveKit worker pool: fixed scores and a fixed CPU service time."""

    def __init__(self, score, service_ms=20.0):
        self.score, self.service_ms, self.calls = score, service_ms, []

    def submit(self, fn, text):
        from concurrent.futures import Future
        future = Future()
        future.set_result(fn(text))
        return future

    def fn(self, text):
        import time
        self.calls.append(text)
        return self.score(text), self.service_ms, time.time()


class TestLiveReadiness(unittest.TestCase):
    def _run(self, scorer, workers=4, prompts=PROMPTS[:2]):
        llm = ConcurrentStub()
        engine = PredGenEngine(llm=llm, sampling_params_cls=Params)
        engine.tokens_to_text = lambda t: "Sure." if len(t) >= 2 else "Sure"
        settings = Settings(start_seconds=0.5, initial_tokens=6, update_tokens=3, max_new_tokens=12)
        turns = build_schedule(prompts, len(prompts), ["readiness"], settings,
                               gap_seconds=0.5, stagger_seconds=0.2, seed=1)
        replay = MultiUserReplay(engine, turns, settings, clock=FakeClock(),
                                 readiness_fn=scorer.fn, readiness_pool=scorer,
                                 readiness_workers=workers, readiness_threshold=0.5)
        replay.run()
        ref = TestMultiUser("run")
        ref.engine, ref.settings = engine, settings
        for t in turns:
            self.assertEqual(t.response, ref.reference(t.prompt))  # never changes the answer
        return replay, {t.prompt: t for t in turns}

    def test_drafts_only_on_partials_scored_ready(self):
        scorer = FakeScorer(lambda text: 0.9 if text.startswith("one") else 0.1)
        _, by_prompt = self._run(scorer)
        self.assertGreater(by_prompt[PROMPTS[0]].updates, 0)
        self.assertEqual(by_prompt[PROMPTS[1]].updates, 0)

    def test_every_partial_is_scored_and_logged_on_the_virtual_clock(self):
        scorer = FakeScorer(lambda text: 0.9, service_ms=300)
        replay, _ = self._run(scorer)
        self.assertEqual(len(replay.readiness_log), len(scorer.calls))
        for e in replay.readiness_log:
            self.assertAlmostEqual((e["done_s"] - e["start_s"]) * 1000, 300, places=6)
            if e["applied_s"] is not None:
                self.assertGreaterEqual(e["applied_s"], e["done_s"])  # never acted on early

    def test_queue_wait_appears_only_when_workers_are_short(self):
        slow, _ = self._run(FakeScorer(lambda text: 0.9, service_ms=2000), workers=1)
        self.assertGreater(max(e["queue_ms"] for e in slow.readiness_log), 0)
        fast, _ = self._run(FakeScorer(lambda text: 0.9, service_ms=5), workers=8)
        self.assertEqual(max(e["queue_ms"] for e in fast.readiness_log), 0)

    def test_final_answer_never_waits_for_a_score(self):
        scorer = FakeScorer(lambda text: 0.9, service_ms=60_000)  # scores never come back in time
        _, by_prompt = self._run(scorer)
        for t in by_prompt.values():
            self.assertEqual(t.updates, 0)  # default: no draft without a score
            self.assertLess(t.final_start - t.input_end, 0.1)

    def test_readiness_arm_requires_a_pool(self):
        engine = PredGenEngine(llm=ConcurrentStub(), sampling_params_cls=Params)
        settings = Settings()
        turns = build_schedule(PROMPTS[:1], 1, ["readiness"], settings,
                               gap_seconds=0.5, stagger_seconds=0.2, seed=1)
        with self.assertRaises(ValueError):
            MultiUserReplay(engine, turns, settings, clock=FakeClock())


class TestWordSkip(unittest.TestCase):
    def test_wordskip_uses_the_word_list_and_never_changes_the_answer(self):
        llm = ConcurrentStub()
        engine = PredGenEngine(llm=llm, sampling_params_cls=Params)
        engine.tokens_to_text = lambda t: "Sure." if len(t) >= 2 else "Sure"
        settings = Settings(start_seconds=0.5, initial_tokens=6, update_tokens=3, max_new_tokens=12)
        turns = build_schedule(PROMPTS[:2], 2, ["wordskip"], settings,
                               gap_seconds=0.5, stagger_seconds=0.2, seed=1)
        replay = MultiUserReplay(engine, turns, settings, clock=FakeClock())  # no scores needed
        replay.run()
        ref = TestMultiUser("run")
        ref.engine, ref.settings = engine, settings
        for t in turns:
            self.assertEqual(t.response, ref.reference(t.prompt))
        for partial, expect in (("book a table for", True), ("book a table for two", False)):
            turn = build_schedule(PROMPTS[:1], 1, ["wordskip"], settings,
                                  gap_seconds=0.5, stagger_seconds=0.2, seed=1)[0]
            replay = MultiUserReplay(engine, [turn], settings, clock=FakeClock())
            turn.candidate, turn.last_partial, turn.last_acceptance = [1, 2], partial, 0.2
            self.assertEqual(replay._skip_final_verify(turn), expect)
