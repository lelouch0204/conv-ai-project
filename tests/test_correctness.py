"""Regressions for unsafe verification and invalid paired comparisons."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.controllers import (
    ARCShadowCongestionController,
    ConversationState,
    FixedIntervalController,
    GDSFUtilitySchedulerController,
    LeaseBackoffGateController,
    LoadReuseAdaptiveController,
    ProbabilisticProbationController,
    QueuedDraftInfo,
    ReuseOnlyController,
    make_controller,
)
from src.data import (
    build_lmsys_dataset,
    build_mt_bench_dataset,
    load_mt_bench_turn1_answers,
    load_traces,
    validate_split_isolation,
)
from src.engine import CalibratedMockEngine, VLLMEngine
from src.scheduler import PriorityGateway
from src.simulator import ReplayHarness, generate_workload_schedule
from src.validation import audit_turn_rows


class StubParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class StubTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(map(str, tokens))


class StubLLM:
    """Deterministic causal model with optional malformed scoring responses."""

    def __init__(self):
        self.scoring = "complete"
        self.calls = []
        self.resets = 0

    def get_tokenizer(self):
        return StubTokenizer()

    def reset_prefix_cache(self):
        self.resets += 1
        return True

    @staticmethod
    def next_token(ids):
        return (sum(ids) + 7 * len(ids)) % 25 + 10

    def generate(self, prompts, params, use_tqdm=False):
        self.calls.append(params)
        results = []
        for prompt in prompts:
            ids = list(prompt["prompt_token_ids"])
            logs = None
            if getattr(params, "prompt_logprobs", None) and self.scoring != "missing":
                logs = [None] + [
                    {self.next_token(ids[:i]): SimpleNamespace(rank=1 if self.scoring == "complete" else 2, logprob=-.1)}
                    for i in range(1, len(ids))
                ]
            tokens = []
            for _ in range(params.max_tokens):
                token = self.next_token(ids + tokens)
                tokens.append(token)
                if token == 0:
                    break
            results.append(SimpleNamespace(prompt_logprobs=logs, outputs=[SimpleNamespace(token_ids=tokens)]))
        return results


class TestCorrectness(unittest.TestCase):
    def setUp(self):
        self.llm = StubLLM()
        self.engine = VLLMEngine(llm=self.llm, sampling_params_cls=StubParams)

    def test_missing_or_incomplete_scores_cannot_release_invalid_tokens(self):
        for scoring in ("missing", "candidate_only"):
            self.llm.scoring = scoring
            with self.subTest(scoring=scoring), self.assertRaisesRegex(RuntimeError, "rank-1"):
                self.engine.verify_and_prefill_final("bad", [], "new request", [999])

    def test_prompt_changes_and_all_mismatch_positions_match_full_reference(self):
        ref = self.engine.generate_greedy_reference([], "final request", 12)
        old = self.engine.generate_greedy_reference([], "obsolete request", 8)
        drafts = [[], old, ref[:5], ref, ref + [999], [999] + ref[1:5]]
        drafts.extend(ref[:i] + [999] + ref[i + 1:8] for i in range(1, 8))
        for draft in drafts:
            with self.subTest(draft=draft):
                result, state = self.engine.verify_and_prefill_final("final", [], "final request", draft, 12)
                while not state.finished:
                    self.engine.decode_step([state])
                self.assertEqual(state.generated_tokens, ref)
                self.assertLessEqual(len(result.validated_tokens), 12)

    def test_output_cap_and_eos_at_mismatch(self):
        ref = self.engine.generate_greedy_reference([], "final", 10)
        result, state = self.engine.verify_and_prefill_final("cap", [], "final", ref, 3)
        self.assertEqual(state.generated_tokens, ref[:3])
        self.assertEqual(result.accepted_count, 3)
        self.assertIsNone(result.bonus_token)
        self.assertTrue(state.finished)
        self.llm.next_token = lambda ids: 0
        result, state = self.engine.verify_and_prefill_final("eos", [], "final", [999], 3)
        self.assertEqual(state.generated_tokens, [])
        self.assertIsNone(result.bonus_token)
        self.assertTrue(state.finished)

    def test_cache_reset_and_sampling_are_explicit(self):
        self.engine.reset_prefix_cache()
        self.assertEqual(self.llm.resets, 1)
        self.engine.prefill_prompt("r", [], "hello", True)
        params = self.llm.calls[-1]
        self.assertEqual((params.temperature, params.repetition_penalty, params.presence_penalty, params.frequency_penalty), (0., 1., 0., 0.))
        self.assertEqual(params.stop_token_ids, [0])
        self.llm.reset_prefix_cache = lambda: False
        with self.assertRaisesRegex(RuntimeError, "reset failed"):
            self.engine.reset_prefix_cache()

    def test_load_controller_pauses_existing_draft_and_resumes_after_foreground(self):
        gateway = PriorityGateway(CalibratedMockEngine(), LoadReuseAdaptiveController(), record_trace=True)
        gateway.on_partial_arrive("background", 0, [], "Book a table for two", 0., 100.)
        now = 100.
        dt, _ = gateway.step(now)
        now += dt
        draft = gateway.p1_decoding[0]
        before = list(draft.seq_state.generated_tokens)
        gateway.on_final_arrive("foreground", 0, [], "Explain distributed caching", 0., now)
        dt, _ = gateway.step(now)
        now += dt
        while gateway.p0_decoding:
            dt, _ = gateway.step(now)
            now += dt
            self.assertEqual(draft.seq_state.generated_tokens, before)
            self.assertEqual(gateway.step_trace[-1].p1_active, 0)
        gateway.step(now)
        self.assertGreater(len(draft.seq_state.generated_tokens), len(before))

    def test_load_gating_and_reuse_budget_use_observed_state(self):
        gateway = PriorityGateway(CalibratedMockEngine(), LoadReuseAdaptiveController())
        conv = ConversationState("c")
        conv.update_partial("Book a table for two", 100.)
        server = gateway.get_server_state(100.)
        adaptive = gateway.controller
        self.assertEqual(adaptive.decide(conv, server).draft_budget_tokens, 12)
        conv.update_accepted_ema(0)
        self.assertLess(adaptive.decide(conv, server).draft_budget_tokens, 12)
        server.p0_active_count = 1
        self.assertFalse(adaptive.decide(conv, server).should_draft)
        self.assertTrue(ReuseOnlyController().decide(conv, server).should_draft)
        server.p0_active_count = 0
        server.p1_queue_len = 1
        self.assertFalse(adaptive.decide(conv, server).should_draft)

    def test_warmup_identities_and_outputs_are_paired_across_all_policies(self):
        traces = load_traces(ROOT / "data/fdb_v2_sample/dev.jsonl")
        schedule = generate_workload_schedule(traces, 4.2, seed=1, target_turns=48)
        harness = ReplayHarness(CalibratedMockEngine(), warmup_turns=6)
        rows = []
        for name in ("no_draft", "fixed_interval", "load_reuse_adaptive", "reuse_only"):
            metrics, summary = harness.run(schedule, make_controller(name), "heavy", 4.2, 1)
            self.assertEqual(summary.num_turns, 42)
            rows.extend(m.to_dict() for m in metrics)
        audit = audit_turn_rows(rows)
        self.assertTrue(audit["artifact_consistent"], audit)
        self.assertEqual(audit["token_comparisons"], 144)

    def test_artifact_audit_detects_tokens_even_when_text_matches(self):
        row = dict(load_regime="light", seed=1, conversation_id="c", turn_id=0,
                   policy_name="no_draft", drafted_tokens=0, accepted_tokens=0,
                   canceled_tokens=0, is_warmup=True, response_text="same", response_tokens=[1])
        changed = {**row, "policy_name": "fixed_interval", "response_tokens": [2], "is_warmup": False}
        audit = audit_turn_rows([row, changed])
        self.assertFalse(audit["artifact_consistent"])
        self.assertEqual(len(audit["output_mismatches"]), 1)
        self.assertEqual(len(audit["warmup_mismatches"]), 1)

    def test_runner_validates_outputs_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, str(ROOT / "scripts/run_experiment.py"), "--mode", "mock",
                   "--loads", "heavy", "--seeds", "1", "--target_turns", "10",
                   "--warmup_turns", "2", "--output_dir", tmp, "--no_timeline"]
            result = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            manifest = json.loads((Path(tmp) / "manifest_mock_dev.json").read_text())
            self.assertEqual(manifest["status"], "validated")
            validation = json.loads((Path(tmp) / "validation_mock_dev.json").read_text())
            self.assertEqual(validation["reference_checked_turns"], 40)
            self.assertEqual(validation["reference_mismatches"], [])
            retry = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
            self.assertNotEqual(retry.returncode, 0)
            self.assertIn("fresh output_dir", retry.stderr)

    def test_runner_marks_reference_divergence_invalid_and_exits_nonzero(self):
        from scripts import run_experiment

        class BadReferenceEngine(CalibratedMockEngine):
            def generate_greedy_reference(self, history, final_text, max_new_tokens=48):
                return ["different reference"]

        with tempfile.TemporaryDirectory() as tmp:
            argv = ["run_experiment.py", "--loads", "light", "--seeds", "1",
                    "--target_turns", "3", "--warmup_turns", "1",
                    "--policies", "no_draft", "--output_dir", tmp, "--no_timeline"]
            with patch.object(sys, "argv", argv), patch.object(run_experiment, "CalibratedMockEngine", BadReferenceEngine), patch("builtins.print"):
                with self.assertRaises(SystemExit):
                    run_experiment.main()
            manifest = json.loads((Path(tmp) / "manifest_mock_dev.json").read_text())
            self.assertEqual(manifest["status"], "invalid_outputs")
            validation = json.loads((Path(tmp) / "validation_mock_dev.json").read_text())
            self.assertEqual(validation["greedy_reference_status"], "failed")
            self.assertEqual(len(validation["reference_mismatches"]), 3)

    def test_vllm_persistent_engine_batching_pause_resume_and_prefix_cache(self):
        class _FakeInnerEngine:
            def __init__(self, next_tok_fn):
                self._next_tok = next_tok_fn
                self.active = {}
                self.added_requests = []
                self.aborted_requests = []
                self.step_calls = 0

            def add_request(self, request_id, prompt, params):
                ids = list(prompt["prompt_token_ids"])
                self.added_requests.append((request_id, len(ids), params))
                self.active[request_id] = {
                    "ids": ids,
                    "params": params,
                    "generated": [],
                    "prompt_scored": False,
                }

            def abort_request(self, request_ids):
                for rid in request_ids:
                    if rid in self.active:
                        self.active.pop(rid, None)
                    self.aborted_requests.append(rid)

            def has_unfinished_requests(self):
                return bool(self.active)

            def step(self):
                self.step_calls += 1
                outputs = []
                finished_ids = []
                for rid, state in list(self.active.items()):
                    ids = state["ids"]
                    params = state["params"]
                    gen = state["generated"]
                    prompt_lps = None
                    if not state["prompt_scored"] and getattr(params, "prompt_logprobs", None):
                        start_pos = getattr(params, "prompt_logprob_start", None) or 0
                        prompt_lps = [
                            None
                            if i == 0 or i < start_pos
                            else {self._next_tok(ids[:i]): SimpleNamespace(rank=1, logprob=-0.1)}
                            for i in range(len(ids))
                        ]
                    state["prompt_scored"] = True
                    nxt = self._next_tok(ids + gen)
                    gen.append(nxt)
                    done = nxt == 0 or len(gen) >= params.max_tokens
                    if done:
                        finished_ids.append(rid)
                    metrics = SimpleNamespace(
                        queued_ts=10.0,
                        scheduled_ts=10.002,
                        first_token_ts=10.010,
                        last_token_ts=10.015,
                    )
                    cached = getattr(params, "prompt_logprob_start", None) or 0
                    outputs.append(
                        SimpleNamespace(
                            request_id=rid,
                            finished=done,
                            prompt_logprobs=prompt_lps,
                            outputs=[SimpleNamespace(token_ids=list(gen))],
                            metrics=metrics,
                            num_cached_tokens=cached,
                        )
                    )
                for rid in finished_ids:
                    self.active.pop(rid, None)
                return outputs

        class _FakePersistentLLM:
            def __init__(self):
                self._tok = StubTokenizer()
                self.llm_engine = _FakeInnerEngine(StubLLM.next_token)
                self.resets = 0

            def get_tokenizer(self):
                return self._tok

            def reset_prefix_cache(self):
                if self.llm_engine.has_unfinished_requests():
                    return False
                self.resets += 1
                return True

            def generate(self, prompts, params, use_tqdm=False):
                raise AssertionError("LLM.generate() must not be called when llm_engine is present")

        fake_llm = _FakePersistentLLM()
        engine = VLLMEngine(
            llm=fake_llm,
            sampling_params_cls=StubParams,
            collect_request_metrics=True,
        )

        # 1. Consecutive decode steps on a prefilled sequence reuse the same persistent request ID
        seq_a, _ = engine.prefill_prompt("conv_a:v1", [], "Book a flight to Boston", False, max_new_tokens=6)
        rid_a = seq_a.backend_state.engine_req_id
        self.assertIsNotNone(rid_a)
        adds_after_prefill = len(fake_llm.llm_engine.added_requests)
        engine.decode_step([seq_a])
        engine.decode_step([seq_a])
        self.assertEqual(len(fake_llm.llm_engine.added_requests), adds_after_prefill)
        self.assertEqual(seq_a.backend_state.engine_req_id, rid_a)

        # 2. Multi-sequence step advances both in a single llm_engine.step()
        seq_b, _ = engine.prefill_prompt("conv_b:v1", [], "Summarize distributed caching", True, max_new_tokens=6)
        # Note: seq_b prefill aborted seq_a cleanly before stepping alone; next decode_step re-adds seq_a
        steps_before = fake_llm.llm_engine.step_calls
        emitted, _ = engine.decode_step([seq_a, seq_b])
        self.assertEqual(fake_llm.llm_engine.step_calls, steps_before + 1)
        self.assertIsNotNone(emitted[0])
        self.assertIsNotNone(emitted[1])

        # 3. Pausing seq_b aborts it from llm_engine; resuming re-adds and matches greedy reference
        rid_b = seq_b.backend_state.engine_req_id
        engine.decode_step([seq_a])
        self.assertIn(rid_b, fake_llm.llm_engine.aborted_requests)
        self.assertIsNone(seq_b.backend_state.engine_req_id)
        engine.decode_step([seq_a, seq_b])
        while not (seq_a.finished and seq_b.finished):
            live = [s for s in (seq_a, seq_b) if not s.finished]
            engine.decode_step(live)
        self.assertEqual(seq_a.generated_tokens, engine.generate_greedy_reference([], "Book a flight to Boston", 6))
        self.assertEqual(seq_b.generated_tokens, engine.generate_greedy_reference([], "Summarize distributed caching", 6))

        # 4. Prefix-cached verify_and_prefill_final populates request_metrics & prefix cache options
        ref_b = engine.generate_greedy_reference([], "Summarize distributed caching", 6)
        ver_res, ver_state = engine.verify_and_prefill_final(
            "conv_b:final", [], "Summarize distributed caching", ref_b[:3], max_new_tokens=6, reuse_prompt_cache=True
        )
        last_added_prompt_len = len("Summarize distributed caching") + len("user: \nassistant:")
        _, _, ver_params = fake_llm.llm_engine.added_requests[-1]
        self.assertEqual(ver_params.prompt_logprob_start, ver_state.prompt_tokens_len - 1)
        self.assertIs(ver_params.skip_reading_prefix_cache, False)
        self.assertIsNotNone(ver_res.request_metrics)
        self.assertAlmostEqual(ver_res.request_metrics["queue_ms"], 2.0)
        self.assertEqual(ver_res.request_metrics["cached_prompt_tokens"], ver_state.prompt_tokens_len - 1)

        # 5. reset_prefix_cache() aborts active requests first and succeeds
        seq_c, _ = engine.prefill_prompt("conv_c:v1", [], "Active before reset", False, max_new_tokens=6)
        self.assertTrue(fake_llm.llm_engine.has_unfinished_requests())
        engine.reset_prefix_cache()
        self.assertFalse(fake_llm.llm_engine.has_unfinished_requests())
        self.assertIsNone(seq_c.backend_state.engine_req_id)
        self.assertEqual(fake_llm.resets, 1)

        # 6. Full ReplayHarness run across policies preserves exact greedy equivalence and accounting
        traces = load_traces(ROOT / "data/fdb_v2_sample/dev.jsonl")
        schedule = generate_workload_schedule(traces, 1.5, seed=2, target_turns=8)
        harness = ReplayHarness(engine=engine, max_batch_size=4, max_new_tokens=10, warmup_turns=2)
        rows = []
        for pol in ("no_draft", "fixed_interval", "load_reuse_adaptive"):
            engine.reset_prefix_cache()
            metrics, _ = harness.run(schedule, make_controller(pol), "intermediate", 1.5, 2)
            rows.extend(m.to_dict() for m in metrics)
        audit = audit_turn_rows(rows)
        self.assertTrue(audit["artifact_consistent"], audit)
        for ev in schedule:
            expected = engine.generate_greedy_reference(ev.trace.history, ev.trace.final.text, 10)
            for row in rows:
                if row["conversation_id"] == ev.stream_conversation_id and row["turn_id"] == ev.trace.turn_id:
                    self.assertEqual(row["response_tokens"], expected)

    def test_incremental_verify_and_extend_preserves_prefix_and_accounting(self):
        engine = CalibratedMockEngine()
        ctrl = FixedIntervalController(interval_ms=0.0, budget_tokens=6, min_words=2)
        gw = PriorityGateway(engine=engine, controller=ctrl, max_batch_size=4, max_new_tokens=32, record_trace=True)

        # Partial 1 -> Partial 2 (non-revising extension) emits p1_verify and preserves matching tokens
        gw.on_partial_arrive("conv_ext", 0, [], "Book a flight to Boston", 0.0, 100.0)
        gw.step(100.0)  # p1_prefill
        gw.step(120.0)  # decode
        draft_v1 = list(gw.conversations["conv_ext"].active_draft_tokens)
        self.assertGreaterEqual(len(draft_v1), 2)

        gw.on_partial_arrive("conv_ext", 0, [], "Book a flight to Boston tomorrow", 0.0, 300.0)
        self.assertEqual(gw.p1_waiting_prefill[0].prior_draft_tokens, draft_v1)
        gw.step(300.0)  # p1_verify
        self.assertEqual(gw.step_trace[-1].kind, "p1_verify")
        self.assertEqual(gw._turn_canceled_counts[("conv_ext", 0)], 0)
        draft_v2 = list(gw.conversations["conv_ext"].active_draft_tokens)
        self.assertEqual(draft_v2[: len(draft_v1)], draft_v1)
        self.assertGreater(len(draft_v2), len(draft_v1))

        # Partial 3 introduces a spoken correction ("wait no ..."): rejects mismatched suffix cleanly
        gw.on_partial_arrive("conv_ext", 0, [], "Book a flight to Boston tomorrow wait no Chicago", 0.0, 500.0)
        gw.step(500.0)  # p1_verify with rejection
        self.assertGreater(gw._turn_canceled_counts[("conv_ext", 0)], 0)

        gw.on_final_arrive("conv_ext", 0, [], "Book a flight to Boston tomorrow wait no Chicago.", 0.0, 700.0)
        completed = []
        t = 700.0
        while gw.has_work():
            dt, done = gw.step(t)
            t += max(0.1, dt)
            completed.extend(done)
        self.assertEqual(len(completed), 1)
        rec = completed[0]
        self.assertEqual(rec.drafted_tokens, rec.accepted_tokens + rec.canceled_tokens)
        self.assertEqual(rec.response_tokens, engine.generate_greedy_reference([], "Book a flight to Boston tomorrow wait no Chicago.", 32))

    def test_lmsys_dataset_builder_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev, held = build_lmsys_dataset(
                tmp,
                source_path=ROOT / "data/lmsys/prompts_100.json",
                seed=42,
            )
            self.assertEqual(len(dev), 48)
            self.assertEqual(len(held), 47)
            validate_split_isolation(dev, held)
            self.assertTrue(all(t.family == "lmsys" for t in dev + held))
            self.assertTrue(any(len(t.partials) >= 2 for t in dev))

            schedule = generate_workload_schedule(dev, 0.5, seed=1, target_turns=10)
            harness = ReplayHarness(CalibratedMockEngine(), warmup_turns=2)
            rows = []
            for pol in ("no_draft", "fixed_interval"):
                metrics, summary = harness.run(schedule, make_controller(pol), "light", 0.5, 1)
                self.assertEqual(summary.num_turns, 8)
                rows.extend(m.to_dict() for m in metrics)
            audit = audit_turn_rows(rows)
            self.assertTrue(audit["artifact_consistent"], audit)

    def test_mt_bench_dataset_builder_and_multiturn_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            dev, held = build_mt_bench_dataset(
                tmp_dir / "two_turn",
                questions_path=ROOT / "data/mt_bench/question.jsonl",
                answers_path=ROOT / "data/mt_bench/turn1_answers_gpt4.jsonl",
                seed=42,
            )
            self.assertEqual(len(dev), 80)
            self.assertEqual(len(held), 80)
            self.assertEqual(len({t.conversation_id for t in dev}), 40)
            self.assertEqual(len({t.conversation_id for t in held}), 40)
            validate_split_isolation(dev, held)

            dev_cats = Counter(t.family for t in dev)
            held_cats = Counter(t.family for t in held)
            self.assertEqual(len(dev_cats), 8)
            self.assertEqual(dev_cats, held_cats)
            self.assertTrue(all(cnt == 10 for cnt in dev_cats.values()))

            for trace in dev:
                if trace.turn_id == 0:
                    self.assertEqual(trace.history, [])
                else:
                    self.assertEqual(trace.turn_id, 1)
                    self.assertEqual(len(trace.history), 2)
                    self.assertEqual([m["role"] for m in trace.history], ["user", "assistant"])

            # Verify single-turn (max_turns=1) builder without Turn-1 answers
            dev_1t, held_1t = build_mt_bench_dataset(
                tmp_dir / "one_turn",
                questions_path=ROOT / "data/mt_bench/question.jsonl",
                answers_path=None,
                seed=42,
                max_turns=1,
            )
            self.assertEqual(len(dev_1t), 40)
            self.assertEqual(len(held_1t), 40)
            validate_split_isolation(dev_1t, held_1t)

            # Verify FastChat model_answer and ReplayHarness turns JSONL Turn-1 parsers
            fastchat_ans = tmp_dir / "fastchat_ans.jsonl"
            fastchat_ans.write_text(
                json.dumps({"question_id": 81, "model_id": "qwen2.5-7b", "choices": [{"turns": ["Custom fastchat reply", "Followup"]}]}) + "\n",
                encoding="utf-8",
            )
            parsed_fc = load_mt_bench_turn1_answers(fastchat_ans)
            self.assertEqual(parsed_fc[81], ("Custom fastchat reply", "qwen2.5-7b"))

            replay_ans = tmp_dir / "turns_replay.jsonl"
            replay_ans.write_text(
                json.dumps({"conversation_id": "dev_mt_bench_081#s0", "turn_id": 0, "policy_name": "no_draft", "response_text": "Turn 0 reply"}) + "\n"
                + json.dumps({"conversation_id": "dev_mt_bench_081#s0", "turn_id": 1, "policy_name": "no_draft", "response_text": "Turn 1 ignore"}) + "\n",
                encoding="utf-8",
            )
            parsed_rp = load_mt_bench_turn1_answers(replay_ans)
            self.assertEqual(parsed_rp[81], ("Turn 0 reply", "no_draft"))

            # End-to-end multi-turn replay across policies
            schedule = generate_workload_schedule(dev, 0.8, seed=1, target_turns=16)
            harness = ReplayHarness(CalibratedMockEngine(), warmup_turns=2)
            rows = []
            categories_seen = set()
            for pol in ("no_draft", "fixed_interval", "load_reuse_adaptive"):
                metrics, summary = harness.run(schedule, make_controller(pol), "light", 0.8, 1)
                self.assertEqual(summary.num_turns, 14)
                categories_seen.update(summary.by_family.keys())
                rows.extend(m.to_dict() for m in metrics)
            self.assertTrue(categories_seen <= set(dev_cats.keys()))
            self.assertGreaterEqual(len(categories_seen), 2)
            audit = audit_turn_rows(rows)
            self.assertTrue(audit["artifact_consistent"], audit)

    def test_all_new_cache_and_semantic_policies_preserve_equivalence_and_conservation(self):
        traces = load_traces(ROOT / "data/fdb_v2_sample/dev.jsonl")
        engine = CalibratedMockEngine()
        harness = ReplayHarness(engine, warmup_turns=3)
        policies = (
            "no_draft",
            "stability_skip",
            "lease_backoff",
            "prob_probation",
            "gdsf_utility",
            "arc_shadow",
        )
        rows = []
        ref_cache = {}
        for load_name, rps in (("light", 0.25), ("intermediate", 1.6), ("heavy", 4.2)):
            schedule = generate_workload_schedule(traces, rps, seed=1, target_turns=18)
            for ev in schedule:
                ref_cache[(ev.stream_conversation_id, ev.trace.turn_id)] = engine.generate_greedy_reference(
                    ev.trace.history, ev.trace.final.text
                )
            for pol in policies:
                metrics, summary = harness.run(schedule, make_controller(pol), load_name, rps, 1)
                self.assertEqual(summary.num_turns, 15)
                for m in metrics:
                    self.assertEqual(
                        m.response_tokens,
                        ref_cache[(m.conversation_id, m.turn_id)],
                        f"Greedy mismatch for {pol} on {load_name} turn {m.conversation_id}:t{m.turn_id}",
                    )
                rows.extend(m.to_dict() for m in metrics)
        audit = audit_turn_rows(rows)
        self.assertTrue(audit["artifact_consistent"], audit)

    def test_decoupled_p1_prefill_and_decode_piggybacking(self):
        ctrl = LeaseBackoffGateController()
        gateway = PriorityGateway(CalibratedMockEngine(), ctrl, max_batch_size=8, record_trace=True)
        gateway.on_partial_arrive("bg", 0, [], "Book a flight to Boston tomorrow", 0.0, 100.0)
        dt, _ = gateway.step(100.0)  # runs p1_prefill
        now = 100.0 + dt
        self.assertEqual(len(gateway.p1_decoding), 1)
        before_bg = list(gateway.p1_decoding[0].seq_state.generated_tokens)

        # Foreground arrival puts P0 into active decoding after p0_prefill
        gateway.on_final_arrive("fg", 0, [], "Explain distributed caching strategies", 0.0, now)
        dt, _ = gateway.step(now)  # runs p0_prefill
        now += dt
        self.assertEqual(len(gateway.p0_decoding), 1)

        server = gateway.get_server_state(now)
        self.assertFalse(ctrl.allow_p1_prefill(server))
        self.assertTrue(ctrl.allow_p1_decode(server))

        # A second background partial arriving during P0 active must not cancel in-flight P1 decode
        gateway.on_partial_arrive(
            "bg", 0, [], "Book a flight to Boston tomorrow morning", 0.0, now
        )
        self.assertEqual(len(gateway.p1_decoding), 1)
        self.assertEqual(len(gateway.p1_waiting_prefill), 0)

        dt, _ = gateway.step(now)  # runs decode step with both P0 + P1 active
        self.assertEqual(gateway.step_trace[-1].kind, "decode")
        self.assertEqual(gateway.step_trace[-1].p0_active, 1)
        self.assertEqual(gateway.step_trace[-1].p1_active, 1)
        self.assertGreater(len(gateway.conversations["bg"].active_draft_tokens), len(before_bg))

    def test_cache_policy_mechanisms(self):
        # 1. lease_backoff issues fewer p1_verify steps than fixed_interval on long 12-partial turn
        long_partials = [
            f"Explain how distributed cache eviction works step {i} and describe latency effects"
            for i in range(1, 13)
        ]

        def _count_p1_writes(ctrl):
            gw = PriorityGateway(CalibratedMockEngine(), ctrl, record_trace=True)
            t = 0.0
            for idx, txt in enumerate(long_partials):
                arrive_t = idx * 600.0
                while gw.has_work() and t < arrive_t:
                    dt, _ = gw.step(t)
                    if dt <= 0:
                        break
                    t += dt
                t = max(t, arrive_t)
                gw.on_partial_arrive("c_long", 0, [], txt, 0.0, t)
            gw.on_final_arrive("c_long", 0, [], long_partials[-1] + ".", 0.0, 12 * 600.0)
            t = max(t, 12 * 600.0)
            while gw.has_work():
                dt, _ = gw.step(t)
                t += max(0.1, dt)
            return sum(1 for s in gw.step_trace if s.kind in ("p1_prefill", "p1_verify"))

        self.assertLess(
            _count_p1_writes(LeaseBackoffGateController()),
            _count_p1_writes(FixedIntervalController()),
        )

        # 2. prob_probation promotes on >=50% partial verify survival and evicts probation first
        pp = ProbabilisticProbationController()
        gw = PriorityGateway(CalibratedMockEngine(), pp, max_batch_size=3)
        gw.on_partial_arrive("c1", 0, [], "Book a flight to Boston", 0.0, 0.0)
        conv1 = gw.conversations["c1"]
        conv1.draft_tier = "probation"
        pp.on_p1_write_complete(conv1, True, 80.0, accepted_count=4, prior_count=6, emitted_count=1, server_state=gw.get_server_state(80.0))
        self.assertEqual(conv1.draft_tier, "protected")
        from src.controllers import ActiveDraftInfo
        cands = [
            ActiveDraftInfo("c1", 0, 1, "text1", generated_len=8, remaining_budget=4, tier="protected"),
            ActiveDraftInfo("c2", 0, 1, "text2", generated_len=5, remaining_budget=2, tier="probation"),
        ]
        conv2 = ConversationState("c2")
        self.assertEqual(pp.select_p1_eviction_index(cands, {"c1": conv1, "c2": conv2}, gw.get_server_state(100.0)), 1)

        # 3. gdsf_utility purges stale queued writes and advances l_clock on eviction
        gdsf = GDSFUtilitySchedulerController(max_queue_age_ms=300.0)
        sstate = gw.get_server_state(1000.0)
        q_old = QueuedDraftInfo("c1", 0, 1, "Book a flight", enqueued_ms=500.0, prior_draft_len=0, remaining_budget=8)
        self.assertTrue(gdsf.should_drop_queued_p1(conv1, q_old, sstate))
        ev_idx = gdsf.select_p1_eviction_index(cands, {"c1": conv1, "c2": conv2}, sstate)
        self.assertIn(ev_idx, (0, 1))
        gdsf.on_p1_evicted(conv1, cands[0], sstate)
        self.assertGreater(gdsf.l_clock, 0.0)

        # 4. arc_shadow tracks shadow hits and reduces p_admit only when P1 writes recently ran
        arc = ARCShadowCongestionController(w_target_ms=15.0, initial_p_admit=0.8)
        conv_arc = ConversationState("arc_c")
        conv_arc.turn_id = 0
        conv_arc.update_partial("Book a flight to Boston", 100.0)
        p_before = arc.p_admit
        # Pure P0-to-P0 wait (no recent P1 writes) should not decrease p_admit
        arc.on_turn_completed(conv_arc, 0, 0, queue_wait_ms=45.0, final_text="Book a flight to Boston tomorrow.")
        self.assertGreaterEqual(arc.p_admit, p_before)
        # Wait after a recent P1 write triggers causal multiplicative backoff & records shadow hit
        arc._record_ghost(conv_arc)
        arc.on_p1_write_complete(conv_arc, False, 80.0, 0, 0, 1, gw.get_server_state(180.0))
        p_before = arc.p_admit
        arc.on_turn_completed(conv_arc, 0, 0, queue_wait_ms=45.0, final_text="Book a flight to Boston tomorrow.")
        self.assertLess(arc.p_admit, p_before)
        self.assertGreater(arc.ema_shadow_hit, 0.5)

    def test_load_scale_scales_arrival_rates(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [
                sys.executable,
                str(ROOT / "scripts/run_experiment.py"),
                "--mode",
                "mock",
                "--loads",
                "light,heavy",
                "--load_scale",
                "2.0",
                "--policies",
                "no_draft",
                "--seeds",
                "1",
                "--target_turns",
                "6",
                "--warmup_turns",
                "1",
                "--output_dir",
                tmp,
                "--no_timeline",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summaries = json.loads((Path(tmp) / "summaries_mock_dev.json").read_text())
            by_load = {s["load_regime"]: s for s in summaries}
            self.assertAlmostEqual(by_load["light"]["arrival_rate_rps"], 0.5)
            self.assertAlmostEqual(by_load["heavy"]["arrival_rate_rps"], 8.4)
            manifest = json.loads((Path(tmp) / "manifest_mock_dev.json").read_text())
            self.assertAlmostEqual(manifest["load_scale"], 2.0)
            self.assertEqual(manifest["effective_load_rates_rps"], {"light": 0.5, "heavy": 8.4})


if __name__ == "__main__":
    unittest.main()
