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
    ConversationState,
    FixedIntervalController,
    LoadReuseAdaptiveController,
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


if __name__ == "__main__":
    unittest.main()
