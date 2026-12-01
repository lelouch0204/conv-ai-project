"""Stage admission and exact-output regressions with chunked native prefill."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.controllers import ConversationState, ServerState, make_controller
from src.controllers.stage_aware import StageAwareController, StageAwareReuseController
from src.data import load_traces, build_lmsys_benchmark, load_lmsys_prompts
from src.engine import CalibratedMockEngine, VLLMEngine
from src.scheduler import PriorityGateway
from src.simulator import ReplayHarness, generate_workload_schedule
from src.validation import audit_turn_rows


class Params:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(map(str, tokens))


class NativeLLM:
    """Causal fake with delayed/chunked prefills and cumulative token outputs."""

    def __init__(self, chunk=64):
        self.llm_engine = self
        self.active = {}
        self.aborted = []
        self.added = []
        self.chunk = chunk

    @staticmethod
    def next_token(ids):
        return (sum(ids) + len(ids) * 7) % 25 + 10

    def get_tokenizer(self):
        return Tokenizer()

    def reset_prefix_cache(self):
        return not self.active

    def add_request(self, rid, prompt, params):
        ids = list(prompt['prompt_token_ids'])
        self.active[rid] = dict(ids=ids, params=params, tokens=[], remaining=len(ids))
        self.added.append(rid)

    def abort_request(self, ids):
        self.aborted.extend(ids)
        for rid in ids:
            self.active.pop(rid, None)

    def has_unfinished_requests(self):
        return bool(self.active)

    def step(self):
        outputs = []
        for rid, job in list(self.active.items()):
            job['remaining'] -= self.chunk
            if job['remaining'] > 0:
                continue
            ids, tokens, params = job['ids'], job['tokens'], job['params']
            logs = None
            if getattr(params, 'prompt_logprobs', None):
                logs = [None] + [
                    {self.next_token(ids[:i]): SimpleNamespace(rank=1, logprob=-0.1)}
                    for i in range(1, len(ids))
                ]
            tokens.append(self.next_token(ids + tokens))
            finished = len(tokens) >= params.max_tokens
            outputs.append(SimpleNamespace(request_id=rid, finished=finished,
                outputs=[SimpleNamespace(token_ids=list(tokens))], prompt_logprobs=logs))
            if finished:
                self.active.pop(rid)
        return outputs


def state(**kw):
    values = dict(now_ms=100, p0_queue_len=0, p0_active_count=0, p1_queue_len=0,
                  p1_active_drafts=0, current_batch_size=0, max_batch_size=8)
    values.update(kw)
    return ServerState(**values)


class TestStageAware(unittest.TestCase):
    def test_full_benchmark_preserves_original_records_and_exact_prompt_text(self):
        prompts = load_lmsys_prompts(preserve_whitespace=True)
        with tempfile.TemporaryDirectory() as tmp:
            traces = build_lmsys_benchmark(tmp)
            reloaded = load_traces(Path(tmp) / 'benchmark.jsonl')
        self.assertEqual(len(traces), 100)
        self.assertEqual([t.final.text for t in reloaded], prompts)
        self.assertTrue(all(t.history[0]['role'] == 'system' for t in traces))
        self.assertEqual(len({t.conversation_id for t in traces}), 100)

    def test_stage_aware_actually_batches_resident_draft_with_foreground_decode(self):
        llm = NativeLLM(chunk=1024)
        engine = VLLMEngine(llm=llm, sampling_params_cls=Params)
        gw = PriorityGateway(engine, StageAwareController(), record_trace=True)
        gw.on_partial_arrive('speaking', 0, [], 'Explain why the seasons change', 0, 0)
        gw.step(0)
        draft_rid = gw.p1_decoding[0].seq_state.backend_state.engine_req_id
        gw.on_final_arrive('finished', 0, [], 'Explain gravity', 0, 1)
        gw.step(1)  # foreground prefill plus already resident draft decode
        gw.step(2)  # shared decode tick
        self.assertEqual(gw.step_trace[-1].kind, 'decode')
        self.assertEqual(gw.step_trace[-1].p0_active, 1)
        self.assertEqual(gw.step_trace[-1].p1_active, 1)
        self.assertNotIn(draft_rid, llm.aborted)

    def test_foreground_latency_is_recorded_while_another_request_prefills(self):
        llm = NativeLLM(chunk=16)
        engine = VLLMEngine(llm=llm, sampling_params_cls=Params)
        gw = PriorityGateway(engine, make_controller('no_draft'), max_new_tokens=12,
                             min_sentence_tokens=1, sentence_fallback_tokens=3)
        native_step = engine.advance_batch
        def tick(sequences, prefills):
            native_step(sequences, prefills)
            return 1.0
        now = 0
        completed = []
        with patch.object(engine, 'advance_batch', side_effect=tick):
            gw.on_final_arrive('a', 0, [], 'A short prompt', 0, 0)
            while gw.p0_decoding == [] or gw.p0_decoding[0].seq_state is None:
                dt, rows = gw.step(now)
                now += dt
            first_ready = now
            rid = gw.p0_decoding[0].seq_state.backend_state.engine_req_id
            gw.on_final_arrive('b', 0, [], 'A longer prompt with many more tokens ' * 6, now, now)
            for _ in range(200):
                if not gw.has_work():
                    break
                dt, rows = gw.step(now)
                now += dt
                completed.extend(rows)
        record = next(r for r in completed if r.conversation_id == 'a')
        self.assertEqual(record.ttfs_ms, first_ready + 2)
        self.assertNotIn(rid, llm.aborted)
        self.assertEqual(len(completed), 2)

    def test_reuse_adapts_within_single_turn_and_ranks_without_future_information(self):
        c = StageAwareReuseController(interval_ms=0, reuse_alpha=1)
        good = ConversationState('good')
        bad = ConversationState('bad')
        for conv in [good, bad]:
            conv.update_partial('Explain the seasons with an example', 0)
            conv.last_draft_trigger_ms = 0
        c.on_partial_verified(good, 16, 20)
        c.on_partial_verified(bad, 0, 20)
        self.assertEqual(c.decide(good, state()).draft_budget_tokens, 16)
        self.assertEqual(c.decide(bad, state()).draft_budget_tokens, 4)
        self.assertGreater(c.draft_priority(good, 100), c.draft_priority(bad, 100))
        self.assertEqual(good.total_drafted_turns, 0)  # no completed turn was needed
        self.assertEqual(good.partial_verifications, 1)
        ablated = StageAwareReuseController(interval_ms=0, adaptive_budget=False, reuse_ranking=False)
        self.assertEqual(ablated.decide(bad, state()).draft_budget_tokens, 20)
        self.assertEqual(ablated.draft_priority(good, 100), ablated.draft_priority(bad, 100))
        bad.draft_wait_since_ms = 0
        good.draft_wait_since_ms = 14000
        self.assertGreater(c.draft_priority(bad, 15000), c.draft_priority(good, 15000))

    def test_separate_prefill_and_decode_budgets(self):
        c = StageAwareController(decode_profile={1: 30, 2: 31, 3: 40})
        busy = state(p0_active_count=1, current_batch_size=1)
        self.assertFalse(c.allow_background_prefill(busy, 50))
        self.assertEqual(c.background_decode_limit(busy), 1)
        self.assertTrue(c.allow_background_prefill(state(), 256))
        self.assertFalse(c.allow_background_prefill(state(), 257))
        self.assertEqual(c.background_decode_limit(state(p0_queue_len=1)), 0)
        self.assertFalse(c.allow_background_prefill(state(live_context_tokens=32760), 20))
        c.on_decode_step(1, 1, 100)
        self.assertEqual(c.background_decode_limit(busy), 0)

    def test_foreground_remains_resident_during_chunked_prefill_and_verification(self):
        llm = NativeLLM(chunk=16)
        engine = VLLMEngine(llm=llm, sampling_params_cls=Params)
        first = engine.begin_prefill('foreground', [], 'short', True, 40)
        while first.sequence is None:
            engine.advance_batch([], [first])
        seq = first.sequence
        rid = seq.backend_state.engine_req_id
        before = len(seq.generated_tokens)
        second = engine.begin_prefill('other', [], 'a long prompt ' * 10, True, 8)
        engine.advance_batch([seq], [second])
        self.assertIsNone(second.sequence)
        self.assertEqual(len(seq.generated_tokens), before + 1)
        self.assertNotIn(rid, llm.aborted)
        self.assertEqual(seq.backend_state.engine_req_id, rid)
        engine.cancel_prefill(second)
        target_ids = engine._format_prompt_ids([], 'final request')
        draft = []
        for _ in range(4):
            draft.append(llm.next_token(target_ids + draft))
        verify = engine.begin_prefill('verify', [], 'final request', True, 8, draft)
        while verify.sequence is None:
            engine.advance_batch([seq], [verify])
        self.assertEqual(verify.verification.accepted_count, 4)
        self.assertNotIn(rid, llm.aborted)
        engine.reset_prefix_cache()
        self.assertFalse(llm.active)

    def test_queued_updates_coalesce_and_end_of_input_cancels_pending_prefill(self):
        llm = NativeLLM(chunk=8)
        engine = VLLMEngine(llm=llm, sampling_params_cls=Params)
        gw = PriorityGateway(engine, StageAwareController(interval_ms=0, prefill_token_budget=2048))
        gw.on_partial_arrive('user', 0, [], 'Explain this long unfinished request', 0, 0)
        gw.step(0)
        pending_id = gw.p1_decoding[0].pending.backend_state['rid']
        gw.on_partial_arrive('user', 0, [], 'Explain this long unfinished request with examples', 0, 10)
        self.assertIn(pending_id, llm.aborted)
        self.assertEqual(len(gw.p1_waiting_prefill), 1)
        self.assertTrue(gw.p1_waiting_prefill[0].partial_text.endswith('examples'))
        gw.step(10)
        final_pending = gw.p1_decoding[0].pending.backend_state['rid']
        gw.on_final_arrive('user', 0, [], 'Explain this request', 0, 20)
        self.assertIn(final_pending, llm.aborted)
        self.assertFalse(gw.p1_waiting_prefill)
        self.assertFalse(gw.p1_decoding)
        completed = []
        now = 20
        while gw.has_work():
            dt, rows = gw.step(now)
            now += max(dt, 0.1)
            completed.extend(rows)
        expected = engine.generate_greedy_reference([], 'Explain this request', 48)
        self.assertEqual(completed[0].response_tokens, expected)
        self.assertEqual(completed[0].drafted_tokens, 0)

    def test_native_and_mock_replays_preserve_outputs_and_accounting(self):
        traces = load_traces(ROOT / 'data/lmsys/dev.jsonl')
        schedule = generate_workload_schedule(traces, 4.2, seed=4, target_turns=8)
        for engine in [CalibratedMockEngine(), VLLMEngine(llm=NativeLLM(), sampling_params_cls=Params)]:
            rows = []
            for name in ['no_draft', 'fixed_interval', 'stage_aware', 'stage_aware_reuse']:
                engine.reset_prefix_cache()
                harness = ReplayHarness(engine, max_new_tokens=12, record_timeline=True)
                metrics, _ = harness.run(schedule, make_controller(name), 'heavy', 4.2, 4)
                rows.extend(m.to_dict() for m in metrics)
                self.assertEqual(len(metrics), len(schedule))
            self.assertTrue(audit_turn_rows(rows)['artifact_consistent'])
            for ev in schedule:
                ref = engine.generate_greedy_reference(ev.trace.history, ev.trace.final.text, 12)
                for row in rows:
                    if row['conversation_id'] == ev.stream_conversation_id:
                        self.assertEqual(row['response_tokens'], ref)

    def test_final_arrival_interrupts_active_draft_and_preserves_token_accounting(self):
        engine = VLLMEngine(llm=NativeLLM(chunk=1024), sampling_params_cls=Params)
        gw = PriorityGateway(engine, StageAwareReuseController(interval_ms=0))
        gw.on_partial_arrive('u', 0, [], 'Describe the seasons on earth', 0, 0)
        gw.step(0)
        gw.step(1)
        self.assertEqual(len(gw.conversations['u'].active_draft_tokens), 2)
        gw.on_partial_arrive('u', 0, [], 'Describe the seasons on earth with examples', 0, 2)
        gw.step(2)
        self.assertEqual(gw.conversations['u'].partial_verifications, 1)
        gw.on_final_arrive('u', 0, [], 'Describe winter in the southern hemisphere', 0, 3)
        records = []
        now = 3
        for _ in range(200):
            if not gw.has_work():
                break
            dt, rows = gw.step(now)
            now += max(0.1, dt)
            records.extend(rows)
        self.assertFalse(gw.has_work())
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record.drafted_tokens, record.accepted_tokens + record.canceled_tokens)
        self.assertEqual(record.response_tokens, engine.generate_greedy_reference([], 'Describe winter in the southern hemisphere', 48))


if __name__ == '__main__':
    unittest.main()
