# PredGen through vLLM: implementation and evaluation plan


The single-user text replay is implemented in `vllm_predgen.py` and awaits CUDA
validation.

## Objective

Reproduce PredGen-Greedy's text-generation mechanism using vLLM for one user,
then measure its behavior across concurrent conversations on one shared GPU.
Evaluate whether selective scheduling improves the latency/compute tradeoff.
Do not assume a sharp saturation threshold or a universal K/2 user boundary.

## Milestone 1: single-user algorithm

Implement the port under `PredGen/`, with an engine adapter separate from the
per-conversation state machine. Initially support only unpenalized greedy
generation, text replay, and token-level verification; TTS, reflection, and
CLLM are outside this milestone.

State: conversation/turn identity, current transcript version, candidate tokens
and source version, active request ID, input-final flag, and timing records.

Loop:

1. Read available input and generate the initial candidate.
2. At the next poll, score the newer prompt plus the previous candidate.
3. Accept its matching prefix, take the correct next token, and continue.
4. Repeat while input is incomplete.
5. Verify against the final prompt, then complete the response.

Initially match the existing loop's polling, five-second initial advance, initial 30-token
budget, and intermediate ten-step budget. Expose these settings in metadata.
Treat alternative triggers, immediate cancellation, and different budgets as
separate variants. Fix known implementation defects explicitly rather than carrying
them into a correctness reference.

### vLLM execution path

The single-user replay keeps one offline engine loaded and submits multi-token
generation requests. The concurrent implementation will use an asynchronous
engine so conversations can have requests in flight together.

- The draft check sends the formatted current prompt and candidate IDs. With
  the locked vLLM 0.34.0, it requests predictions starting at the last prompt
  position, which predicts the first draft token. vLLM reuses any matching cache
  blocks before that position and computes the rest in the same request. The
  check requires a rank-1 prediction at each position it examines.
- At a mismatch, the replacement comes from prompt-position scores. The output
  token following the entire rejected candidate is not a valid replacement.
- Continuation request: current prompt + accepted prefix + replacement token.
- vLLM manages KV blocks and prefix reuse; application code does not slice
  Hugging Face caches. Measure scoring/continuation prefill overhead and actual
  reuse rather than assuming cache behavior.
- Pin model/tokenizer revisions, vLLM, dtype, hardware, stop rules, sampling,
  and scheduler settings. Probe prompt-scoring/cache compatibility on that
  installed version before selecting an optimization strategy.

Separate requests preserve the verify-and-update algorithm and can add prefill
overhead. The runner caps the total response at 128 tokens by default. If the
input is already complete at the initial poll, it generates directly from the
full prompt. Both draft and wait modes stream final generation and report
first-sentence and response completion times from final input arrival, along
with scoring and continuation durations.

### Validation gate

Test full acceptance, first and middle mismatches, all-rejected candidates,
growing sums, transcript replacements, repeated partials, EOS, and output caps.
Compare acceptance against direct greedy sequences for fixed prompt/candidate
snapshots. Compare every final response token-for-token with direct generation
under the same vLLM configuration. Investigate batch/scoring numerical
differences; temperature zero alone is not an invariance guarantee.

Run the Hugging Face reference and the port on identical fixed snapshots to
compare algorithm decisions. Complete timed loops may see different partials
because their compute speeds differ; distinguish this from algorithm mismatch.

## Milestone 2: instrumentation

Record transcript arrival, poll, request submission, first execution where
observable, verification completion, accepted prefix length, continuation,
first verified token, first verified sentence, and response completion. Log
request versions, canceled/stale outputs, generated/discarded tokens, and
available cache/scheduler metrics.

Primary TTFS = first final-prompt-verified sentence available time minus final
transcript arrival time. Include polling overrun, queueing, verification,
continuation, and gateway overhead. Record wall-clock timings and their clock
source; keep the existing update-local TTFS separately if needed. Do not call text
TTFS audio latency or scheduled call occupancy measured GPU utilization.

## Milestone 3: shared engine and correctness

Run independent conversation state machines against the same engine. Initially
allow unrestricted PredGen updates. Preserve a common offered input timeline
across policies. Keep at most one committing update per conversation and reject
late results from superseded versions. Input completion makes subsequent
verification/continuation foreground work; input-time verification is background
work just like drafting.

Keep engine optimizations identical across policies. Verify actual request
priority and cancellation semantics; a gateway P0/P1 label does not guarantee
immediate engine preemption. Bound and measure outstanding speculative work.

## Milestone 4: capacity and interference profiling

Distinguish connected conversations N, active foreground work F(t), speculative
work D(t), and actual scheduled batch composition B(t). A speaking user need
not occupy a decode slot. `max_num_seqs` is a configuration limit, not a measured
hardware saturation point.

For fixed model, context lengths, engine configuration, and hardware:

1. Sweep foreground concurrency F (coarse powers of two, then refine).
2. Pair each run with the identical foreground workload plus one speculative
   stream. Measure draft prefill/decode and verification/continuation separately.
3. Measure foreground P50/P95 inter-token latency, completion delay, throughput,
   queueing, and cache pressure. Repeat, pair seeds, and report variability.
4. Sweep D as well to map interference across (F, D).
5. Repeat key points with different context lengths and prefill loads.

Choose and document an interference tolerance before the final sweep. An
operational K may be the first tested F with repeatable degradation beyond that
tolerance for a specified background workload. Report K's conditions and
uncertainty; no transition is guaranteed to be abrupt or monotonic.

Adding one draft may slow foreground requests without worsening the aggregate
outcome. Measure beneficiary latency gains and other users' costs separately.
Do not equate an interference threshold with a universal speculation cutoff.

## Milestone 5: scheduling experiments

Sweep offered arrival rates from sparse traffic to sustained overload, with
stable/high-reuse inputs, controlled late changes, and low-reuse arithmetic
diagnostics. Keep natural examples alongside synthetic stress cases. Measure
actual reuse rather than assigning it from transcript stability alone.

Compare:

| Policy | Purpose |
| --- | --- |
| No drafting | Non-speculative reference. |
| Unrestricted PredGen | Same update mechanism for all conversations. |
| Load-only + FIFO/random choice | Strong simple admission baseline. |
| Load + past reuse | Test budgets/selection based on observed accepted lengths. |
| Load + reuse + transcript signals | Test added value of stability/edit information. |

Keep prompt formatting, candidate updates, final verification, output limits,
and engine settings common across policies. Use development data for settings,
then freeze them before held-out evaluation. Reuse the same offered schedules
and warmup identities; reset cache state consistently between paired runs and
run reference checks outside measured workloads.

The simplified slot model F + D <= K is a baseline hypothesis. A K/2 boundary
requires the extra assumption F approximately M and D approximately M. It does
not follow from M connected conversations and must not be imposed as a result.

Report median/P95 post-utterance latency, deadline attainment, useful throughput,
foreground interference, speculative tokens/compute, acceptance/waste, and
exact-output checks. Later interactive tests should assess correction handling
and task completion; synthetic replay alone does not establish those outcomes.

## Intended figures

1. Foreground interference over (F, D), with context and prefill conditions.
2. Median/P95 latency and deadline attainment versus offered load.
3. Policy gain over load and observed reuse.
4. Latency benefit versus speculative compute spent.

Possible finding: selection extends the useful operating region of speculation.
Possible alternative: a simple load-only gate suffices, or this vLLM execution
path's overhead prevents useful gains. Preserve and report either result.
