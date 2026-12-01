# StageAware and reuse scheduling: policies, experiments, and RTX 6000 results

**Experiment:** PACE Slurm array `7463932`, December 1, 2026.  
**Code:** `56ed1b6f99b7d54f7aa5891d93ff71c60762836d` on `feat/stage-aware-scheduling`.  
**Status:** All 15 timed conditions completed, but every load failed strict output validation. The performance measurements below are diagnostic observations, not validated equivalent-output improvements.

## 1. What the project is testing

The project asks when a voice assistant should start drafting an answer before a user finishes speaking, particularly when several users share one GPU. Early drafting can move some response work into the listening period. It can also waste work when later words change the request, and that speculative work can delay responses to users who have already finished speaking.

The implemented experiment replays text prefixes as synthetic partial transcripts. A shared gateway schedules two classes of work:

- **Foreground, or P0:** verify and answer a completed user request.
- **Background, or P1:** draft an answer to an incomplete request.

When another prefix arrives, an existing candidate can be checked against the updated prompt and extended from its accepted prefix. At the final transcript, the candidate is verified again; rejected tokens are discarded and generation continues from the accepted prefix. An accepted prefix is therefore a claim about token consistency under the verifier, not an assessment of answer quality.

The intended correctness contract is that the entire returned token sequence matches direct greedy generation on the final prompt, subject to the same output cap. Our independent checks show that this contract does **not** hold for the full RTX experiment. Even NoDraft differs from the direct reference on some requests.

This is a shared-GPU text replay experiment. It does not yet measure live ASR, synthesized speech, interactive task completion, or complete multi-turn conversations.

## 2. Policies implemented and evaluated

All five policies use the same model, gateway, prompt format, verifier, output cap, and offered workload within each load condition. The implementations are in [policies.py](src/controllers/policies.py), [stage_aware.py](src/controllers/stage_aware.py), and [gateway.py](src/scheduler/gateway.py).

| Report name | Code name | Main decision |
| --- | --- | --- |
| NoDraft | `no_draft` | Wait for the final transcript before doing model work. |
| FixedInterval | `fixed_interval` | Draft on eligible partial arrivals, regardless of foreground load or observed reuse. |
| IdleReuse | `load_reuse_adaptive` | Draft only when foreground is idle; size drafts from past accepted lengths. |
| StageAware | `stage_aware` | Gate speculative prefill separately from resident background decoding. |
| StageAwareReuse | `stage_aware_reuse` | Apply StageAware gates, then adapt draft budgets and candidate priority using intermediate reuse observations. |

### NoDraft and FixedInterval

NoDraft provides the wait-until-finished baseline. It still shares foreground capacity across concurrent users.

FixedInterval becomes eligible after at least three words and a 500 ms cooldown. The decision is evaluated when a partial transcript arrives; there is no timer that launches drafts during silence. Each eligible refresh has a budget of 20 **new** tokens, in addition to any retained accepted prefix. This baseline is deliberately load blind and does not use semantic-readiness or correction cues.

FixedInterval uses our common gateway. It is not an exact reproduction of the standalone PredGen loop on Abhishek's branch.

### IdleReuse

IdleReuse requires both the foreground queue and active foreground set to be empty. It caps queued/active background requests globally at one and pauses background execution while foreground work exists.

Its extension budget is the rounded exponential moving average (EMA) of the conversation's accepted draft length, bounded to 4–20 tokens. The EMA starts at 12 tokens and uses update weight 0.4. However, these LMSYS traces have only one turn per conversation. There is no previous completed turn from which to learn before the current answer, so the cross-turn reuse component effectively remains a 12-token initial budget in this experiment. This baseline principally tests idle-only speculation here.

### StageAware: distinguish prefill from decode

Prefill processes an input context; decoding extends a resident response. StageAware's hypothesis is that speculative prompt work should have a stricter admission rule than continuing a draft that is already resident.

The implemented rules are:

1. **Defer and coalesce speculative prefills while any foreground work is queued or active.** Keep the latest eligible partial instead of executing every stale update.
2. **Admit only small speculative contexts:** estimated prompt plus candidate must fit a 256-token admission cap. The estimate counts the full context rather than assuming prefix-cache hits. This is separate from vLLM's 512-token batching budget.
3. **Allow up to two resident background decode sequences in spare slots**, subject to the foreground queue, context guard, and predicted decode cost.
4. **Use a batch-size cost profile:** with foreground active, the predicted mixed decode cost should be at most 100 ms and at most 1.10 times the foreground-only estimate. With an unknown entry, permit one background sequence as a cold-start probe. Decode-only frontend observations update the estimate with EMA weight 0.3; no external profile was supplied in this run.
5. **Gate resumption as prefill.** Pausing a background request aborts its native request; resuming it can require context recomputation and must pass the prefill gate again.

The gateway also applies a 32,768-token aggregate context guard and an eight-sequence limit. These are admission heuristics; vLLM controls actual KV allocation. The cost thresholds are not hard latency guarantees. In particular, the frontend timing issue in Section 4 limits what the online cost profile actually measures.

### StageAwareReuse: learn within a single user turn

StageAwareReuse adds feedback after intermediate candidate verifications, so it can adapt even on single-turn traces. It maintains EMAs of accepted length and accepted fraction, with weight 0.4 and initial values 12 tokens and 0.5 respectively.

The new-token budget is `clamp(round(accepted_length_EMA), 4, 20)`. Candidate priority is:

```text
acceptance_fraction_EMA × min(20, accepted_length_EMA)
    + waiting_age_ms / 1000
```

The age term raises the priority of waiting candidates. The controller does not consult the future transcript, true utterance-end time, or direct-reference answer. Intermediate acceptance is feedback for scheduling; it is not credited again as final accepted work.

This variant changes both budget sizing and ranking. The current comparison does not isolate their individual effects. The flags `--stage_no_adaptive_budget` and `--stage_no_reuse_ranking` support the missing ablations. `reuse_only` also exists but was not included in this GPU array.

## 3. Experimental setup

| Setting | Recorded configuration |
| --- | --- |
| GPU | One Quadro RTX 6000 per task; 23,040 MiB reported memory; compute capability 7.5 |
| Cluster allocation | PACE `ice-gpu`, account `ece`, QoS `coe-ice` |
| Node | `atl1-1-01-005-5-0` for all three tasks |
| Model | `Qwen/Qwen2.5-7B-Instruct`, float16 |
| Model/tokenizer revision | `a09a35458c702b33eeacc393d103063234e8bc28` |
| Runtime | Python 3.12.5; vLLM 0.34.0; PyTorch 2.14.0; driver 580.178.04 |
| Generation | Greedy, temperature 0, no repetition/frequency/presence penalties; maximum 2,048 output tokens |
| Engine limits | Maximum context 4,096 tokens; eight sequences; chunked prefill enabled; batching token budget 512 |
| Batch invariance | Disabled: `VLLM_BATCH_INVARIANT=0` |
| Workload | Same 100 LMSYS source records in every condition; one turn per conversation |
| Synthetic input | 600 characters/minute; word-boundary prefixes sampled at 250 ms intervals |
| Offered arrival rates | Light: 0.25; intermediate: 1.6; heavy: 4.2 target turns/s |
| Randomization | Poisson conversation starts and shuffled record order; arrival seed 1 only |
| Evaluation grid | Five policies × three loads × 100 responses = 1,500 responses |

The adapter preserves the original records, including duplicate prompts and final whitespace, and uses PredGen's system instruction permitting best guesses on incomplete input. There are 96 distinct exact prompt strings among the 100 records. Repeating the corpus across conditions does not produce 1,500 independent examples.

All policies within a load receive the same seeded offered schedule. The load names are configured rates, not measured fractions of GPU capacity. This is a finite replay, not a steady-state capacity test or a held-out quality evaluation.

The engine is warmed before collection, caches reset before each policy, and no benchmark records are excluded as warmup (`warmup_turns=0`). Direct-reference checks run after all timed policies, outside their replay intervals. Source/configuration hashes are retained in each manifest. The benchmark JSONL SHA-256 is `67a6042ff28f54b44429bcfcd4e1b87d302b2ea130cb0e52ab1e44a69c0c6e97`.

### Execution and GPU allocation

| Array task | Load | Timed conditions completed | Slurm elapsed | Final state |
| --- | --- | ---: | ---: | --- |
| `7463932_0` | Light | 5/5 | 01:08:13 | FAILED, exit `1:0` |
| `7463932_1` | Intermediate | 5/5 | 00:40:49 | FAILED, exit `1:0` |
| `7463932_2` | Heavy | 5/5 | 00:38:26 | FAILED, exit `1:0` |

The jobs failed because the runner correctly returned nonzero after output validation, not because the timed benchmark was incomplete or the allocation expired. All 1,500 responses were collected. Each task had a 90-minute limit; the array ran serially with one GPU at a time.

Total allocated GPU time was **2 hours 27 minutes 28 seconds, or 2.458 GPU-hours**, including initialization and reference checks. This sums the three top-level allocations once; `.batch` and `.extern` are not additional allocations. See [Slurm accounting](results/pace_ice/stage_rtx6000_collection_7463932/slurm_accounting.psv).

## 4. What the measurements mean

**TTFS is a text-segment latency proxy.** It measures final transcript arrival to the first `.`, `?`, or `!` after at least four tokens, excluding selected abbreviations. It falls back to 24 tokens or response completion. It is not always a complete sentence, first-token latency, or first-audio latency. A p95 of 54 seconds means the recorded 95th-percentile delay to that segment was about 54 seconds.

**The clock is a discrete-event replay clock.** It advances using measured engine-call durations, with a minimum 0.1 ms advance, and skips idle gaps to the next arrival. Controller, formatting, tokenization, and logging work outside those calls is excluded. Real replay duration and virtual response latency therefore measure different things.

**A frontend call is not a controlled GPU scheduler step.** Inspection of the installed vLLM 0.34.0 source on PACE found:

- `vllm/v1/engine/llm_engine.py:319`: `LLMEngine.step()` obtains output through `engine_core.get_output()`.
- `vllm/v1/engine/core_client.py:1060`: the multiprocessing client's `get_output()` reads an output queue.
- `vllm/v1/engine/core.py:1794`: the EngineCore process independently loops over input handling and engine execution.

The saved logs show a separate EngineCore process. Our [adapter](src/engine/vllm_engine.py) times the frontend `step()` call and feeds that elapsed time into the replay and cost estimator. GPU work can progress between frontend calls or be buffered before they are read. Consequently, summing frontend call durations does not establish the GPU execution timeline, and the controller's batch-size observations do not establish per-kernel decode costs. The source comments and manifests describing “one native tick” express the adapter's intent; they do not demonstrate that synchronization. This needs correction or instrumentation before claiming precise stage scheduling or wall-clock latency bounds.

**GPU busy percentage is sampled device activity.** One-second NVML samples are filtered to each policy's real replay interval, excluding initialization and references. Their mean is neither SM occupancy nor useful-work efficiency. Idle listening gaps are skipped by the replay, so near-100% activity during its compressed execution does not establish near-100% utilization in a service paced to real user speech. NVML memory activity likewise is not a percentage of peak memory bandwidth.

The configured 190 ms SLO was not calibrated to this setup. All intermediate/heavy conditions have zero attainment. A `timeout_count` means TTFS exceeded 2,500 ms; it does not mean the request was canceled or the Slurm job timed out.

## 5. Correctness results: why these runs remain diagnostic

The runner compares full output token sequences with direct greedy reference generation and compares each speculative policy with its paired NoDraft response. These are separate checks with different denominators.

| Load | Reference mismatches / 500 responses | Paired mismatches / 400 comparisons | First-segment reference mismatches | First-segment paired mismatches |
| --- | ---: | ---: | ---: | ---: |
| Light | 92 | 48 | 0/500 | 0/400 |
| Intermediate | 77 | 61 | 0/500 | 0/400 |
| Heavy | 72 | 53 | 3/500 | 4/400 |
| **Total** | **241/1,500 (16.07%)** | **162/1,200 (13.50%)** | **3/1,500** | **4/1,200** |

Full-reference mismatches by policy, out of 100 responses per cell:

| Policy | Light | Intermediate | Heavy |
| --- | ---: | ---: | ---: |
| NoDraft | 18 | 15 | 18 |
| FixedInterval | 21 | 16 | 11 |
| IdleReuse | 19 | 17 | 13 |
| StageAware | 16 | 14 | 13 |
| StageAwareReuse | 18 | 15 | 17 |

The audit found no token-accounting, warmup-identity, or missing-pair errors. That is useful bookkeeping evidence, but it does not resolve output divergence. The first-segment check uses the harness's tokenizer-based proxy, not a semantic judgment. Under heavy load, reference-segment differences occur for NoDraft and IdleReuse on `benchmark_lmsys_072#s1`, and StageAware on `benchmark_lmsys_067#s54`.

NoDraft itself mismatches on **51/300** responses. The discrepancy is therefore broader than accepting speculative prefixes. Different batch shapes, prefix-cache paths, or verification versus generation execution paths under float16 are plausible contributors; this experiment does not isolate the cause. Greedy settings alone did not produce identical outputs across these paths.

These mismatch rates are **not answer-error or semantic-quality rates**. Conversely, matching the initial segment does not restore full-output equivalence: different response tails alter GPU service demand and can affect other users' queueing. For example, light-load foreground output volumes range from 28,930 tokens for FixedInterval to 29,711 for StageAwareReuse, versus 29,644 for NoDraft.

## 6. Recorded latency results

**Diagnostic only: failed full-output equivalence, frontend replay timing, one arrival seed.** Values below are TTFS proxy **p50 / p95 in seconds**, rounded to three decimals. Percentage comparisons use the original millisecond summaries before rounding.

| Policy | Light | Intermediate | Heavy |
| --- | ---: | ---: | ---: |
| NoDraft | 0.732 / 0.955 | 17.885 / 54.276 | 34.177 / 74.282 |
| FixedInterval | 0.566 / 1.195 | 18.910 / 52.908 | 34.487 / 68.937 |
| IdleReuse | 0.716 / 0.990 | 19.288 / 58.264 | 34.208 / 69.668 |
| StageAware | 0.692 / 0.932 | 16.701 / 49.546 | 33.794 / 70.494 |
| StageAwareReuse | 0.694 / 0.934 | 16.402 / 52.526 | 33.774 / 67.134 |

At **light load**, FixedInterval has the lowest recorded median, 22.7% below NoDraft, but its p95 is 25.2% higher. This illustrates why improving the typical request is insufficient for a shared service. StageAware's median and p95 are 5.5% and 2.4% lower than NoDraft; adding reuse changes these little.

At **intermediate load**, StageAware has the lowest recorded p95: 49.546 seconds, 8.7% below NoDraft. StageAwareReuse has the lowest median but a worse p95 than StageAware. IdleReuse is worse than NoDraft at both percentiles. Restricting speculation to idle periods is therefore not automatically a latency win in this recorded configuration.

At **heavy load**, StageAwareReuse has the lowest recorded median and p95. Relative to NoDraft, its median is 1.2% lower and p95 is 9.6% lower. StageAware's p95 is 5.1% lower than NoDraft. However, very little final speculative work is accepted at this load, so these differences cannot be confidently attributed to successful reuse.

Across loads, StageAware has a lower recorded p95 than NoDraft in all three conditions. Reuse has mixed incremental effects: p95 is slightly worse than StageAware at light load, worse at intermediate load, and better at heavy load. There are no independent arrival-seed repetitions or uncertainty estimates to establish whether these differences persist.

### Queueing accounts for most of the recorded delay at higher loads

The following values are **mean foreground admission queue wait / mean TTFS, in seconds**. Queue wait stops at gateway admission; it does not include every internal vLLM wait.

| Policy | Light | Intermediate | Heavy |
| --- | ---: | ---: | ---: |
| NoDraft | 0.013 / 0.668 | 19.138 / 19.837 | 32.048 / 32.750 |
| FixedInterval | 0.028 / 0.640 | 18.993 / 19.714 | 30.693 / 31.422 |
| IdleReuse | 0.017 / 0.673 | 20.747 / 21.470 | 30.850 / 31.554 |
| StageAware | 0.017 / 0.632 | 17.249 / 17.944 | 30.682 / 31.365 |
| StageAwareReuse | 0.014 / 0.633 | 17.946 / 18.630 | 29.702 / 30.375 |

At intermediate and heavy load, the NoDraft ratio of mean queue wait to mean TTFS is approximately 96.5% and 97.9%. These ratios indicate that admission queueing dominates this replay's reported delay. They are not per-request percentages or calibrated capacity measurements. Tens of seconds of response delay also make these conditions unsuitable as evidence of a responsive voice service.

## 7. Speculative work and final reuse

Each cell reports **total observed draft tokens / final accepted tokens (accepted ÷ drafted)** over 100 requests. The denominator includes drafting across intermediate updates; accepted tokens count the candidate prefix actually reused at final verification. Drafted minus accepted is the recorded canceled/wasted-token count, and the audit confirms that identity. It does not count every internal GPU operation.

| Policy | Light | Intermediate | Heavy |
| --- | ---: | ---: | ---: |
| FixedInterval | 23,287 / 712 (3.06%) | 6,413 / 74 (1.15%) | 4,517 / 47 (1.04%) |
| IdleReuse | 3,595 / 91 (2.53%) | 2,368 / 15 (0.63%) | 2,189 / 11 (0.50%) |
| StageAware | 2,886 / 112 (3.88%) | 200 / 14 (7.00%) | 91 / 2 (2.20%) |
| StageAwareReuse | 1,834 / 109 (5.94%) | 210 / 6 (2.86%) | 81 / 15 (18.52%) |

NoDraft has zero speculative tokens. FixedInterval performs much more speculative generation than either stage-aware variant, with most observed tokens ultimately unused.

At light load, adding reuse to StageAware reduces observed drafting by **36.5%**, while final accepted tokens change from 112 to 109. That is a useful candidate effect to test under a corrected timing/equivalence setup. At intermediate load, reuse instead increases drafting slightly, from 200 to 210, while accepted tokens fall from 14 to 6. At heavy load, its 18.52% fraction represents only **15 accepted tokens across 100 requests**; the small denominator makes the percentage easy to overinterpret.

The 256-token speculative-context cap and idle-prefill rule also suppress work as contexts grow or foreground remains busy. StageAware versus IdleReuse is not an isolated test of stage awareness: their background caps, draft budgets, and admission rules differ.

## 8. GPU activity and replay duration

Each cell reports **mean sampled GPU busy percentage / actual policy replay minutes**. Replay duration excludes initialization and post-run reference validation. GPU means use available one-second NVML samples within the saved wall-clock intervals; timestamp strings are interpreted as `America/New_York` to align with offset-aware manifest intervals.

| Policy | Light | Intermediate | Heavy |
| --- | ---: | ---: | ---: |
| NoDraft | 99.90% / 7.49 | 99.94% / 3.13 | 99.99% / 3.15 |
| FixedInterval | 98.39% / 10.91 | 98.64% / 5.47 | 99.11% / 4.83 |
| IdleReuse | 97.74% / 9.68 | 97.27% / 4.91 | 97.02% / 4.35 |
| StageAware | 99.35% / 8.93 | 99.23% / 3.54 | 98.48% / 3.24 |
| StageAwareReuse | 99.24% / 8.72 | 99.46% / 3.27 | 99.79% / 3.05 |

These data do not demonstrate improved GPU utilization: NoDraft already has near-100% sampled activity. The stage-aware variants complete the compressed replay sooner than FixedInterval, but extra activity can be wasted drafting, and output lengths differ. At light load they still take longer than NoDraft in actual replay wall time. A useful efficiency claim needs equivalent outputs, actual workload pacing, and useful-response throughput or GPU work per completed response.

The GPU samples are repeated observations within one run, not independent experiment repetitions. They cannot substitute for arrival-seed repetitions when estimating uncertainty.

## 9. Relationship to Abhishek's PredGen results

The [original result note](https://github.com/lelouch0204/conv-ai-project/blob/abhishek-branch/PredGen/result_og.md) motivates early drafting. The new array matches the **GPU type, model family, float16 precision, and `ice-gpu` / `ece` / `coe-ice` allocation**. It ran on a different node: Abhishek's interrupt job `7424151` used `atl1-1-01-005-7-0`.

However, the standalone PredGen benchmark processes requests sequentially, whereas this experiment offers overlapping users. Its initial draft timing, extension budgets, update handling, batching configuration, and sentence metric also differ. Our model revision is pinned; a model name alone does not establish identical weight provenance in the older run. Our final-reuse fraction counts all observed draft tokens, so it must not be compared directly with a fraction using only the final candidate as denominator.

Consequently, the current latency table is a comparison among policies in the common multi-user harness. It is not a direct reproduction of PredGen's single-user speedup, nor evidence that these policies outperform that implementation.

A previous bounded H100 smoke job (`7463302`) passed checks for 20 responses with a 128-token cap. That establishes only that small sampled configuration; it does not validate these RTX full-length runs or justify pooling results across the two GPU types.

## 10. What to implement and run next

The next milestone is to establish trustworthy timing and output equivalence before expanding the full benchmark.

| Priority | Work | Why it is needed | Completion criterion |
| --- | --- | --- | --- |
| 1 | Make small reproducers for recorded NoDraft and speculative mismatches; vary batch shape, prefix caching, and scoring/continuation path one factor at a time. | The failure is broader than the new controller, and differing tails change queueing work. | Saved reproducer and identified divergence path; a selected configuration passes full-token reference and paired checks on the development cases. |
| 2 | Correct/instrument the frontend-versus-worker timing model. Use worker/request timestamps and a wall-clock-paced replay, or an explicitly synchronized execution path. | Output-queue wait times cannot establish GPU step cost or align admission with actual execution. | Trace showing actual admission, prefill, decode, cancellation, and output times; elapsed measurements reconciled with the worker and wall clock. |
| 3 | Select and document a reproducible numerical configuration. Test precision/cache/backend changes on a small set before allocating full runs. | Temperature zero did not establish invariant greedy outputs here. | Full checks pass on the sampled configuration; hardware/precision changes are reported as separate experiments. |
| 4 | Calibrate NoDraft capacity and a realistic response SLO on the selected configuration. | Fixed rate labels and a 190 ms target do not identify useful operating points. | Stable low, near-capacity, and overloaded regimes identified from queueing and completion measurements. |
| 5 | Run stage-gate, adaptive-budget-only, ranking-only, and combined ablations with matched limits where possible. | Current variants change several mechanisms together. | Differences can be assigned to a specific component rather than unequal budgets or caps. |
| 6 | Repeat with at least three arrival seeds and report paired effects with uncertainty. Group duplicate source prompts when resampling. | One schedule cannot establish a reliable small percentage improvement. | Per-seed results and uncertainty estimates, using independent runs/groups rather than GPU telemetry samples. |
| 7 | Add actual multi-turn correction/entity tasks and interactive quality evaluation. | Single-turn prefix replay cannot answer the complete-conversation research question. | Task completion, correction handling, and latency reported on documented dialogue data. |

For the 7B model, float32 weights alone exceed the RTX allocation's reported memory, so switching precision is not a drop-in RTX fix. A higher-memory GPU or a smaller model would define a new configuration. Passing finite tests there would still be sampled evidence, not a universal proof of numerical invariance. Do not bypass the full-output gate or silently replace it with first-segment matching.

## 11. Reproduction and evidence

On the prepared PACE checkout, the existing submission entry point is:

```bash
cd ~/scratch/conv-ai-stage-aware-20261201
GPU_PARTITION=ice-gpu GPU_TYPE=rtx_6000 GPU_WALLTIME=01:30:00 \
  SEEDS=1 bash scripts/submit_stage_lmsys.sh full
```

This submits new jobs and consumes GPU time; it reproduces the current diagnostic configuration, not a corrected experiment. Use small reproducers first. The scripts preserve failed validation artifacts rather than labeling them successful. Configuration and environment handling are in [submit_stage_lmsys.sh](scripts/submit_stage_lmsys.sh) and [run_stage_lmsys.sbatch](scripts/run_stage_lmsys.sbatch).

The local evidence is:

- [Consolidated findings](results/pace_ice/stage_rtx6000_collection_7463932/findings.json): completion state, validation counts, first-segment checks, and GPU-hours.
- [Report metrics](results/pace_ice/stage_rtx6000_collection_7463932/report_metrics.json): source summary rows, replay intervals, and interval-filtered NVML means used in the tables.
- [Light-load artifacts](results/pace_ice/stage_rtx6000_light_7463932_0/task-0-light-seed1/metrics): manifest, per-turn outputs, timeline, summaries, and validation.
- [Intermediate-load artifacts](results/pace_ice/stage_rtx6000_intermediate_7463932_1/task-1-intermediate-seed1/metrics): corresponding evidence for task 1.
- [Heavy-load artifacts](results/pace_ice/stage_rtx6000_heavy_7463932_2/task-2-heavy-seed1/metrics): corresponding evidence for task 2.
- [Collected logs and accounting](results/pace_ice/stage_rtx6000_collection_7463932): execution records for interpreting the failed job states.

For the milestone, the supported contribution is the implementation of stage-separated admission and within-turn reuse feedback, plus a complete diagnostic GPU sweep exposing output-equivalence and timing limitations. The recorded latency trends motivate further experiments. They do not yet establish a validated latency or useful-GPU-efficiency improvement.
