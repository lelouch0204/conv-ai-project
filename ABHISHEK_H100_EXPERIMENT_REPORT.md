# PredGen multi-user policies: H100 experiment report

**Runs:** `7493489`, `7493490`, `7493491`, `7493492`, December 2, 2026.  
**Implementation:** Abhishek's `abhishek-branch`, [commit `0cf611e`](https://github.com/lelouch0204/conv-ai-project/commit/0cf611e308da9adbda01049daa91a4e623ed2ddb).  
**Scope:** Four scheduling arms at four arrival rates on H100 GPUs, using the standalone PredGen multi-user replay. These are separate experiments from the earlier StageAware RTX 6000 sweep.

## 1. Main findings

All four jobs completed successfully, collecting **1,536 responses** across 16 conditions. Drafting lowers the recorded mean time to first sentence (TTFS), but the benefit is uneven across requests. The load-gated policy does not consistently improve on the priority policy, and the median paired request is slightly slower in several conditions.

The results do **not** establish full-output equivalence: **121 of 1,152 speculative-versus-wait comparisons differ in their full token sequences**. Three comparisons also differ in their first sentence, all at the lowest offered rate. The runner reports these differences but does not fail the job on them. Slurm `COMPLETED` therefore establishes execution completion, not a passed strict correctness gate.

The strongest practical observation is that selective drafting deserves further study. The offline oracle drafts on only 37 of 96 prompts, retains about 88% of the final accepted tokens of the other drafting arms, and generates roughly half as many draft tokens. Its decisions use prior outcomes on this corpus, so its performance is a diagnostic reference, not a deployable or held-out result.

## 2. Setup, workload, and execution

| Setting | Configuration |
| --- | --- |
| GPU | One NVIDIA H100 80GB HBM3 per job; four separate allocations |
| Cluster | PACE `coe-gpu`; account `ece`; QoS `coe-ice` |
| CPU/memory | Eight CPUs and 32 GiB host-memory request per job |
| Model | Qwen2.5-7B-Instruct, float16 |
| Model provenance | Local snapshot pinned to `a09a35458c702b33eeacc393d103063234e8bc28` |
| Runtime | vLLM 0.34.0; PyTorch 2.14.0+cu130; CUDA 13.0 |
| Engine | Priority scheduling; prefix caching; context limit 4,096; chunked prefill enabled |
| Native token budget | Runtime-selected `max_num_batched_tokens=16384`, as recorded in startup logs |
| Output limit | 256 tokens per response |
| Input simulation | 600 characters/minute; initial drafting after up to five seconds; 30-token initial draft and 10-token extensions |
| Offered load | Poisson starts at 1, 4, 8, and 16 conversations/minute; three grouped requests per conversation |
| Randomization | Arrival/gating seed 0 only; identical offered schedule across arms within each rate |
| Prompt selection | 96 of the shipped 100 LMSYS records; requests with synthetic input duration above 60 seconds are filtered out |

Three requests are grouped into each of 32 scheduled conversations, but the replay supplies the system instruction and current prompt rather than accumulating prior user/assistant history. This tests concurrent grouped requests, not history-dependent multi-turn dialogue quality. The nominal rates correspond to **0.05, 0.20, 0.40, and 0.80 offered turns/s**; these are different units and operating points from the main gateway's load labels.

The 96 retained records contain 92 distinct exact prompt strings. Duplicate records are preserved rather than silently deduplicated.

Each arm receives a fresh prefix cache. The runner warms the basic modes and calibrates the load gate before timed collection. `VLLM_BATCH_INVARIANT=0` is recorded in the deployment script. The model is pinned through its snapshot path even though the runner's separate `revision` argument is null.

| Job | Conversations/min | Node | Elapsed | Exit |
| --- | ---: | --- | ---: | --- |
| `7493489` | 1 | `atl1-1-03-011-28-0` | 00:28:42 | `0:0` |
| `7493490` | 4 | `atl1-1-03-010-10-0` | 00:24:14 | `0:0` |
| `7493491` | 8 | `atl1-1-03-010-25-0` | 00:20:33 | `0:0` |
| `7493492` | 16 | `atl1-1-03-011-3-0` | 00:17:07 | `0:0` |

All four started at 19:18:52 Eastern and ran concurrently. The sweep finished in **28 minutes 42 seconds of elapsed wall time** and used **1.510 allocated GPU-hours** in total, including startup and warmup. This sums the four top-level allocations once; `.batch` and `.extern` are not extra GPUs. All CUDA preflight checks passed. Before submission, all 14 multi-user CPU regression tests passed.

## 3. What each policy does

| Arm | Implemented behavior |
| --- | --- |
| `wait` | Do no drafting during input. Generate after the final prompt arrives. |
| `priochange` | Use interruptible drafting; verify the candidate only when the transcript changes. Continue extending an unfinished candidate on an unchanged transcript without repeating verification. Submit final requests at priority 0 and drafts at lower priority 1. |
| `changegated0.25` | Use the same transcript-change rule, plus a recent-step-time gate. When the gate reports busy, accept drafting with probability 0.25 per new partial; when not busy, permit it. |
| `oracle` | Use transcript-change drafting only on prompts marked beneficial by previous single-user measurements; otherwise wait. |

The `changegated0.25` arm **does not assign lower priority to drafts**: the `prio` prefix enables that behavior, and this arm lacks it. All arms use an engine configured for priority scheduling, but their request priorities differ. Consequently, `priochange` versus `changegated0.25` changes both priority assignment and gating; it is not an isolated gate ablation. The parser already supports `priochangegated0.25` for a cleaner follow-up.

The gate uses the mean frontend `engine.step()` duration over the previous 0.5 seconds of replay time. Its entry threshold is 1.19 times the measured one-user step time, and its exit threshold is 1.08 times that value. Across jobs, calibration gives approximately **5.75–5.87 ms** one-user step time, **6.85–6.99 ms** entry thresholds, and **6.21–6.34 ms** exit thresholds. The 0.25 probability applies only while the gate is busy; it does not mean drafting is enabled for only 25% of all requests.

The oracle labels come from the prior single-user RTX 6000 wait-versus-interrupt run. A prompt is labeled beneficial when its average recorded TTFS saving exceeds 20 ms; duplicate prompts share a label. These are prior outcome labels from the same corpus, not readiness predictions from the currently observed partial transcript. This fixed selector is not a guaranteed mathematical upper bound on H100 performance.

## 4. Latency measurements and results

TTFS runs from synthetic input completion to the first detected sentence-ending punctuation in the answer. This standalone replay accepts punctuation after at least one token, excludes selected abbreviations, and has **no 24-token fallback**. It measures text availability, not synthesized audio latency.

Seven of 96 responses in every arm have no detected sentence end, leaving 89 observations for the raw TTFS distribution. In the wait arm, these are short outputs of 1–58 tokens, so they should not be described as requests that necessarily hit the 256-token cap. Missing punctuation is a metric limitation, not automatically an answer failure. Completion latency covers all 96 responses separately.

The independent audit constructs a **common cohort whose first-sentence token sequence matches across all four arms**: 88 requests at rate 1 and 89 at the other rates. The table gives **mean / p95 TTFS in milliseconds** on that cohort. This controls the measured sentence content, but full-response equality still fails at every rate.

| Conversations/min | `wait` | `priochange` | `changegated0.25` | `oracle` |
| --- | ---: | ---: | ---: | ---: |
| 1 | 115.76 / 257.55 | 87.36 / 227.23 | 94.20 / 249.99 | 83.15 / 226.87 |
| 4 | 116.81 / 257.33 | 94.82 / 257.13 | 91.36 / 240.44 | 88.64 / 226.70 |
| 8 | 118.07 / 256.86 | 97.78 / 251.21 | 101.48 / 278.60 | 88.88 / 227.05 |
| 16 | 120.66 / 264.14 | 98.60 / 262.81 | 98.22 / 261.54 | 95.22 / 260.32 |

Relative to wait on the common cohort, `priochange` has mean TTFS reductions of **24.53%, 18.82%, 17.18%, and 18.28%** at rates 1/4/8/16. The corresponding reductions for `changegated0.25` are **18.63%, 21.79%, 14.05%, and 18.59%**. At rate 8 the gate improves the mean but worsens p95 from 256.86 to 278.60 ms. These are single-run observations with the output and timing qualifications described here.

The wait mean stays around 116–121 ms across the offered range. The sweep therefore does not demonstrate foreground saturation of this H100 configuration. A larger arrival-rate sweep would be needed to establish capacity or a queueing threshold. Percentages use unrounded values; percentiles use the replay's nearest-index convention, `round(q * (n - 1))`.

### Paired first-sentence comparisons

For each policy, exclude requests lacking TTFS in either arm and requests whose first-sentence token sequences differ. Positive savings mean the policy is faster than wait. Wins/ties/losses use a ±5 ms tie interval. There are 88 eligible pairs per policy at rate 1 and 89 at the other rates.

| Rate | Arm | Mean saved, ms | Median paired saving, ms | Wins / ties / losses |
| --- | --- | ---: | ---: | ---: |
| 1 | `priochange` | 28.40 | 0.59 | 34 / 29 / 25 |
| 1 | `changegated0.25` | 21.56 | 1.38 | 35 / 27 / 26 |
| 1 | `oracle` | 32.61 | 3.23 | 37 / 46 / 5 |
| 4 | `priochange` | 21.99 | −1.83 | 30 / 25 / 34 |
| 4 | `changegated0.25` | 25.45 | −0.55 | 31 / 25 / 33 |
| 4 | `oracle` | 28.17 | 1.89 | 34 / 39 / 16 |
| 8 | `priochange` | 20.29 | −6.55 | 30 / 13 / 46 |
| 8 | `changegated0.25` | 16.59 | −4.62 | 29 / 16 / 44 |
| 8 | `oracle` | 29.19 | 1.58 | 33 / 28 / 28 |
| 16 | `priochange` | 22.06 | −4.63 | 29 / 17 / 43 |
| 16 | `changegated0.25` | 22.43 | −2.88 | 29 / 19 / 41 |
| 16 | `oracle` | 25.44 | −0.46 | 29 / 29 / 31 |

This is the central distributional finding: **large savings for a subset of turns outweigh small regressions for many others**. At rate 8, for example, `priochange` saves 20.29 ms on average, but 46 of 89 eligible turns lose by more than 5 ms and the median paired saving is −6.55 ms. A lower median latency distribution is not the same statistic as a positive median paired saving.

### Tail behavior and complete responses

Raw p99 TTFS values, in milliseconds, use the replay's nearest-index percentile convention. Each distribution contains only 89 observations, so p99 is determined by a very small number of cases.

| Rate | `wait` | `priochange` | `changegated0.25` | `oracle` |
| --- | ---: | ---: | ---: | ---: |
| 1 | 290.31 | 287.47 | 298.07 | 276.52 |
| 4 | 286.56 | 299.86 | 279.75 | 273.84 |
| 8 | 291.13 | 305.00 | 464.38 | 276.68 |
| 16 | 302.19 | 301.21 | 300.48 | 286.51 |

The gated arm's p99 at rate 8 is substantially worse than wait despite its lower mean. The step ledger contains six ticks above 150 ms in this condition, with a maximum tick around 589 ms. It also contains six such ticks at rate 1, with a maximum around 664 ms. This is an association with tail variability; it does not identify the cause of each response's delay.

Mean time to **complete the response**, covering all 96 requests, is:

| Rate | `wait` | `priochange` | `changegated0.25` | `oracle` |
| --- | ---: | ---: | ---: | ---: |
| 1 | 834.63 | 780.85 | 782.31 | 774.19 |
| 4 | 823.57 | 786.43 | 780.66 | 775.84 |
| 8 | 838.15 | 813.05 | 800.33 | 785.27 |
| 16 | 840.72 | 824.43 | 823.15 | 818.32 |

These completion measurements also have unequal-output caveats; response tails are not held identical across policies.

## 5. Correctness and coverage

Each cell below gives **full-response mismatches / first-sentence mismatches** against the paired wait output, out of 96 total requests. First-sentence mismatches require both outputs to have a detected sentence; the seven missing-sentence cases are tracked separately.

| Rate | `priochange` | `changegated0.25` | `oracle` |
| --- | ---: | ---: | ---: |
| 1 | 12 / 1 | 13 / 1 | 5 / 1 |
| 4 | 13 / 0 | 10 / 0 | 7 / 0 |
| 8 | 10 / 0 | 11 / 0 | 7 / 0 |
| 16 | 12 / 0 | 12 / 0 | 9 / 0 |

Across the sweep, there are **121/1,152 full-response mismatches (10.50%)**, three first-sentence mismatches, and **1,065 eligible matched-sentence pairs**. Missing sentence ends occur in 112/1,536 response records because the same seven requests recur across all 16 conditions.

All three first-sentence mismatches concern `c24-p72` at rate 1. The wait output's detected segment ends at a numbered-list marker (`1.`), while the drafting arms produce a different introductory sentence. This illustrates both a token-sequence difference and the punctuation metric's sensitivity to formatting. It does not establish that the difference is harmless.

The reference here is the same job's wait output. There is **no additional independent direct-greedy reference run** establishing that wait itself is invariant or canonical. Float16 batch/path differences are a plausible contributor, but the observed mismatches have not been isolated to numerical rounding or proven harmless. They are not semantic answer-error rates.

Even when the first sentence matches, differing tails can change shared service demand and affect other requests. Therefore the mean latency reductions should be reported as matched-first-sentence replay observations, not a demonstrated preservation of the project's full greedy-output contract.

## 6. Draft work and selectivity

Cells report **all observed draft tokens / tokens accepted at final verification**. They count generated tokens across intermediate updates, not just the final candidate and not all verification/prefill GPU work.

| Rate | `priochange` | `changegated0.25` | `oracle` |
| --- | ---: | ---: | ---: |
| 1 | 61,828 / 834 | 60,156 / 834 | 28,569 / 733 |
| 4 | 60,254 / 834 | 58,799 / 834 | 28,403 / 733 |
| 8 | 58,415 / 834 | 57,801 / 834 | 27,945 / 733 |
| 16 | 56,584 / 834 | 56,257 / 834 | 26,810 / 733 |

The gate reduces observed draft generation relative to `priochange` by approximately 2.7%, 2.4%, 1.1%, and 0.6% at rates 1/4/8/16, while final accepted counts remain unchanged. This modest suppression is consistent with the gate being active for only a small fraction of frontend ticks. It does not establish lower total GPU work, since verification and prompt processing also consume compute.

The oracle reduces observed drafting by approximately 52–54% relative to `priochange`, while retaining **733/834 = 87.9%** of its final accepted tokens. Its 37 selected prompts suggest that useful speculative work is concentrated. However, fewer output mismatches in the oracle arm are not evidence of higher semantic quality; 59 of its requests simply use wait mode.

Denominators matter: for example, at rate 1, `priochange` accepts 834 of 5,570 final candidate tokens, about 15.0%, but only 834 of 61,828 cumulative generated draft tokens, about 1.35%. These answer different questions and should not be compared interchangeably with earlier acceptance percentages.

## 7. Timing, GPU activity, and experimental limits

This replay advances a virtual clock using the measured duration of the **whole frontend tick**, including scheduling and output routing, and fast-forwards idle gaps. That differs from the earlier StageAware harness's sum of engine-call durations. It is still a compressed replay rather than a service paced to wall-clock human speech.

The installed vLLM backend uses a separate EngineCore process. A frontend `engine.step()` reads worker output; the logged call duration and request classifications are not synchronized GPU-kernel measurements. In particular, a request marked “prefill” before its first returned token is an application observation, not proof of what kernels ran in that interval. Use the step ledger to investigate interference, not to claim measured prefill/decode kernel costs.

The `busy_fraction` field means **the fraction of frontend ticks for which the policy's load gate was busy**. It is not GPU utilization. In the gated arm this fraction falls from about 5.6% at rate 1 to 1.5% at rate 16, despite increasing offered load. Its relationship to actual GPU pressure therefore needs validation.

One-second NVML telemetry is retained for each job, covering model startup, warmup, calibration, and all four arms after CUDA preflight. The artifacts do not contain absolute wall-clock boundaries for each arm, so the report does not assign those samples to individual policies or claim a policy-specific GPU utilization improvement. Device busy percentage would not by itself establish useful-work efficiency.

| Rate | Available NVML samples | Whole-collection mean GPU busy | Mean power |
| --- | ---: | ---: | ---: |
| 1 | 1,630 | 72.52% | 404.63 W |
| 4 | 1,363 | 70.90% | 391.46 W |
| 8 | 1,141 | 71.19% | 378.62 W |
| 16 | 936 | 65.74% | 369.20 W |

These are unweighted means over available post-preflight samples, including startup and all arms. Changing replay duration changes the share of setup in each collection. The values are not evidence that a particular policy has better utilization, or that higher offered load reduces real service utilization. Samples within one job are not independent experiment repetitions.

Other limits are:

- **One seed per rate and one node per job:** no independent repetitions or confidence intervals. Rate effects also cross physical allocations.
- **A small repeated corpus:** the same source records recur across arms and rates, including duplicate prompt strings; 1,536 responses are not 1,536 independent tasks.
- **Fixed arm order:** wait runs first, followed by the other arms. Cache resets and warmup help, but do not remove all ordering or host-timing effects.
- **No plain interrupt or change-only arm in this sweep:** the contribution of transcript-change suppression versus priority is not isolated.
- **No interactive examiner:** grouped request completion does not establish task success, correction handling, or complete-conversation quality.
- **Accounting is not CPU profiling:** `CPUTimeRAW` equals allocated CPUs multiplied by elapsed time. It must not be treated as proof of CPU saturation; actual `TotalCPU` is recorded separately.

## 8. Conclusions and next experiments

The supported conclusion is that **these H100 replay runs show lower average post-input sentence latency with selective/priority drafting, but no uniform per-turn or tail-latency win**. `priochange` is a useful practical baseline. The current gated arm offers inconsistent incremental benefit, and this comparison changes priority as well as gating. The oracle supports developing a causal selector rather than drafting indiscriminately.

Before presenting these as validated improvements:

1. Reproduce the first-sentence and full-response differences with controlled batch/cache/verification settings. Restore the full-output gate required for equivalent-work comparisons; do not silently substitute sentence matching for it.
2. Run `wait`, plain `interrupt`, `onchange`, `priochange`, and `priochangegated0.25` with otherwise matched settings. This separates verification suppression, priority, and gating.
3. Repeat with at least three arrival seeds and varied arm order. Report paired savings, win/tie/loss counts, and uncertainty, accounting for grouped and duplicate prompts.
4. Validate gate inputs against worker timestamps and actual GPU activity. Add explicit absolute arm boundaries for per-policy telemetry analysis.
5. Evaluate an online selector using only observed partial transcripts and past reuse, with prompts held out from label construction. Keep the current oracle labeled as an offline reference.
6. Extend the load sweep until foreground queueing is measurable, then evaluate real multi-turn history and quality before making conversation-level claims.

## 9. Reproducibility and artifacts

The collection is under [results/pace_ice/abhishek_h100_20261202](results/pace_ice/abhishek_h100_20261202). It includes:

- [Deployment receipt](results/pace_ice/abhishek_h100_20261202/raw/pace_h100/deployment.json), exact model snapshot, source hashes, and submitted job specifications.
- [Raw responses and step ledgers](results/pace_ice/abhishek_h100_20261202/raw/PredGen), with four result JSONL files, four `.steps.jsonl` files, and Slurm logs.
- [Slurm accounting](results/pace_ice/abhishek_h100_20261202/raw/pace_h100/slurm_accounting.psv), CUDA preflight, and per-job telemetry under the corresponding `job-*` directories.
- [Detailed accounting](results/pace_ice/abhishek_h100_20261202/raw/pace_h100/slurm_detailed.psv), including start/end times and actual `TotalCPU` separately from allocated CPU-time.
- [Recomputed metrics](results/pace_ice/abhishek_h100_20261202/analysis.json) and [tokenizer-based sentence audit](results/pace_ice/abhishek_h100_20261202/sentence_audit.json). All saved latency summaries, paired counts, and raw step distributions were independently reproduced.
- [Independent analysis script](results/pace_ice/abhishek_h100_20261202/analyze_results.py), which checks offered schedules, record coverage, sentence tokens, latency summaries, paired counts, accepted-token accounting, and raw step statistics.

The original policy code and batch scripts remain unchanged in the isolated PACE checkout `~/scratch/conv-ai-abhishek-h100-20261202`. Deployment copies adapt environment paths and cluster settings and add CUDA preflight and telemetry; they do not change the scheduling policies.

To rerun the standard-library analysis locally using the saved sentence audit:

```bash
python3 results/pace_ice/abhishek_h100_20261202/analyze_results.py
```

To rebuild the sentence audit on PACE, pass `--root .`, an output path, and `--tokenizer` pointing to the pinned model snapshot. This loads only the tokenizer on CPU; it does not perform model inference or consume a GPU allocation.
