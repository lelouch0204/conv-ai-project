# Consolidated results: all runs so far, who ran them, and how reliable they are

As of 2026-12-02. Sources:
- **PredGen replay** (Abhishek): `PredGen/` on `abhishek-branch`. Details in [result_og.md](result_og.md) (single user) and [multi_user_runs.md](multi_user_runs.md) (multi-user).
- **Main-repo gateway** (Nandan, Vedant, Venkatesan): `origin/main`, `origin/results/stage-aware-rtx6000-7463932`, `origin/Venkatesan/validation`, `origin/fix/baseline-correctness-and-load-reuse`.

Every main-repo number below was recomputed from its `turns_*.jsonl` and matches the committed `summaries_*.json`. The summaries are internally consistent.

Reliability ratings:
- **A:** outputs validated, setup sound, usable as is.
- **B:** usable with stated caveats.
- **C:** indicative only.
- **X:** not usable for TTFS conclusions.

---

## 1. The two codebases measure different things; read this before comparing

| | PredGen replay (ours) | Main-repo gateway |
|---|---|---|
| Drafting algorithm | PredGen-Greedy: verify + extend, interrupt at end of speech | `fixed_interval` (PredGen-like) and new policies |
| Engine use | vLLM continuous batching: prefills and decodes from all users share each step | **Every prefill/verify aborts all active requests first** (`_abort_all_engine_requests`), so prefills run alone and active decodes are kicked out and re-added |
| Answer length | 256 tokens (2048 single user) | **48 tokens** (2048 in Vedant's stage-aware runs) |
| TTFS | first sentence end in the real answer | first `.?!` after ≥ 4 tokens, **fallback at 24 tokens** |
| Timing | virtual clock = measured wall time per tick, including our scheduling | sum of engine call durations; controller overhead excluded |
| Batch cap | none (vLLM decides) | `max_batch_size = 8` |
| Load unit | conversations/min, 3 turns each | turns/s (`rps`), single-turn LMSYS conversations |
| Precision | fp16 (RTX 6000, L40S, H100) | bf16 + `VLLM_BATCH_INVARIANT=1` (H100/L40S), fp16 (RTX), fp32 (some checks) |
| Correctness check | wait vs drafting, first sentence and full response | paired vs `no_draft` + greedy reference, full 48 tokens |

**Load equivalence** (turns per second):

| ours | turns/s | main repo |
|---|---|---|
| 2 conv/min | 0.10 | – |
| 4 conv/min | 0.20 | light 1×: 0.25 |
| 8 conv/min | 0.40 | light 2×: 0.50 |
| – | – | intermediate 1×: 1.6; 2×: 3.2 |
| – | – | heavy 1×: 4.2; 2×: 8.4 |

So **our whole load range sits at or below the main repo's "light" level.** Their intermediate and heavy are 4–20× our heaviest. Because their turns are single-turn and short at 48 tokens, finals rarely pile up even at "heavy". The stress is mostly drafting overlap: H100 `no_draft` TTFS only rises from 329 to 455 ms between light and heavy.

**Why the abort matters:** in the main repo, a drafting write is far more expensive than in real vLLM serving. It stalls every active decode and forces a re-add. Their results measure "how to avoid that abort penalty" as much as "how to schedule drafts". It explains why their PredGen-like `fixed_interval` loses so badly (+28% to +182%), while faithful PredGen in our replay still gains 4–8% at comparable loads.

---

## 2. Our results (PredGen replay)

### Single user, RTX 6000, fp16, LMSYS 100 prompts
| run | result | rating |
|---|---|---|
| wait vs draft (`lmsys-full-20261130-021812`) | 571 → 523 ms mean (−8.5%) | **A** (fp16 late forks only; first sentence always matches) |
| wait vs interrupt (job 7424151) | 561 → 430 mean (−23.4%), median −32.7%, p90 −13.3% | **A** |

### Multi-user, RTX 6000, fp16
| run (job) | setup | headline | rating |
|---|---|---|---|
| A + B (7470019) | A waits; K = 1/2/4/8 B users check or check_write | +38 → +274 ms to A (check), +41 → +224 (check_write) | **B**: CPU-related stalls inflate the tail; run-to-run variation ±30 ms |
| Poisson 2/4/8 (7470188) | wait vs faithful PredGen | −4.5% / −8.3% / −0.8% mean; median turn loses (+12/+36/+52 ms) | **B**: stalls hide up to half the gain at 2/min |
| Poisson 2/8 + steps (7475617) | same + step log | waiting turns hit by others' prefill keep only −17 / −20 ms; unhit turns keep −108 to −175 | **B** (correlational; prefill steps overcounted) |
| Prefix-cache probe (7476316) | cache behaviour | all cases correct; `block_size = 64` | **A** |
| A + B full ledger + steps (7476523) | everyone answered | everyone mean TTFS 514–833 → 258–337 ms with drafting (burst case) | **B**: best case for drafting by design |
| Round 3, rate 2 (7490566) | priority engine, 8 CPUs | wait 613; priochange −11.6%; changegated0.25 −15.3%; oracle −19.4% | **B**: one run; stalls persist; `oracle` is in-sample |
| Round 3, rate 4 (7490567) | same | wait 632; priochange −10.9%; changegated −11.7%; oracle −15.3% | **B**: same |
| Round 3, rate 8 (7490568) | same | wait 689; priochange −0.4% (−2.6% excluding 2 stall-hit turns); changegated −8.2%; oracle −17.1% | **B**: stalls of up to 2.9 s in the priochange and changegated arms; oracle had none |

**RTX 6000 policy curve** (mean TTFS change vs `wait` on the same schedule):

| rate | faithful PredGen (round 2) | priochange | changegated0.25 | oracle |
|---|---|---|---|---|
| single user | −24% | – | – | – |
| 2/min | −4.5% | −11.6% | −15.3% | −19.4% |
| 4/min | −8.3% | −10.9% | −11.7% | −15.3% |
| 8/min | −0.8% | −0.4% | −8.2% | −17.1% |

- **priochange** (verify only on a new word, drafts at low priority) helps at low load but collapses at 8/min.
- **The load gate** keeps −8% at 8/min.
- **The oracle** keeps about −15 to −19% at every rate. Choosing *which* turns draft is the lever that survives load.
- **The per-turn median is still a loss at 8/min for every arm** (+12 to +38 ms). In the oracle, the non-drafting turns still pay for the stable turns' drafting.

### Multi-user, H100, fp16: our code, run and audited by Vedant (jobs 7493489–92)
Vedant ran round 3 on `coe-gpu` H100s from commit `0cf611e` and audited it independently. Report: `ABHISHEK_H100_EXPERIMENT_REPORT.md` on `origin/abhishek-branch`. Raw files: `results/pace_ice/abhishek_h100_20261202/`.
- **Setup:** rates 1/4/8/16 conv/min (0.05–0.8 turns/s). Arms `wait`, `priochange`, `changegated0.25`, `oracle`. Relative gate calibrated to the H100's 5.8 ms one-user step (fires at ~6.9 ms, resumes at ~6.3 ms).

**Mean TTFS** (ms) on the cohort whose first sentence matches across all arms:

| rate | wait | priochange | changegated0.25 | oracle |
|---|---|---|---|---|
| 1/min | 116 | 87 (−24.5%) | 94 (−18.6%) | 83 (−28.2%) |
| 4/min | 117 | 95 (−18.8%) | 91 (−21.8%) | 89 (−24.1%) |
| 8/min | 118 | 98 (−17.2%) | 101 (−14.1%) | 89 (−24.7%) |
| 16/min | 121 | 99 (−18.3%) | 98 (−18.6%) | 95 (−21.1%) |

- **The H100 is not saturated at these rates.** `wait` stays at 116–121 ms throughout. Drafting keeps a ~17–25% gain at every rate, unlike the RTX 6000, whose steps are 5× slower.
- **Per turn, the gain is lopsided:** the median paired saving is about 0 to −7 ms for `priochange` and `changegated` from rate 4 up (e.g. rate 8 `priochange`: 30 wins / 13 ties / 46 losses). The oracle keeps a positive or ~0 median.
- **The gate adds nothing consistent,** and it worsens p99 at rate 8 (464 vs 291 ms). It was active for only 1.5–5.6% of ticks.
- **Correctness:** 121 of 1,152 full responses differ from wait (10.5%, fp16, `VLLM_BATCH_INVARIANT=0`). 3 first-sentence mismatches, all on one prompt (`c24-p72`) at rate 1.
- **Rating B.** One seed; the audit reproduced all numbers; there's no plain `interrupt` or `onchange` arm, so priority and onchange can't be separated.

### MT-Bench, H100, fp16, our replay (jobs 7493555, 7493603–06)
- **Data:** main's MT-Bench traces: 69 two-turn conversations after the ≤ 60 s filter, so 138 turns per arm. Turn 2 carries its fixed history (user turn 1 + GPT-4 answer).
- **Setup:** `coe-gpu`, gate 7.0 / 6.3 ms (one-user step 5.8–6.1 ms).

**Single user (7493555):** wait 156 → interrupt 104 ms (**−33%**), W/T/L 60/32/37. 22 full and 2 first-sentence mismatches.

**Poisson** (mean TTFS change vs `wait`, per-turn median in brackets):

| rate | wait (ms) | interrupt | onchange | priochange | changegated0.25 |
|---|---|---|---|---|---|
| 4/min | 165 | −29.3% (−0) | −31.9% (−3) | −32.3% (−5) | −31.9% (−5) |
| 8/min | 161 | −21.7% (−1) | −24.7% (−4) | −20.7% (−4) | −30.7% (−6) |
| 16/min | 164 | −23.6% (**+4**) | −30.1% (−2) | −23.5% (−3) | −21.2% (−2) |
| 32/min | 166 | −15.4% (**+8**) | −21.1% (−4) | −23.2% (−2) | −27.1% (−4) |

- **Faithful PredGen degrades with load** on MT-Bench: −29% → −15%, and from 16/min its median turn is slower than `wait`.
- **`onchange` holds up better** (−32% → −21%) and keeps a negative per-turn median at every rate. Priority and the gate move results by a few points in either direction, which is noise-level with one seed. The gate barely fired (busy ≤ 2% of ticks).
- **The H100 still isn't saturated:** `wait` stays at 161–166 ms. The degradation comes from drafting load alone. Faithful PredGen's gate-busy fraction reached 0.28–0.35, against ≤ 0.06 for the others.
- **Turn 2 (with history) gains less** under faithful PredGen at high load: −7 ms vs −26 ms for turn 1 at 32/min. `onchange` keeps both (−32 / −38).

**The re-verify loop, measured from the step logs:**

| rate | verify GPU-steps, interrupt | verify GPU-steps, onchange | verify share of draft steps (interrupt / onchange) |
|---|---|---|---|
| 4–32/min | 56–63k | 4–6k (**~90% fewer**) | 30–33% / 3–4% |

- Faithful PredGen did 138–194 updates per turn, against 97–105 for `onchange`, which skipped 11–12k verifies per arm.
- **The waste is re-verifying unchanged transcripts,** not the 256-token cap. Only 0.4–0.7% of verifies were at 256 tokens. MT-Bench drafts are longer than LMSYS ones (mostly 31–100 tokens), so each redundant verify costs more.
- Accepted tokens at the final verify are the same or slightly higher with `onchange` (15.6–16.7 vs 14.3–15.5).

**Oracle labels:** [stability_labels_mtbench_h100.json](stability_labels_mtbench_h100.json), with 57 of 138 turns stable (mean saving 106 ms when alone). These are H100-specific and in-sample.

**Reliability B:**
- one seed;
- 15–29 full and 0–4 first-sentence mismatches per arm (fp16);
- stalls of up to ~2 s in some drafting arms (e.g. interrupt and priochange at 8/min);
- no oracle arm yet.

**Our known issues:**
- **Stalls of 0.2–1.4 s** appear on the RTX 6000 even with 8 CPUs, also in the wait arm. Cause open. The L40S shows far fewer.
- **One seed, 96 turns per arm.** Differences of a few percent between policies are within noise.
- **The round-3 vs round-2 comparison crosses jobs** (4 → 8 CPUs, priority engine). The `wait` baselines agree within 1%.
- **`oracle` labels come from the same 100 prompts.** It's an upper bound, not a result.
- **1 first-sentence mismatch per rate in `changegated`,** probably an fp16 fork. Unchecked.

---

## 3. Teammates' results (main-repo gateway)

### 3a. H100, bf16, 2× load, LMSYS 100 turns, 8 policies (Nandan, `presentation_results/lmsys100_all8_h100`)
Validated: 0/2100 mismatches. One seed.

| policy | light 0.5 rps | intermediate 3.2 | heavy 8.4 |
|---|---|---|---|
| no_draft (ms) | 329 | 386 | 455 |
| fixed_interval | −8.9% (med +15, W/L 44/52) | **+75.7%** | **+49.0%** |
| stability_skip | +7.3% | **+76.1%** | **+40.0%** |
| load_reuse_adaptive | **−18.7%** | −6.9% | −3.3% |
| lease_backoff | −14.8% | −8.3% | +2.6% |
| prob_probation | −4.7% | −7.8% | −4.8% |
| gdsf_utility | −5.5% | −6.1% | −1.7% |
| arc_shadow | −16.2% | −5.2% | −4.3% |

Changes are mean TTFS vs `no_draft`, paired on the same turns. **Rating B.**
- Validated outputs, paired and reproducible.
- But: the abort-all engine, 48-token answers with a 24-token TTFS fallback, one seed, and the new policies were designed and evaluated on the same data.
- The run used a dirty working tree (`git_status` shows modified files), though source hashes are recorded.
- Gains under load are small: −2% to −8%, with per-turn medians around 0.

### 3b. H100, bf16, 2× load, FDB-v2 dev 56 turns (Nandan, `presentation_results/fdb_v2_all8_h100`)
| policy | light | intermediate | heavy |
|---|---|---|---|
| no_draft (ms) | 343 | 413 | 546 |
| fixed_interval | **−38.6%** | +34.9% | +28.3% |
| stability_skip | −36.9% | +44.6% | +38.7% |
| load_reuse_adaptive | −31.3% | −3.6% | 0.0% |
| lease_backoff | −24.6% | −3.7% | +15.7% |
| prob_probation | −20.1% | −5.4% | +36.4% |
| gdsf_utility | −20.9% | −6.0% | −1.1% |
| arc_shadow | −19.7% | −5.7% | +3.2% |

**Rating B,** with the same caveats as 3a plus only 56 turns. FDB-v2 utterances are shorter, so the single-user-like gain at light is much larger than on LMSYS.

### 3c. L40S, bf16, 1× load, LMSYS 100 (Nandan, `l40s/lmsys100-qwen7b-s1`)
| | light 0.25 | intermediate 1.6 | heavy 4.2 |
|---|---|---|---|
| no_draft (ms) | 605 | 739 | 924 |
| fixed_interval | −5.1% (med +54, W/L 43/55) | **+92.9%** | **+47.5%** |

**Rating B.** Validated, one seed, same engine caveats.

### 3d. RTX 6000, fp16, 1× load, LMSYS 100, seeds 1–3 (Nandan, `rtx_6000/lmsys100-qwen7b-s{1,2,3}`)
| fixed_interval vs no_draft | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| light | +45% | +138% | +87% |
| intermediate | +151% | +154% | +182% |
| heavy | +61% | +16% | +79% |

`no_draft` heavy: 1185 / 2352 / 1173 ms.

**Rating C.**
- Status `invalid_outputs`: 8–13 output mismatches per seed. These are probably fp16 forks like ours, but the first-segment check isn't reported.
- Seed-to-seed variance is huge (heavy `no_draft` doubles on seed 2).
- The direction (fixed_interval hurts) is consistent. The magnitude isn't reliable.

### 3e. H100, fp32, single user, FDB dev 12 turns × 3 seeds (Venkatesan, `h100/stability_skip_dev_qwen7b_fp32_run-7472615`)
| vs no_draft | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| fixed_interval | −39% | −35% | −19% |
| stability_skip | −41% | −39% | −23% |

**Rating C.** Validated, but only 12 turns per seed. Consistent with our single-user −23%.

### 3f. RTX 6000, fp16, StageAware policies, `max_new_tokens = 2048` (Vedant, `results/stage-aware-rtx6000-7463932`)
| policy vs no_draft | light 0.25 (no_draft 668 ms) | intermediate 1.6 | heavy 4.2 |
|---|---|---|---|
| fixed_interval | −4.3% | −0.6% | −4.1% |
| load_reuse_adaptive | +0.8% | +8.2% | −3.7% |
| stage_aware | −5.4% (W/L 74/20) | −9.5% | −4.2% |
| stage_aware_reuse | −5.2% (W/L 78/18) | −6.1% | −7.3% |

- **Light: rating B.** First-answer-segment mismatches are 0, so TTFS is valid.
- **Intermediate and heavy: rating X.** `no_draft` TTFS is **18–33 seconds**. With 2048-token answers and an 8-slot batch cap, the queue explodes, so these runs measure queueing collapse, not drafting. Tasks report `FAILED` because the output checks failed (fp16 late forks).

### 3g. H100, bf16, 2× load, MT-Bench dev, 8 policies (Nandan, `presentation_results/mtbench_all8_h100`, commit 3933d23)
80 turns (8 warm-up, so 72 measured). Paired outputs validated (0/1680 mismatches). Greedy reference not checked.

| policy | light 0.5 rps | intermediate 3.2 | heavy 8.4 |
|---|---|---|---|
| no_draft (ms) | 383 | 420 | 427 |
| fixed_interval | **−21.4%** | **+49.3%** | **+59.9%** |
| stability_skip | −1.4% | +47.0% | +59.3% |
| load_reuse_adaptive | −17.5% | **−12.5%** | **−9.4%** |
| lease_backoff | −10.3% | −7.1% | −6.2% |
| prob_probation | −9.0% | −3.4% | +8.1% |
| gdsf_utility | −3.9% | −3.0% | −3.8% |
| arc_shadow | −13.8% | −7.6% | −6.1% |

**Rating B,** with the same engine caveats as 3a. `load_reuse_adaptive` is the most robust policy on MT-Bench under load. The pattern matches LMSYS: `fixed_interval` helps at light load and hurts badly above it.

### 3h. Older pilots (Nov 21, 6–12-turn dev sets)
`fix/baseline-correctness-and-load-reuse` and `Venkatesan/validation`: H100/RTX pilots and noise floor (bf16 has 26 reference mismatches, fp32 has 0). **Superseded.** Useful only for the finding that bf16 without batch invariance isn't exact.

---

## 4. Where the codebases agree and disagree

| finding | ours | main repo | verdict |
|---|---|---|---|
| Drafting helps a single user | −23% (LMSYS, RTX) | −19% to −41% (FDB, H100, 12 turns) | **agree** |
| Faithful/PredGen-like drafting loses its benefit under load | gain shrinks to −1% to −8%, median turn loses | `fixed_interval` turns into a large loss (+28% to +182%) | **agree on direction**; magnitude differs because of the abort-all engine |
| Smart scheduling recovers some benefit | priochange −11%, changegated −12 to −15%, oracle −15 to −19% at 0.1–0.2 rps | best policies −15 to −19% at light, only −2 to −8% at intermediate/heavy | **agree** that policies help at low load and gains are small under heavy load |
| What costs the waiting user | other users' verify prefills in the same step (+5–15 ms per step) | "P1 writes" (prefill/verify) block 50–105 ms and abort P0 | **agree** that writes, not decodes, are the cost; theirs is inflated by the abort |
| Redundant verification | ~50% of verifies re-check unchanged transcripts; `onchange` halves updates | `lease_backoff` / stale-queue purging target the same waste | **agree** |

---

## 5. Runs still expected

| # | run | GPU | jobs / status | why it matters |
|---|---|---|---|---|
| 1 | ~~Round 3 policy, rate 8~~ | RTX 6000 | 7490568, **done** | completes the RTX policy curve |
| 2 | Round 3 policy, rates 2/4/8/16 (gate 24/22 ms) | L40S | 7491397–7491400, queued | policy curve on a 1.5× faster GPU |
| 3 | ~~H100 LMSYS policy sweep~~ | H100 | **done by Vedant** (7493489–92) | your queued `ice-gpu` H100 jobs 7491836–39 now duplicate it, unless they're the baseline loop; cancel if duplicates |
| 3b | ~~MT-Bench Poisson, 5 arms, rates 4/8/16/32~~ | H100 (`coe-gpu`) | 7493603–06, **done** | faithful PredGen drops to −15%; `onchange` holds −21%; ~90% fewer verify steps |
| 3c | ~~MT-Bench single-user labels~~ | H100 (`coe-gpu`) | 7493555, **done** | 57/138 stable → `stability_labels_mtbench_h100.json` |
| 3d | MT-Bench oracle arm, rates 4/8/16/32 (+ higher, e.g. 64, to reach saturation) | H100 (`coe-gpu`) | to submit | best case for selective drafting on multi-turn data |
| 4 | Faithful baseline (`wait`, `interrupt`, `onchange`) on LMSYS, rates 4/8/16/32 (go higher: the H100 isn't saturated at 16/min) | H100 | to submit | Vedant's sweep has no `interrupt`/`onchange` arm; also needs higher load to reach contention |
| 5 | Single-user LMSYS wait vs interrupt | H100 | to submit | single-user gain on a fast GPU, and checks the oracle labels transfer |
| 6 | Prefix-cache probe | H100 (and L40S) | to submit, 10 min | block size with FlashAttention (likely 16, not 64) |
| 7 | Faithful baseline (`interrupt`, `onchange`) | L40S | **gap, recommended** | L40S has a policy run but no faithful PredGen reference |
| 8 | Standalone `onchange` | RTX 6000 | optional | separates `onchange` from priority in `priochange` |
| 9 | A + B, check_write | H100 | optional | per-drafter cost on a fast GPU |
| 10 | Stall diagnosis on RTX 6000 | RTX 6000 | open | stalls persist at 8 CPUs; the cause is unknown |

**For the main-repo results to be comparable with ours,** the abort-all behaviour in `vllm_engine.py` (lines 200 and 286) would need to be replaced by normal continuous-batching submission, and TTFS measured on longer answers. That's a conversation for Nandan, not a run.

---

## 6. Bottom line on reliability
- **Most reliable:**
  - our single-user results (A),
  - our prefix-cache probe (A),
  - the validated main-repo H100/L40S runs, for their paired direction (B).
- **Solid direction, uncertain magnitude:**
  - our multi-user Poisson and A + B results (stalls, one seed),
  - the main-repo policy tables (abort-all engine, 48-token TTFS, one seed, in-sample policy design).
- **Indicative only:** RTX 6000 main-repo seeds (invalid outputs, huge variance) and 12-turn single-user checks.
- **Not usable for TTFS:** stage-aware intermediate and heavy (queue collapse at 2048 tokens).
- **The consistent story across both codebases:** drafting helps alone. It loses most or all of its benefit under load because draft writes collide with users who are waiting. Policies that reduce or move those writes recover part of the benefit, mostly at low-to-moderate load.
