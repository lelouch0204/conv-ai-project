# PredGen-Greedy on vLLM: single-user LMSYS result (original run)

Run: `lmsys-full-20261130-021812.jsonl` / `.log` (`benchmark_lmsys.py`, 100 prompts)

## Setup

| Item | Value |
| --- | --- |
| Model | Qwen/Qwen2.5-7B-Instruct, fp16 (weights cast from bf16) |
| Engine | vLLM 0.34.0, offline `LLM`, prefix caching on, chunked prefill, `max_model_len` 4096 |
| GPU | Compute capability < 8 (FA2 unavailable; TRITON_ATTN backend) |
| Prompts | The 100 LMSYS prompt records shipped with PredGen |
| Input replay | 600 chars/min (10 chars/s); drafting starts at 5 s simulated input |
| Budgets | 30-token first draft, 10-token updates, 2048 max new tokens |
| Arms | `wait` (generate after full input) vs `draft` (PredGen-Greedy); order alternates per prompt; prefix cache reset before each arm |
| Users | 1 (no concurrency) |

TTFS is measured from simulated end of input to the first `.`, `?` or `!` in
the final prompt's verified output. It includes the **final poll delay**:
PredGen does not interrupt an in-flight draft block, so the final update can
start after the input ends.

## Output equivalence

| Check | Result |
| --- | --- |
| First sentence identical (wait vs draft) | **100 / 100** |
| Full response identical | 87 / 100 |

All 13 full-response mismatches diverge **after** the verified draft prefix and
after the first sentence. The fork points are between tokens 26 and 1216. These
are fp16 near-tie argmax flips: the draft arm computes the KV of accepted tokens
with a prefill kernel (plus prefix-cache blocks), and the wait arm computes it
with decode steps. The summation order differs, so a near-tie can resolve
differently. Examples: "key phrases **and** keywords" vs "key phrases **or**
keywords"; "You will need to set up" vs "You need to have … set up". Both
outputs are valid greedy decodes of their own computation path.

Because every first sentence matches, **all 13 pairs are included in the TTFS
comparison below.** (The script's built-in summary excluded them and reported
532 → 474 ms, 10.9%.)

## TTFS: all 93 pairs with a first sentence in both arms

7 prompts (9, 15, 32, 57, 67, 75, 81) produced no sentence-ending punctuation
in either arm and are excluded.

| | Mean | Median | p10 | p90 |
| --- | ---: | ---: | ---: | ---: |
| Wait TTFS (ms) | 571 | 487 | 78 | 1147 |
| Draft TTFS (ms) | 523 | 363 | 78 | 1172 |
| Per-pair saving (ms) | **48** | **0** | −282 | 410 |

- Reduction in mean TTFS: **8.5%** (paper's LMSYS figure: 488 → 248 ms, 49%).
- Per pair (±5 ms counted as a tie): 33 wins, 23 ties, 37 losses.
- The median-TTFS reduction (487 → 363 ms, 25%) compares two different
  prompts' medians. The median *per-pair* saving is 0, which is the more
  honest summary.
- Time to complete the full response after input end: wait 8312 ms and draft
  8613 ms (mean). Drafting does not shorten total generation.

### By draft outcome at the final verify

| Bucket | n | Wait mean | Draft mean | Median saving | Mean poll delay | Draft wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No draft (input < 5 s) | 27 | 419 | 384 | 0 | 0 | 4 |
| Draft fully accepted | 5 | 792 | 315 | 268 | 56 | 4 |
| Partly accepted | 42 | 645 | 540 | 54 | 217 | 24 |
| Rejected at first token | 19 | 563 | 734 | −142 | 181 | 1 |

At the final verify, 794 of 2215 candidate tokens (36%) were accepted. Only 5
of the 72 drafted prompts had their whole draft accepted.

The "no draft" bucket does identical work in both arms. Its 35 ms mean gap is
timing noise, dominated by two outliers (#64: 735 vs 74 ms; #40: 461 vs 190 ms).

### By input length

| Input duration | n | Wait mean | Draft mean | Mean saving |
| --- | ---: | ---: | ---: | ---: |
| < 5 s (no drafting) | 27 | 419 | 384 | 34 |
| 5–10 s | 25 | 575 | 650 | **−75** |
| 10–30 s | 24 | 639 | 613 | 25 |
| ≥ 30 s | 17 | 708 | 425 | **283** |

### Final poll delay (72 prompts that drafted)

Mean 181 ms, median 142 ms, p90 336 ms, max 783 ms. On rejected drafts this
delay accounts for most of the TTFS loss relative to wait.

## Interpretation

1. **Correctness holds where it matters.** No unverified token reaches the
   output, and the first sentence always matches the non-speculative arm.
   Later divergence comes from fp16 numerics, not the algorithm.
2. **The gain is small and concentrated.** Drafting helps on long inputs (≥ 30 s)
   and when the draft survives the final verify. It hurts on short inputs
   (5–10 s) and when the draft is rejected, because the run still pays the
   poll delay and a separate continuation prefill.
3. **The poll delay is the main cost** of this PredGen schedule on this GPU.
   It is part of PredGen's design (no interruption of in-flight blocks), so it
   is reported rather than removed.
4. **Gap to the paper.** Likely contributors are a different (pre-Ampere) GPU
   and attention backend, fp16, vLLM's separate verify and continuation
   requests (vs. in-place HF cache slicing), and TTFS often being a very short
   first sentence (19 of the wait responses have TTFS < 120 ms, e.g. "Sure!").
   None of these has been isolated yet.

## Caveats

- A single run with no repeats. The no-draft bucket shows timing spikes of up
  to about 660 ms, so differences under about 100 ms should not be treated as
  significant.
- Single user only. No GPU contention has been measured.
- LMSYS has no reference answers, so response quality was not scored.

---

# Interrupt mode: full run

Run: `lmsys-wait-interrupt-20261130-045912-7424151.jsonl` / `slurm-lmsys-7424151.out`.
Same setup as above, with arms `wait` and `interrupt` (arm order alternated,
prefix cache reset before each arm). `interrupt` is PredGen-Greedy, except that
when the input ends, the in-flight draft request is aborted and the tokens it
produced so far are verified as the final candidate.

## Output equivalence

| Check | Result |
| --- | --- |
| First sentence identical (interrupt vs wait) | **100 / 100** |
| Full response identical | 87 / 100 |

11 of the 13 tail mismatches are the same prompts as in the draft run, so
these forks are deterministic properties of the two computation paths.

## TTFS: 93 pairs with a sentence in both arms

| | Mean | Median | p90 |
| --- | ---: | ---: | ---: |
| Wait (ms) | 561 | 483 | 1152 |
| Interrupt (ms) | **430** | **325** | 999 |
| Per-pair saving (ms) | 131 | 0 | |

- Mean TTFS reduction: **23.4%** (draft run: 8.5%).
- Final poll delay: mean **23 ms**, median 17 ms (draft run: mean 181 ms).
- 49 of 72 drafted turns had a block aborted. The other 23 had no request in
  flight at input end, and their poll delay was 5–43 ms anyway.
- Per pair (±5 ms ties): 41 wins, 25 ties, 27 losses. Restricted to the 66
  prompts that drafted: 39 wins, 27 losses, median saving 56 ms.

### By draft outcome at the final verify

| Bucket | n | Wait mean | Interrupt mean | Median saving | Wins / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| No draft (input < 5 s) | 27 | 385 | 384 | 0 | 2 / 0 |
| Fully accepted | 8 | 873 | 436 | 176 | 7 / 1 |
| Partly accepted | 38 | 610 | 361 | 168 | 30 / 8 |
| Rejected at first token | 20 | 580 | 619 | −75 | 2 / 18 |

### By input length

| Input | n | Wait mean | Interrupt mean | Mean saving | Median saving |
| --- | ---: | ---: | ---: | ---: | ---: |
| < 5 s | 27 | 385 | 384 | 1 | 1 |
| 5–10 s | 25 | 603 | 472 | 131 | 79 |
| 10–30 s | 24 | 641 | 515 | 126 | −28 |
| ≥ 30 s | 17 | 666 | 320 | 346 | 338 |

## Interpretation

1. **Removing the poll delay roughly triples the gain** (8.5% → 23.4% mean),
   with no change to the first sentence. In the draft run, 5–10 s inputs lost
   75 ms on average; with interrupt they now gain 131 ms.
2. **Rejection is now cheap but not free.** When the final transcript rejects
   the draft at its first token, interrupt loses about 40 ms on average (the
   draft run lost about 140 ms on these). What remains is the verify request
   plus a separate continuation prefill, compared with a single prefill for
   wait. The worst case is 138 ms (#46, a 253 ms verify).
3. **Rejection is the main remaining loss.** 18 of the 27 losses are
   first-token rejections. A policy that predicts rejection (transcript
   instability, a low acceptance rate at the last intermediate verify) and
   skips the verify could recover most of them. This is a natural RQ2 signal.
4. **Timing noise.** In this run, the 27 no-draft prompts (identical work in
   both arms) agree within 12 ms. Comparing this run's wait arm with the
   previous run's, 8 prompts differ by more than 50 ms. One of them is #64
   (736 ms then, 75 ms now), which confirms that the earlier outlier was a
   one-off stall, not a real effect.
