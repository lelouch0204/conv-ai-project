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

---

# Where the time goes: prefill vs decode (single user)

Source: `lmsys-wait-interrupt-20261130-045912-7424151.jsonl` (100 LMSYS prompts,
Qwen2.5-7B-Instruct fp16, vLLM 0.34, RTX 6000, one user). The 100-prompt
wait-vs-draft run gives the same picture.

## Background

An LLM request does two kinds of GPU work:

- **Prefill (reading):** the model processes the whole prompt in one forward
  pass, because every prompt token is already known.
- **Decode (writing):** the model generates the answer one token at a time.
  Each token needs a full forward pass, and token *n+1* cannot start until
  token *n* exists.

Every forward pass loads all the model weights (about 15 GB for a 7B model in
fp16) from GPU memory. With one request, that load dominates the cost of a pass.

## How it was measured

- **Timings** come from vLLM's own per-request timestamps (`output.metrics`),
  recorded by `VLLMEngine._request_metrics`:
  - `prefill_ms` = scheduled → first token
  - `decode_ms` = first token → last token

  These exclude our Python request-setup time. Decode per token =
  `decode_ms / (generated tokens − 1)`.
- **Token counts** are exact: each prompt was re-tokenised with the Qwen2.5
  tokenizer and the same chat template. "Uncached tokens" = input tokens −
  `num_cached_tokens` reported by vLLM. This is the work the prefill actually
  did.
- "Update" timings during speech (`verification_ms`, `elapsed_ms`) are
  wall-clock around each request, so they include a few ms of request overhead
  on top of the engine timestamps.

## Findings

### 1. Decode costs 29 ms per token, almost exactly constant

| Where | ms / token |
| --- | --- |
| 10-token draft extensions during speech | 29.0 (p10 28.9, p90 29.8) |
| Final streamed responses (wait arm) | 29.3 (range 29.1–31.3) |

Loading ~15 GB of weights per step on this GPU takes about this long, so single
-sequence decode is **memory-bandwidth bound**: the GPU spends the step moving
weights, not computing. The streamed figure is 0.3 ms higher because it
includes our per-step sentence check.

### 2. Prefill is cheap at these sizes

| Uncached tokens prefilled | Verify (n) | Verify prefill | Continuation prefill | Wait prefill |
| --- | ---: | ---: | ---: | ---: |
| 0–25 | 1521 | 39 ms | 36 ms | – |
| 25–50 | 2338 | 46 ms | 44 ms | – |
| 50–100 | 2699 | 52 ms | 45 ms | 48 ms |
| 100–200 | 437 | 61 ms | – | 58 ms |
| 200–400 | 15 | 119 ms | – | 88 ms |

Reading 50–100 tokens costs about as much as writing 1.5–2 tokens. There is a
floor of about 35–40 ms (one weight load), and then the cost grows slowly with
size.

**Long prefills are barely sampled.** Only one prompt (#80) needed more than
400 uncached tokens. Its wait prefill (750 tokens) took 856 ms in this run and
968 ms in the previous run, so it is reproducible, but it is a single prompt.
A verify of similar size on the same prompt took 307 ms, also a single data
point. The table above is reliable below about 200 tokens and thin above it.
One candidate explanation is that vLLM only captures CUDA graphs for prefills
up to 512 tokens (`max_prefill_cudagraph_capture_tokens: 512` in the log).
That is untested. A short sweep of fixed prefill sizes (e.g. 256, 480, 512,
544, 768, 1024 tokens) would settle it, and it matters for multi-user runs,
where batched prefills will often exceed 512 tokens.

### 3. TTFS is mostly decode

Wait's median TTFS is 483 ms, of which prefill is about 48 ms. The remaining
~435 ms is about 15 decode steps to reach the first sentence (derived:
(483 − 48) / 29). This is why drafting helps: if the draft is accepted, those
~15 sequential decode steps (~435 ms) are replaced by one verify prefill
(~50–100 ms).

### 4. Cost of one draft update during speech

Median over 3,416 complete updates (wall-clock per request):

| Part | Time |
| --- | ---: |
| Verify (prompt + candidate) | 53 ms |
| Continuation prefill (prompt + accepted prefix) | 43 ms |
| Decode 10 new tokens | 260 ms |
| **Total** | **356 ms** |

About 27% of each update is prefill. The 43 ms continuation prefill exists only
because verify and extend are separate vLLM requests: the extend re-reads
tokens that the verify just processed.

### 5. The verify always recomputes the draft, and the prefix cache reuses less than it could

- System prompt + chat template = 54 tokens. vLLM caches in 16-token blocks, so
  the shared prefix reusable by every request is 64 tokens (four blocks).
- 70% of verify requests reused exactly 64 cached tokens. The median verify
  prefilled 43 uncached tokens; the median candidate was 17 tokens.
- **The draft tokens are always recomputed.** The verify needs the model's
  prediction at every draft position, so those positions must be run through
  the model even if they were computed before.
- **The prompt part reuses less than the theoretical maximum.** For each
  verify, the reusable prefix is the block-aligned length shared with an
  earlier request, up to the last prompt position. vLLM reused exactly that in
  2,449 of 7,011 verifies, and less in 4,562. Examples: prompt #0's first
  verifies reused 0 tokens despite a 48-token shared system prefix, and later
  ones reused 64 where 80 were available. The cause is not confirmed. A likely
  candidate is how vLLM handles prefix caching for requests that ask for prompt
  log-probs. The effect is small at these prompt sizes (an extra block or two
  of prefill), but it would matter for long multi-turn histories.

### 6. What a rejected draft costs at the end

On a rejected draft, interrupt does the final verify (median 100 ms
wall-clock, prompt + full candidate) and then a continuation prefill (median
42 ms). Wait does a single prefill (48 ms). That is roughly 90 ms of extra
prefill. The observed TTFS penalty on first-token rejections is about 40 ms
mean, 75 ms median.

## What this suggests for multiple users

- **Decode slots are cheap.** Decode is memory-bound at batch size 1, so adding
  other users' tokens to a decode step reuses the same weight load and should
  cost little at small batch sizes.
- **Prefill is the contended resource.** Each drafting user adds two prefills
  (about 50 + 43 ms) roughly every 356 ms, and these get chunked into the same
  steps as other users' decoding. With N drafting users this load grows with N.
  The prediction is that multi-user slowdowns will track drafting prefill
  volume more than batch size.
- **To log in multi-user runs:** prefill vs decode tokens per engine step, CPU
  time per tick (to separate harness overhead from GPU time), and how often
  large prefills occur (to chase the #80-style outlier).

