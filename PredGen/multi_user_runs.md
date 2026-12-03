# Multi-user runs: what we ran, what we found, what it means

- **Model:** Qwen2.5-7B-Instruct, fp16, vLLM 0.34 (V1 engine), one Quadro RTX 6000 (compute capability 7.5, Triton attention backend).
- **Data:** the 100 LMSYS prompts from the PredGen benchmark, spoken at 600 characters/min.
- **Single-user background:** [result_og.md](result_og.md).

Status labels: **confirmed** = measured directly; **likely** = consistent with the data but not proven; **open** = not yet known.

---

## 0. Summary

1. **With one user, PredGen (interrupt mode) cuts mean time-to-first-sentence (TTFS) by 24%** (571 → 432 ms). On a shared GPU that gain shrinks fast: −4.5% at 2 conversations/min, −8% at 4/min, −1% at 8/min. **The median turn is slower with drafting at every rate.**
2. **The cost is other users' verify prefills landing in your waiting window.** Waiting turns that never shared a GPU step with someone else's prefill kept the full benefit (−108 to −175 ms). Turns that did kept almost nothing (−17 to −20 ms). At 8/min, 80% of waiting turns were hit.
3. **Much of that prefill is wasted.** PredGen re-verifies whenever it's idle, not when the transcript changes. A word arrives every ~0.5 s, a GPU step is ~30 ms, so drafters repeatedly re-check unchanged transcripts. They spin on drafts that already ended in an end-of-answer token.
4. **Drafting isn't always bad under load.** When many users finish speaking at once (a burst), drafting spreads their work over their speech and avoids a pile-up of finals. Average TTFS across everyone dropped from 514–833 ms to 258–337 ms in that setting.
5. **Measurement issues found:**
   - occasional ~1 s stalls, likely CPU starvation (CPU pegged at 4/4 cores),
   - prefix-cache reuse in coarse 64-token blocks,
   - a ~3-step pickup delay for every new request.

   They affect absolute numbers, not the direction of the findings.

---

## 1. The question

PredGen drafts an answer while the user is still talking. When the user stops, it verifies the draft against the final transcript, keeps the prefix that matches greedy decoding, and continues from there. With one user the GPU is idle during speech, so drafting is free.

On a shared GPU it isn't. Every verify and extend for one user runs in the same engine steps as another user's real answer.

> When several people share one GPU, does early drafting still help, and who pays for it?

## 2. Mechanics needed to read the numbers

### How requests share the GPU
- **vLLM runs continuous batching.** Every `engine.step()` is one forward pass over a mixed batch: running decodes (1 token each) first, then waiting prefills up to a per-step token budget, chunking any that don't fit.
- **Decode is memory-bound:** ~29–31 ms per step here, almost regardless of how many decodes share it.
- **Prefill tokens in a step make it slower:** measured +5–15 ms per step when another user's verify is in it (section 4).
- **vLLM doesn't know which requests are drafts.** A verify is just a prompt with `prompt_logprobs`. Scheduling is first come, first served.

### What PredGen sends
| request | GPU work | when |
|---|---|---|
| verify | prefill of (latest transcript + current draft); reads the model's top-1 token at each draft position | as soon as the previous request finishes (not when a new word arrives) |
| extend | decode 10 more draft tokens | after a verify, unless the draft is finished |
| final verify / final gen | verify against the final transcript, then decode the answer | when the user stops |

Interrupt mode aborts the in-flight draft at end of speech, so the final never waits behind it. It's the only drafting mode we use.

### Engine details that matter (confirmed)
- **Prefix cache works, in 64-token blocks.** The probe (job 7476316) passed every case: verifies read and write the cache, and generated tokens get cached. But vLLM chose `block_size=64` on this GPU, so reuse comes only in whole 64-token blocks. A 113-token prompt reuses 64 and recomputes 49. Every verify recomputes up to 63 prompt tokens plus the draft.
- **~3-step pickup delay.** A new request produces its first output about 3 steps after it's added, because the engine core runs in its own process and pipelines steps. So a verify occupies ~3 steps, and every verify → extend handoff costs ~60 ms.

### How the simulation keeps time
- **Speech is scripted:** arrivals, partial transcripts and end of speech come from character counts.
- **GPU time is real:** a virtual clock advances by the measured wall time of every `engine.step()` tick, including our Python. Idle gaps are skipped.
- **Validation (confirmed):** turns where nobody else was active reproduce the single-user run (16 isolated turns at 2/min: mean −3 ms, median 0 ms). So the multi-user replay is a faithful extension, and every difference below comes from users interacting.

---

## 3. Experiment 1: what does drafting cost a waiting user? (A + B)

**Design** ([ab_interference.py](ab_interference.py)):
- **A** runs in wait mode, so A's own GPU work never changes.
- **K B users** talk through A's entire response. They start 12 s before A stops, with long (~43 s) prompts.
- **B modes:**
  - **check:** verify only, a diagnostic
  - **check_write:** normal interrupt-mode PredGen
- **K** = 1, 2, 4, 8.
- **Runs:** 10 A prompts × 2 repeats, each compared with A alone.

Job 7470019. A alone: mean TTFS 501 ms, full answer 4.7 s.

### Added to A's TTFS
| K | B mode | mean | median | p90 | % slower | step ms |
|---|---|---|---|---|---|---|
| 0 | – | 0 | 0 | 0 | 0% | 30.8 |
| 1 | check | +38 | +15 | +119 | +8% | 33.3 |
| 2 | check | +114 | +63 | +296 | +23% | 36.8 |
| 4 | check | +172 | +88 | +477 | +34% | 38.8 |
| 8 | check | +274 | +160 | +639 | +55% | 45.6 |
| 1 | check_write | +41 | +20 | +140 | +8% | 33.4 |
| 2 | check_write | +115 | +75 | +274 | +23% | 35.3 |
| 4 | check_write | +116 | +56 | +292 | +23% | 36.3 |
| 8 | check_write | +224 | +155 | +525 | +45% | 41.1 |

Full answer: up to +3.4 s (+72%, check K=8) and +2.2 s (+47%, check_write K=8). Every one of A's ~150 decode steps is slower.

### Where the cost comes from (step log, job 7476523)
A's step time, split by what B was doing in that step. A alone: 29.5 ms.

| K | B extending | B verifying |
|---|---|---|
| 1 | 32.4 (+3.0) | 33.8 (+4.4) |
| 2 | 33.7 (+4.3) | 37.1 (+7.6) |
| 4 | 33.9 (+4.4) | 36.7 (+7.2) |
| 8 | 38.4 (+8.9) | 44.7 (+15.2) |

- **A B-verify step costs A about 1.5–2× an extend step.**
- **B was verifying on about two thirds of A's steps.** A verify-then-extend-10 cycle alone would predict ~10%.

### Why B verifies so much (confirmed from the step log)
1. **The ~3-step pickup delay** makes each verify occupy ~3 steps.
2. **Spinning on finished drafts.** When the draft's predicted answer ends with the end-of-answer token, `parse_verification` returns `finished=True`. PredGen doesn't extend, and it immediately verifies again, re-checking the identical transcript and draft until a new word arrives. In the log, `V96/19` repeats for 30 steps, i.e. ~10 identical verifies.

Ruled out: the 256-token draft cap. B's drafts averaged 7–11 tokens, and none reached 256.

### Takeaways
- **Every concurrent drafter makes every waiting user's steps slower.** ~40 ms of TTFS for one, ~225 ms for eight.
- **The marginal cost per drafter falls with K,** from ~40–58 ms at K=1–2 to ~28–34 ms at K=8, because extra work shares the same pass over the weights.
- **Verify prefills are the expensive part, and many of them are redundant.**
- **Outputs stay correct.** A's first sentence matched A alone in every run.

---

## 4. Experiment 2: the average case (Poisson arrivals)

**Design** ([multi_user.py](multi_user.py), `--arrival poisson`):
- **Arrivals:** conversations arrive at random (Poisson) at λ per minute. Each is one user taking 3 turns, 8 s apart.
- **Prompts:** 96 (those ≤ 60 s of speech), so 32 conversations.
- **Arms:** wait and interrupt on identical schedules.

Jobs:
- 7470188: λ = 2, 4, 8
- 7475617: λ = 2 and 8, with step logs

### Headline
| rate | wait mean | interrupt mean | change | wait median | interrupt median |
|---|---|---|---|---|---|
| single-user (matched) | 571 | 432 | −24% | 486 | 325 |
| 2/min | 606 | 579 | −4.5% | 510 | 390 |
| 4/min | 628 | 576 | −8.3% | 482 | 443 |
| 8/min | 671 | 666 | −0.8% | 596 | 527 |

Per turn, interrupt vs wait on the same turn:

| rate | wins / ties / losses (±5 ms) | per-turn mean | per-turn median |
|---|---|---|---|
| 2/min | 26 / 13 / 49 | −27 ms | **+12 ms** |
| 4/min | 28 / 5 / 55 | −52 ms | **+36 ms** |
| 8/min | 28 / 4 / 56 | −5 ms | **+52 ms** |

**The median turn loses. The mean gain comes from a minority of big wins.**

The drafting itself behaves as with one user: ~7 tokens accepted at the final verify, against 8.2 single-user. About 30% of turns have no draft at end of speech (utterances shorter than the 5 s start delay), but they still run on the slower steps.

### Explanation 1: concurrent drafters (K)
K = the number of other users drafting at some point while A waits for its first sentence.

| K | 2/min turns | 4/min turns | 8/min turns | interrupt − wait (typical) |
|---|---|---|---|---|
| 0 | 41 | 20 | 13 | −116 to −134 ms |
| 1 | 32 | 37 | 12 | −13 to −71 ms |
| 2–3 | 16 | 27 | 38 | mixed, about 0 |
| 4–6 | 0 | 5 | 26 | +55 to +170 ms |

- **Share of turns with K ≥ 2:** 18%, 36% and 72% at 2, 4 and 8/min.
- **Peak concurrent drafters:** 7, at 8/min.
- **Break-even is around K = 1–2.**

### Explanation 2: prefill in your waiting window (step log, the clearest result)
| rate | your waiting steps shared with | turns | interrupt − wait |
|---|---|---|---|
| 2/min | nobody | 28 | −144 ms |
| 2/min | only decodes | 18 | −115 ms |
| 2/min | someone's prefill | 43 | **−17 ms** |
| 8/min | nobody | 7 | −175 ms |
| 8/min | only decodes | 11 | −108 ms |
| 8/min | someone's prefill | 71 | **−20 ms** |

- **Rough accounting:** your own draft saves ~130 ms. A turn in the "prefill" group sat through ~9–13 steps with another user's prefill, each ~5–9 ms slower: ~100 ms lost. That's most of the saving.
- **Without drafting,** only 4 (2/min) and 18 (8/min) waiting turns shared a step with a prefill, all from other users' finals.
- **Caveats:**
  - this is a correlation: prefill turns also sat in busier moments,
  - "prefill" includes the ~3-step pickup delay, so prefill steps are overcounted and the per-step cost is understated,
  - stalls inflate step means.

### Concurrency costs something even without drafting (wait arm)
Other users' answers being generated while A waits:

| others' answers overlapping | share of turns (2 / 4 / 8 per min) | TTFS vs single-user (8/min) |
|---|---|---|
| 0 | 69% / 52% / 28% | +15 ms |
| 1 | 29% / 27% / 24% | +110 ms |
| 2 | 2% / 15% / 22% | +112 ms |
| 3 | – / 4% / 16% | +158 ms |
| 4–5 | – / 2% / 10% | +200 ms |

- **One overlapping answer costs ~100 ms.** Likely its full prompt prefill landing on A's first steps.
- **Per head, a drafter costs less than an overlapping answer.** Drafting hurts in aggregate because it runs for the whole of everyone's speech, not just a few seconds of answer.

---

## 5. Experiment 3: the whole balance sheet in a burst (A + B, full)

Same A + B setup, but every B also gets its answer, and each config is compared with the same people when nobody drafts. Job 7476523.

| K | A loses | each B saves (mean / median) | net saved per run | everyone mean TTFS: no drafting → drafting |
|---|---|---|---|---|
| 1 | 77 ms | 431 / 424 ms | 354 ms | 514 → 337 ms |
| 2 | 155 | 816 / 821 | 1478 | 794 → 302 |
| 4 | 126 | 722 / 674 | 2760 | 833 → 281 |
| 8 | 232 | 479 / 534 | 2640 | 635 → 258 |

- **Drafting is a large net win here.** Each B saves ~0.4–0.8 s, far more than A loses.
- **This is the best case for drafting,** not the average case:
  - B users are long talkers with lots of drafting time,
  - they all stop within seconds of each other, so with nobody drafting their finals pile up and queue (everyone ~800 ms at K=2–4).

  Drafting moves that work into their speech, so the final burst is small.
- **The lesson:** drafting pays most when it prevents a pile-up of finals. Average Poisson traffic rarely produces one, which is why the Poisson result is so different.

---

## 6. Measurement issues

### ~1 s stalls: likely CPU starvation
- **Size:** steps of 0.35–1.46 s, a handful per arm.
- **Where:** they happen in tiny batches (one request), throughout the run, **in the wait arm too**, and in clusters of 2–3 steps.
- **Not compilation:** those shapes had already run thousands of times.
- **CPU pegged:** every job used exactly **4.0× its wall time in CPU** on `--cpus-per-task=4`. vLLM's engine process and our replay process compete for 4 cores throughout. The interrupt arm does more CPU work and stalls more: 15 vs 2 at 2/min.
- **Impact:** at 2/min, 3 stall turns hid about half of interrupt's measured gain (−27 vs −76 ms without them).
- **Next:** rerun with 8–16 CPUs. If stalls vanish, confirmed.

### Other caveats
- **First-sentence mismatches:** 1 turn per rate differs from the wait arm (single-user had none). Likely an fp16 near-tie fork appearing earlier because batch composition differs. Open, worth one look.
- **Run-to-run variation:** A's added TTFS at K=1 was +41 ms in one A + B run and +72 ms in the next.
- **Prefix-cache granularity:** 64-token blocks make verifies more expensive than a 16-token block size would. Whether `block_size=16` is worth it is open.
- **Small samples:** high-K rows at low rates have few turns.

---

## 7. The story

1. **PredGen was built for an idle GPU.** Its work scales with how long people talk, not with how useful the work is. It verifies whenever it's idle, including re-checking unchanged transcripts, and spins on finished drafts. With one user that's free. With many it's a tax on everyone.
2. **The tax is paid in prefill steps.** Another user's verify prefill in your step makes it ~5–15 ms slower. If those land in your waiting window, they cancel your own draft's ~130 ms benefit.
3. **Load matters because it raises the chance of that collision.** 2/min: half of waiting turns are hit. 8/min: 80% are. So the average benefit collapses even though each individual draft works as well as before.
4. **The benefit is concentrated, the cost is shared.** Some turns save a lot, about 30% never draft, but everyone runs on slower steps. That's why the median turn loses.
5. **Drafting still has real value under load in one situation:** when it prevents finals from piling up. The full ledger shows that clearly.

### What this means for the research questions
- **RQ1 (load and later changes):** the benefit falls quickly with load. The mechanism is prefill collisions in the waiting window, driven by how many users draft concurrently. Report it as a curve over λ and K, after removing stalls.
- **RQ2 (signals for scheduling):** the most promising levers are now concrete:
  1. **Verify only when the transcript changed** (`onchange`): removes redundant verifies and finished-draft spinning. No user loses drafting.
  2. **Keep prefills out of waiting windows:** vLLM priority scheduling, or a gate on step time or on the number of active drafters (break-even ~1–2).
  3. **Probabilistic gating** (`gated<ε>`) as a simple baseline.
- **RQ3 (whole conversations):** still to do.

---

## 8. Tools (in `multi_user.py` unless noted)

| what | how |
|---|---|
| Poisson arrivals | `ARRIVAL=poisson RATES=2,4,8` |
| Probabilistic drafting (step-time gate with hysteresis, one coin per new partial while busy) | arms `gated0`, `gated0.25`, `gated0.5`; `GATE_MS`, `GATE_RESUME_MS`, `GATE_WINDOW_S` |
| vLLM priority (finals 0, drafts 1) | `PRIORITY=1`, arms `prio`, `priogated0.25` (untested on vLLM 0.34) |
| Token budget | `MAX_BATCHED_TOKENS=512` |
| Step statistics + slowest ticks | in every `arm_summary` |
| Per-step request log | `SAVE_STEPS=1` → `.steps.jsonl` |
| Pairing analysis (what each waiting turn shared steps with) | `python -m PredGen.analyze_pairing <run>.jsonl` |
| A + B full ledger | [ab_interference.py](ab_interference.py), `FULL=1` |
| A + B step log + analysis | `SAVE_STEPS=1`; `python -m PredGen.analyze_ab_steps <run>.jsonl` |
| Prefix-cache probe | `sbatch PredGen/run_probe.sbatch` |

## 9. Next steps
1. **Rerun with 8–16 CPUs** (`sbatch --cpus-per-task=12 ...`) and confirm the stalls disappear.
2. **Add the `onchange` arm** (verify only when the transcript changed).
3. **One clean round:** Poisson 2/4/8 with wait, interrupt, onchange, gated and prio arms; A + B full with onchange.
4. **Optional:** `block_size=16`; look at the one first-sentence mismatch per rate.

## 10. Files
| run | results | log |
|---|---|---|
| A + B (job 7470019) | `ab-a10-r2-20261201-230203-7470019.jsonl` | `slurm-ab-7470019.out` |
| A + B full + steps (job 7476523) | `ab-full-a10-r2-20261202-042531-7476523.jsonl` (+ `.steps.jsonl`) | `slurm-ab-7476523.out` |
| Poisson 2/4/8 (job 7470188) | `multi-poisson-r2-4-8-20261201-231642-7470188.jsonl` | `slurm-multi-7470188.out` |
| Poisson 2/8 + steps (job 7475617) | `multi-poisson-r2-8-20261202-030528-7475617.jsonl` (+ `.steps.jsonl`) | `slurm-multi-7475617.out` |
| Poisson smoke (job 7470071) | `multi-poisson-r2-4-n12-20261201-230203-7470071.jsonl` | `slurm-multi-7470071.out` |
| Prefix-cache probe (job 7476316) | – | `slurm-probe-7476316.out` |
| Single-user reference | `lmsys-wait-interrupt-20261130-045912-7424151.jsonl` | – |
