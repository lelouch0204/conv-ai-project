# Consolidated H100 (`2.0×` Load) Results & Cache-Inspired Scheduling Policies

All runs in this directory were executed on **NVIDIA H100 80GB HBM3** (`bfloat16`, `VLLM_BATCH_INVARIANT=1`) with **`Qwen/Qwen2.5-7B-Instruct`** (`revision=a09a35458c702b33eeacc393d103063234e8bc28`) using `--load_scale 2.0` (`light = 0.50 rps`, `intermediate = 3.20 rps`, `heavy = 8.40 rps`), and passed strict paired output + greedy-reference validation (`0` mismatches).

## 1. Consolidated Directories
- `fdb_v2_all8_h100/`: Merged 8-policy comparison on `data/fdb_v2_sample/dev.jsonl` (`64` turns, `8` warmup, `seed=1`, `0/1344` mismatches) + interactive replay `replay_vllm_dev.html`.
- `lmsys100_all8_h100/`: Merged 8-policy comparison on `data/lmsys/all.jsonl` (`100` turns, `0` warmup, `seed=1`, `0/2100` mismatches) + interactive replay `replay_vllm_all.html`.
- `mtbench_all8_h100/`: Merged 8-policy comparison on `data/mt_bench/dev.jsonl` (`80` turns, `8` warmup, `seed=1`, `0/1680` mismatches) + interactive replay `replay_vllm_dev.html`.
- `fdb_v2_{semantic,cache_policies}_h100/`, `lmsys100_{semantic,cache_policies}_h100/`, `mtbench_{semantic,cache_policies}_h100/`: Original validated H100 split runs.

---

## 2. Why Existing Policies Struggled & Gateway Fixes

Timeline analysis of GPU runs revealed a **sharp write-vs-extend asymmetry**:
- **P1 Writes (`p1_prefill`, `p1_verify`)** are blocking ~50–105 ms steps that abort active `P0` sequences in `llm_engine` (`_abort_all_engine_requests()`), forcing zero-token re-add steps on resume and dominating intermediate/heavy TTFS regressions.
- **P1 Decode (`p1_decoding` in `decode_step`)** is HBM-bandwidth bound and adds ~0–1.5 ms marginal latency when piggybacking empty batch slots alongside `P0`.
- **Poison Long Utterances:** Long LMSYS prompts (up to 253.5 s) repeatedly trigger `fixed_interval` refreshes, flooding `p1_waiting_prefill` despite ~96% token discard rates.

To fix this in [`src/scheduler/gateway.py`](../../src/scheduler/gateway.py) and [`src/controllers/base.py`](../../src/controllers/base.py):
1. **Decoupled Execution Gates (`allow_p1_prefill` vs `allow_p1_decode`):** Block heavy `p1_prefill`/`p1_verify` writes while foreground is active, while letting already-prefilled P1 drafts piggyback free `decode_step` slots beside active P0.
2. **Non-Destructive Refresh Skips (`keep_active_decoding=True`):** Skipping a partial refresh no longer aborts in-flight `p1_decoding` KV state unless a revision cue invalidates it.
3. **Pre-Write Readiness & Stale-Queue Purging (`should_drop_queued_p1`, `select_p1_prefill_index`, `select_p1_eviction_index`):** Filters unstable/dangling-tail partials before paying prefill cost, drops stale queued writes (>250 ms or superseded), and replaces blind FIFO/LIFO with cache-aware ordering.

---

## 3. Newly Introduced Cache-Inspired Policies ([`src/controllers/policies.py`](../../src/controllers/policies.py))

1. **`lease_backoff` (`LeaseBackoffGateController`):**
   - *Idea:* Write-coalescing exponential refresh lease (`min(8000, 500 * 1.65^refresh)`, modulated by partial survival) + GPU-ms P1-write token bucket (`220 ms` capacity, `140 ms/s` refill).
   - *Targets:* Prevents long multi-partial utterances from thrashing `p1_verify` and bounds total P1 write airtime while letting in-flight drafts finish decoding beside P0.
2. **`prob_probation` (`ProbabilisticProbationController`):**
   - *Idea:* Deterministic ProbCache occupancy-decay admission (`(1 - u)^2 * readiness * acceptance / (1 + 0.6 * refresh)`) + 2Q/SLRU `probation` (`6`–`10` token scout) → `protected` (`8`–`22` tokens on `>=50%` partial verify survival) tiers + probation-first eviction.
   - *Targets:* Stops committing large budgets to unverified low-hit turns under load while protecting proven drafts from premature eviction.
3. **`gdsf_utility` (`GDSFUtilitySchedulerController`):**
   - *Idea:* GreedyDual-Size-Frequency cost-aware `H = L_clock + V_ms / C_ms` scheduler with an explicit break-even ROI gate (`v_ms >= 0.85 * write_ms`), sunk-cost priority for active decoding drafts vs full write+stall cost for queued writes, and `250 ms` stale-queue purging.
   - *Targets:* Blocks negative-ROI writes up front, prioritizes high-return queued drafts, and prevents stale queued writes from hitting P0 bursts.
4. **`arc_shadow` (`ARCShadowCongestionController`):**
   - *Idea:* ARC ghost map (`_ghost_partials`) measuring counterfactual prefix stability on skipped turns + causal AIMD congestion control (`_recent_p1_writes` ensures backoff on `queue_wait_ms > 20 ms` triggers only when P1 writes actually ran).
   - *Targets:* Automatically adapts admission aggressiveness across different workloads and GPU capacities without manual tuning.
