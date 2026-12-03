# Scheduling early drafts on a shared GPU

This research prototype replays partial transcripts into a shared language-model
scheduler. It tests when drafting before the end of a spoken request reduces
post-utterance latency and when wasted drafts delay other requests. There is no
live ASR, TTS, or interactive examiner yet.

## Current implementation

- `no_draft`: wait for the final transcript.
- `fixed_interval`: load/speech-blind drafting on partial arrivals, with a 500 ms
  cooldown, at least three words, and a 20-token budget. It is not a periodic
  timer during silence. The earlier implementation also discarded candidates
  on lexical revision cues; that confound has been removed.
- `load_reuse_adaptive`: draft only with no queued or active foreground work;
  cap queued/active background requests globally at one. Pause background
  execution while foreground is active. Size drafts using the conversation's
  EMA of accepted lengths (initial 12, alpha 0.4, bounded to 4–20 tokens).
- `reuse_only`: the same reuse budget and cooldown, with load gates removed.
- `stage_aware`: defer/coalesce speculative prefills while foreground work is
  present, but permit up to two resident draft sequences in spare decode slots.
  Uses a measured/online decode-cost profile to limit predicted slowdown;
  background prefill admission is separately capped at 256 estimated tokens.
- `stage_aware_reuse`: the same stage gates, plus 4–20 token budgets and candidate
  ranking from intermediate accepted-prefix observations. This works within
  single-turn LMSYS requests. Aging raises the priority of waiting candidates.

All policies use the same gateway and verification path. Kernel calls already
in flight cannot be preempted. The adaptive policy is a conservative first
controller; it has not been tuned. The bounded H100 smoke check described below
passes for the sampled configuration. The full RTX 6000 sweep completed all 15
conditions but failed full-output equivalence at every load. See the
[experiment report](STAGE_AWARE_EXPERIMENT_REPORT.md) for policies, setup,
diagnostic results, timing limitations, and next experiments.

Abhishek's separate PredGen H100 sweep completed all 16 conditions (1,536
responses). Its [H100 report](ABHISHEK_H100_EXPERIMENT_REPORT.md) covers the
priority, transcript-change, load-gated, and offline-oracle arms. Lower recorded
mean TTFS comes with mixed per-turn effects and 121 full-response mismatches
against paired wait outputs; these runs do not establish full-output equivalence.

## Setup and checks

The cluster environment uses Python 3.12 and `uv.lock`. On an allocated NVIDIA
GPU, install the locked environment with `uv sync --frozen --extra dev`.

For CPU-only tests, a Python environment with NumPy is sufficient; imports of
vLLM are lazy. Run:

```bash
python -m unittest discover -s tests -v
python scripts/audit_results.py results/rtx_6000/turns_vllm_dev.jsonl
```

The stdlib-only audit compares paired outputs and warmup identities and checks
token accounting. `--strict` exits nonzero on inconsistencies. Old results only
contain text, so this audit cannot establish token equivalence or independently
check a greedy reference.

## Reproduce the new CPU experiment

```bash
python scripts/run_experiment.py --mode mock \
  --policies no_draft,fixed_interval,load_reuse_adaptive,reuse_only \
  --loads light,intermediate,heavy --seeds 1,2,3 \
  --target_turns 48 --warmup_turns 6 --no_timeline \
  --output_dir results/my_mock_run
```

Use a fresh output directory for every invocation. The runner saves turn logs,
summaries, a source/configuration manifest, and output-validation diagnostics.
Warmup is determined by the first six **final arrivals** in the offered workload,
so every policy evaluates the same 42 of 48 turns per run. Warmup-only runs are
not reported as evaluated data. Prefix caches reset before every policy run.

After all timed runs, outputs are compared token-for-token against direct greedy
generation and against `no_draft` when present. Checks include warmup turns.
Mismatch leaves artifacts on disk, marks the manifest `invalid_outputs`, and
exits nonzero. `--skip_output_validation` is for diagnostics and marks successful
runs `unvalidated`. A manifest left `running` or `initializing` is incomplete.
Reference checks are outside the measured replay and cannot warm later runs.
Passing finite checks is evidence for the sampled prompts/configuration, not a
universal proof of floating-point invariance.

## GPU rerun

Submit from the repository on PACE, where the prepared model cache is available:

```bash
sbatch scripts/run_pilot.sbatch
```

The default is a 16-turn, one-seed smoke test of six policies on LMSYS traces on L40S,
bfloat16 (`ice-gpu`, `--gres=gpu:l40s:1`). It creates a job-specific output directory. Override the partition/GPU
request to match the cluster allocation. After correctness checks pass, expand:

```bash
TARGET_TURNS=48 WARMUP_TURNS=6 SEEDS=1,2,3 sbatch scripts/run_pilot.sbatch
```

Model and tokenizer revisions can be pinned with the runner's
`--model_revision`; if omitted, the model name alone does not identify immutable
weights. `--max_new_tokens` defaults to 48. On supported configurations, consult
[vLLM batch invariance](https://docs.vllm.ai/en/stable/features/batch_invariance/)
when investigating numerical differences. Do not assume temperature zero makes
different batch shapes or scoring/generation paths identical.

Generate the interactive report for any completed run:

```bash
python scripts/visualize_run.py results/my_mock_run/turns_mock_dev.jsonl --ascii
```

## Interpretation and remaining limitations

The original GPU results are unchanged. Their summaries agree with their logs,
but the audit finds 4/48 paired text mismatches and two warmup-membership
differences in RTX runs, and 1/8 text mismatches in the earlier H100 smoke test.
These artifacts are provisional, not validated equivalent-output comparisons.
The fixes reject missing rank-1 verification scores, cap accepted output length,
and make unpenalized greedy sampling explicit. The cause of the recorded GPU
divergence still needs hardware diagnosis; CPU stubs do not establish its fix.

The native vLLM gateway collects resident decoding and pending chunked prefills
or verification through one frontend `llm_engine.step()` call at a time. In the
installed vLLM 0.34.0 multiprocessing backend, EngineCore runs independently and
the frontend reads its output queue. A frontend call is therefore not evidence
of exactly one synchronized GPU step; its duration is not a measured GPU kernel
cost. This also limits the online decode-cost estimator and replay clock. See
the experiment report for the source inspection and required timing work.
Admitting a new
foreground request preserves unrelated foreground requests. Intermediate drafts
are canceled at input-update/end boundaries; only final-prompt verified tokens
enter the answer. Verification and continuation remain separate requests.
Paused/evicted background sequences are aborted, then pass the prefill gate
again before resumption; this can require recomputation. The isolated synchronous
helpers remain for references, warmup, and lightweight test stubs.
Replay time sums engine-call
durations; controller, tokenization, and logging outside those calls are excluded.
The existing `ttfs` metric is a first-answer-segment proxy: punctuation after at
least four tokens (with selected abbreviations excluded), a 24-token fallback,
or response completion. It is not measured audio latency. Timeline busy time is
scheduled call occupancy, not measured GPU utilization; splitting mixed batches
between P0/P1 by sequence count is an attribution heuristic.

Load labels use fixed offered rates (0.25, 1.6, 4.2 turns/s), implemented as
Poisson conversation starts with fixed within-conversation gaps. They are not
calibrated capacity points. Finite-run goodput uses the interval from the first
evaluated final arrival to the last evaluated completion, not a steady-state
capacity estimate. The mock uses synthetic timing and response templates and
ignores dialogue history; mock improvements are not hardware or quality results.

Remaining research work includes GPU validation of native mixed batches,
hardware load calibration, semantic/edit ablations, actual benchmark ingestion,
held-out evaluation with variability, and interactive multi-turn quality checks.

## Data and compute statement

`data/raw_scenarios.json` contains repository-authored synthetic dialogues in
Daily, Correction, and Entity Tracking styles. The checked-in sample has 16 dev
turns and 15 held-out turns across nine conversations each; it is not an imported
Full-Duplex-Bench-v2 evaluation. Timestamps and correction pauses are synthetic.
No live participant data or external dataset license is supplied here. Upstream
data provenance/licensing must be documented when a real importer is added.

Historical GPU artifacts are under `results/` and `results/rtx_6000/`. Their
GPU-hours were not recorded in those JSON files. New manifests record available
hardware/software/configuration details; preserve Slurm accounting to report
allocated GPU-hours. `results/review/mock_dev/` contains CPU simulation only.

## AI assistance

OpenAI Codex assisted with code review, implementation, regression tests, and
CPU mock-run analysis, PACE deployment, and GPU smoke testing. CPU tests and
artifact checks were executed; the H100 smoke check below also passed. Team members must review the
implementation, verify GPU results, and record their own contributions and
disclosures for submission.

## StageAware and StageAwareReuse implementation

Both policies are implemented in `src/controllers/stage_aware.py`, using the
same gateway, greedy verifier and output checks as the baselines. They are not
yet evidence of better GPU performance. The standalone `PredGen/` experiment
on Abhishek's branch has not been merged; these policies run in the common
multi-user harness with its own input schedule and TTFS proxy.

StageAware admits speculative prefills only with foreground idle. It separately
admits background decode slots while foreground decoding is active. The default
limits are two background sequences, 256 estimated prompt-plus-candidate tokens
per speculative prefill, a 100 ms decode-step target, and 10% predicted slowdown.
These are initial configurable settings, not calibrated capacity thresholds or
hard latency guarantees. Estimates conservatively count full tokenized prompts
without assuming prefix-cache hits. An aggregate context-token guard reserves
space for foreground work; vLLM remains responsible for actual KV allocation.

The decode-cost profile maps total batch size to observed tick time, with a
0.3-weight EMA update on decode-only ticks. Without a measured entry, one
background sequence can probe a mixed batch. Prefill/resume ticks are excluded
from this estimator. Models, context lengths and kernels affect its accuracy.
To supply an independently measured development profile, pass
`--stage_decode_profile profile.json`, where the file contains
`{"decode_step_ms": {"1": 29.0, "2": 30.0, "4": 35.0}}`.
Those numbers illustrate the format and must be replaced with measurements on
the selected configuration. The runner records the supplied profile and hash.

StageAwareReuse updates accepted-length and acceptance-fraction EMAs after
each completed intermediate verification (alpha 0.4). It ranks drafts by the
product of those estimates, plus one priority unit per second of waiting.
Budgets follow accepted length, bounded to 4–20 tokens. No future transcript,
true input-end time or direct-reference answer enters the controller.
`--stage_no_adaptive_budget` and `--stage_no_reuse_ranking` disable the two reuse
components independently. `--no_verify_on_partial` disables intermediate reuse
observations and should be labeled as an ablation when used.

CPU functional sweep, including all baseline and new policies:

```bash
python scripts/run_experiment.py --mode mock --data_dir data/lmsys \
  --loads light,intermediate,heavy --seeds 1,2,3 \
  --target_turns 16 --warmup_turns 4 --output_dir results/stage_cpu_check
```

On a prepared PACE checkout, start with an output-equivalence smoke job before
expanding load or seeds:

```bash
DATA_DIR="$PWD/data/lmsys" DTYPE=float32 LOADS=light \
  POLICIES=no_draft,fixed_interval,load_reuse_adaptive,stage_aware,stage_aware_reuse \
  TARGET_TURNS=8 WARMUP_TURNS=2 sbatch scripts/run_pilot.sbatch
```

This uses the script's L40S allocation and default Phi model; choose another
model/resource explicitly and keep it identical across policies. A 7B model
in float32 may not fit an RTX 6000. Passing sampled output checks is required
before interpreting latency; historical fp16 results do not establish full
response equivalence. Model revisions can be pinned through `MODEL_REVISION`.

The Slurm script also accepts `DATA_DIR`, `SPLIT`, `MAX_NEW_TOKENS`,
`MAX_BATCH_SIZE`, `PREFILL_CHUNK_TOKENS` (native token budget, default 512),
`DRAFT_INTERVAL_MS`, `DRAFT_BUDGET_TOKENS`, `MAX_LIVE_CONTEXT_TOKENS`,
`STAGE_DECODE_PROFILE`, and the `STAGE_*` budget variables shown in the script.
Set `STAGE_NO_ADAPTIVE_BUDGET=1` or `STAGE_NO_REUSE_RANKING=1` for ablations.

Native timelines additionally log `prefill_requests` (active that tick),
`prefill_tokens_estimate` (context estimate, not actual scheduled token count),
and `decode_sequences`. These are scheduling observations, not hardware GPU
utilization measurements. CPU mocks retain blocking synthetic prefill timing;
native fake-engine tests cover chunking, concurrent progress and cancellation.
The existing `single_user` schedule uses a fixed silence gap and does not
guarantee that responses finish before the next input; use the standalone
single-user runner or fix serialization before claiming an overlap-free run.

## Standalone RTX 6000 LMSYS jobs

`scripts/prepare_stage_pace.sh` installs the locked Python 3.12 environment and
downloads/pins Qwen2.5-7B-Instruct on a login node without running GPU inference.
The benchmark batch script requests Quadro RTX 6000 with float16, matching the
model/precision/hardware family in Abhishek's run. It preserves all 100 original
LMSYS records (including duplicates and whitespace) and the PredGen system
instruction, with 600 characters/minute input replay. The multi-user arrival
schedule, update rules, draft budgets and TTFS proxy remain those of this
harness; these results are not a direct reproduction of the single-user runner.

From the prepared PACE checkout:

```bash
bash scripts/prepare_stage_pace.sh
bash scripts/submit_stage_lmsys.sh smoke
# After inspecting the smoke output and strict validation:
bash scripts/submit_stage_lmsys.sh full
```

Smoke: one heavy-load task, four records, five policies, 128-token output cap,
45-minute allocation. Full: three array tasks (light/intermediate/heavy, seed 1),
100 records per policy, five policies, 2,048-token output cap, 90-minute limit
per task. All 100 records are evaluated; synthetic engine warmup is outside
replay and no benchmark records are excluded as offered-workload warmup.
The default array concurrency is one GPU. For three arrival seeds use
`SEEDS=1,2,3 bash scripts/submit_stage_lmsys.sh full` (nine tasks).
Override `GPU_WALLTIME=03:00:00` or `MAX_PARALLEL_JOBS=2` when desired.
To use an H100 on `coe-gpu` instead of the RTX 6000:

```bash
GPU_PARTITION=coe-gpu GPU_TYPE=h100 bash scripts/submit_stage_lmsys.sh smoke
GPU_PARTITION=coe-gpu GPU_TYPE=h100 bash scripts/submit_stage_lmsys.sh full
```

The GPU type changes; model and precision stay the same. Keep hardware
configurations separate when interpreting latency results.
Ninety minutes per task is a shorter scheduling allowance, not a measured runtime
guarantee. The default full array can allocate at most 4.5 GPU-hours, and three
seeds at most 13.5. Completed policies are saved as the run proceeds, but a timeout
can interrupt the current policy or final reference checks; such a run is
incomplete and must not be treated as validated results.

Tasks continue under Slurm after the terminal/session closes. Logs and artifacts
are under `results/stage_lmsys/`, with separate task directories, full prompt
traces, code/model receipts, UTC policy-run intervals and one-second GPU
telemetry. Telemetry is activity sampling, not a direct measure of useful work.

The strict full-response output gate remains enabled. Earlier Qwen float16
results mismatched 13/100 responses; new runs may also finish timed work but
exit nonzero on numerical divergence. Retained results are diagnostic until
validation passes. A small smoke pass does not establish full-benchmark
equivalence. This script does not automatically submit the full array after a
smoke job, or silently change precision/model to hide output mismatches.

### coe-gpu smoke check (December 1, 2026)

Job 7463302 completed on an H100 80 GB (`atl1-1-03-010-10-0`) with exit code 0
in 5:08, including initialization. It uses code `dd1baa9`, Qwen2.5-7B-Instruct
revision `a09a35458c702b33eeacc393d103063234e8bc28`, float16, and batch invariance
disabled. Four LMSYS records, five policies, heavy offered load, seed 1, a
128-token output cap and no offered-workload warmup yield 20 responses.
All 20 direct-reference checks and 16 cross-policy token comparisons pass, with
zero accounting or warmup errors. This is a functional smoke test, not evidence
of a full-benchmark latency or GPU-utilization improvement.

Artifacts are under
[`results/pace_ice/stage_h100_smoke_7463302/`](results/pace_ice/stage_h100_smoke_7463302/).
The earlier H100 job 7463160 failed before policy execution with a CUDA context
availability error; its diagnostic artifacts are preserved separately. The
retry changes both GPU UUID binding and node, so the original root cause is not
isolated. Total allocated H100 time across those two jobs is 0.1639 GPU-hours.
The queued RTX job 7463014 was canceled without an allocation.

The prepared PACE checkout is `~/scratch/conv-ai-stage-aware-20261201`. To launch
the full study on H100 while excluding the node from the failed startup:

```bash
cd ~/scratch/conv-ai-stage-aware-20261201
GPU_PARTITION=coe-gpu GPU_TYPE=h100 GPU_EXCLUDE_NODES=atl1-1-03-010-25-0 \
  bash scripts/submit_stage_lmsys.sh full
```

This command has not been submitted automatically. It creates three tasks with
90-minute limits and one GPU at a time; add `SEEDS=1,2,3` for nine tasks.
