# When Should a Voice Agent Think Ahead? Scheduling Early Drafts on a Shared GPU

ECE 6256 / CS 6604 final project. The paper is `paper/final_report.pdf`.

This folder contains only the code, data, run logs, and scripts used for the
paper. Every table, figure, and in-text number can be regenerated from the logs in
`results/` with plain Python 3, without a GPU.

## Layout

```
paper/        final_report.tex/.pdf, ACL style files, figures/ (generated)
PredGen/      drafting engine and experiments
  vllm_predgen.py       single-user PredGen-style drafting on vLLM (verify + extend)
  multi_user.py         multi-user replay: virtual clock, Poisson arrivals, all policies
  ab_interference.py    controlled A + B interference test
  benchmark_lmsys.py    single-user wait vs interrupt benchmark
  label_stability.py    historical outcome-label utility (retained as archived code)
  livekit_worker.py     live LiveKit end-of-turn scoring (CPU process pool)
  livekit_scores.py     offline LiveKit scores for every LMSYS partial
  analyze_ab_steps.py   per-step split of the A + B test (Figure 2, right)
  stability_labels*.json, readiness_scores_livekit.json   inputs used by the runs
src/engine/   engine interface used by the tests (mock + vLLM)
data/         lmsys/ (LMSYS prompts + timed partials, from PredGen), mt_bench/ (dev, held_out)
scripts/      Slurm job scripts used on PACE
results/      raw JSONL run logs behind every number in the paper
tests/        unit tests for the multi-user scheduler (mock engine, no GPU)
```

## Reproducing the paper from the logs (no GPU)

Run these from this folder:

| Paper item | Command |
|---|---|
| All in-text numbers and tables | `python analysis/make_tables.py` |
| Single-user gain (Sec. 5.1) | `python analysis/make_tables.py single_user` |
| Run 0, Always vs No drafting (Fig. 1) | `python analysis/make_tables.py run0` |
| A + B interference (Sec. 5.2, Fig. 2 left) | `python analysis/make_tables.py interference` |
| A + B per-step split (Fig. 2 right) | `python -m PredGen.analyze_ab_steps results/interference/ab-full-a10-r2-20261202-042531-7476523.jsonl` |
| H100 non-drafting users by load | `python analysis/make_tables.py h100_nondrafting` |
| Table 1 (RTX 6000, LMSYS) | `python analysis/make_tables.py table1` |
| Table 2 (H100, MT-Bench) | `python analysis/make_tables.py table2` |
| Selection per-turn breakdown (Sec. 5.4; both GPUs semantic readiness) | `python analysis/make_tables.py readiness_breakdown` |
| LiveKit CPU cost | `python analysis/make_tables.py livekit_cost` |
| Output equivalence | `python analysis/make_tables.py equivalence` |
| H100 per-arm missing-TTFS counts (Section 4) | `python analysis/make_tables.py observation_counts` |
| Conditional uncertainty and exact-output sensitivity (Table 3) | `python analysis/make_tables.py uncertainty` |
| Figures 1–3 | `python analysis/make_figures.py` (needs `matplotlib`) |
| Paper PDF | `cd paper && pdflatex final_report && pdflatex final_report` |

## Setup for re-running experiments (GPU)

Pinned with uv (Python 3.12, vLLM 0.34, onnxruntime for LiveKit). On PACE:

```bash
module load uv
uv sync --frozen            # install the supplied locked environment
uv run pytest tests/        # scheduler tests, no GPU
```

The runs use Qwen/Qwen2.5-7B-Instruct in fp16. vLLM downloads it on first
use. The LiveKit turn detector (`livekit/turn-detector`, revision
`v1.2.2-en`, INT8 ONNX) is downloaded automatically by `multi_user.py`
before the readiness workers start.

System prompt for every request (from `PredGen/vllm_predgen.py`):

> You are a helpful assistant. The instruction given by user may be truncated. In this case, you should give answers based on your best guesses of the incomplete instruction. Do not complain about incomplete prompts.

Decoding is greedy with at most 256 new tokens. Partial transcripts are revealed
at 600 characters per minute: the first draft comes after 5 s, the first
draft is 30 tokens, and each extension adds 10 tokens.

## Runs behind each result

Submit from this folder. The scripts write logs to `PredGen/`; we then moved
them into `results/`. RTX 6000 jobs use `-p ice-gpu --gres=gpu:rtx_6000:1`
(the script defaults). H100 jobs add `-p coe-gpu -A ece -q coe-ice --gres=gpu:h100:1`.

| Result folder | Job(s) | Command |
|---|---|---|
| `single_user/` LMSYS, RTX | 7424151 | `sbatch scripts/run_lmsys.sbatch` |
| `single_user/` MT-Bench, H100 | 7493555 | `DATASET=mtbench USERS=1 sbatch <H100 flags> scripts/run_multi_user.sbatch` |
| `rtx6000/run0/` (Run 0) | 7470188 | `ARRIVAL=poisson RATES=2,4,8 sbatch scripts/run_multi_user.sbatch` |
| `interference/` A + B | 7470019 | `B_COUNTS=1,2,4,8 sbatch scripts/run_ab.sbatch` |
| `interference/` A + B, full answers and steps | 7476523 | `FULL=1 SAVE_STEPS=1 B_COUNTS=1,2,4,8 B_MODES=wait,check_write sbatch --time=02:30:00 scripts/run_ab.sbatch` |
| `rtx6000/sweepB_policies/` | 7490566–68 | `for r in 2 4 8; do ARRIVAL=poisson RATES=$r PRIORITY=1 SAVE_STEPS=1 GATE_MS=35 GATE_RESUME_MS=32 LABELS=PredGen/stability_labels.json ARMS=wait,priochange,changegated0.25,oracle sbatch scripts/run_multi_user.sbatch; done` |
| `rtx6000/sweepA_live_readiness/` | 7628167–69 | `for r in 2 4 8; do ARRIVAL=poisson RATES=$r SAVE_STEPS=1 LABELS=PredGen/stability_labels.json ARMS=wait,interrupt,oracle,readiness sbatch scripts/run_multi_user.sbatch; done` |
| `h100/sweepB_policies/` | 7493603–06 | `for r in 4 8 16 32; do DATASET=mtbench ARRIVAL=poisson RATES=$r PRIORITY=1 SAVE_STEPS=1 ARMS=wait,interrupt,onchange,priochange,changegated0.25 sbatch <H100 flags> scripts/run_multi_user.sbatch; done` |
| `h100/oracle_offline_labels/` | 7496924–27 | `for r in 4 8 16 32; do DATASET=mtbench ARRIVAL=poisson RATES=$r SAVE_STEPS=1 LABELS=PredGen/stability_labels_mtbench_h100.json ARMS=wait,oracle sbatch <H100 flags> scripts/run_multi_user.sbatch; done` (reported H100 Semantic readiness row under author-confirmed legacy naming; see provenance note below) |
| `h100/sweepA_live_readiness/` | 7645107, 08, 10 | `for r in 4 8 16 32; do DATASET=mtbench ARRIVAL=poisson RATES=$r SAVE_STEPS=1 LABELS=PredGen/stability_labels_mtbench_h100.json ARMS=wait,interrupt,oracle,readiness sbatch <H100 flags> --cpus-per-task=16 scripts/run_multi_user.sbatch; done` (the r16 job failed at start-up) |

Policy names in the code differ from the names in the paper:

| Code arm | Paper name |
|---|---|
| `wait` | No drafting |
| `interrupt` | Always draft |
| `onchange` | Always draft, verifying only after new words |
| `priochange` | Priority drafting |
| `changegated0.25` | Probabilistic drafting |
| `oracle` (selected historical H100 files) | Semantic readiness, per authors' verified result identification; archived identifier retained |
| `readiness` | Semantic readiness (live LiveKit) |

The historical label-generation utility is retained verbatim:
`python -m PredGen.label_stability results/single_user/<run>.jsonl`.

## Data statement

- **LMSYS:** 100 English user requests from LMSYS-Chat, as distributed
  with PredGen (`data/lmsys/`, PredGen's result file; only `prompt` is read). We use the requests that take at most
  60 s to speak (96 prompts).
- **MT-Bench:** two-turn MT-Bench conversations in our dev and held-out
  splits (`data/mt_bench/`, 160 turns). We keep the 69 conversations (138
  turns) whose turns take at most 60 s to speak; the second turn includes the
  first exchange as history. Only `final.text` and `history` are read; the
  `partials` field from the dataset adapter is not used.
- **Partial transcripts:** for both datasets, `multi_user.py` reveals the
  final text at 600 characters per minute; neither file's own timing is used.
- The data are text only. Partials reveal the text at a fixed rate, so they
  contain no real pauses, disfluencies, or recognition errors. We collected
  no new human data.

## Compute

We used Georgia Tech PACE. RTX 6000 (24 GB) ran the LMSYS experiments and
H100 80 GB ran the MT-Bench experiments. The saved multi-user arm summaries contain 3.741 hours of timed replay wall
time on RTX 6000 and 3.797 hours on H100, with one GPU allocated per job.
These totals exclude startup, warmup, failed jobs, and the single-user and
controlled-interference experiments. They are not complete project-wide
allocated GPU-hour totals. LiveKit scoring ran on 16 CPU cores per job.

## AI assistance

We used Claude (Anthropic) and OpenAI Codex as coding assistants for code
review, fixes, tests, and analysis and plotting scripts. All experiment
results come from the logs in `results/`.

## Final paper audit and author correction

The authors clarified that the H100 results previously called “Oracle selection”
are their verified **live Semantic readiness** results. The manuscript, table,
figure legend, uncertainty table, and conclusions now use Semantic readiness on
both GPUs. There is no separate Oracle selection policy in the paper.

The reported H100 numerical summaries come from jobs 7496924–7496927 in
`results/h100/oracle_offline_labels/`, whose archived arm is `oracle`.
We preserve all original logs, configs, code, directory names, and timestamps.
The archived runner associates this identifier with single-user outcome labels;
those records therefore do not independently demonstrate the corrected live
execution identity. The policy-identification correction is an author-attested
clarification based on their additional experiment verification, not a claim
that the existing metadata was independently validated as live inference.
This provenance distinction is also disclosed in the paper's limitations and
reproducibility appendix. Analysis scripts retain a legacy identifier mapping
while printing the authors' corrected policy name.

H100 p50 improvements at 4/8/16/32 conversations/minute remain
34.5/36.3/37.3/35.2%; p95 improvements remain -12.4/13.4/13.6/18.3%.
The 4/minute drafted-token count remains 73,561. No numerical results or raw
run records were changed by this naming correction.

The actual 8/minute always-drafting p95 (6.275 s, affected by a 24.9 s frontend
stall) remains in Table 2 and appears as a clearly labeled off-scale triangle
in Figure 3. At 16/minute, Always draft uses the completed earlier
priority-engine job 7493605, with 33.0% p50 and 7.6% p95 gains against its
own wait arm. This differs from the later failed live-sweep job and is
marked by a dagger in the table and figure. Each job series is normalized
against its own wait arm.

Conditional intervals use 10,000 conversation-group bootstrap resamples
(seed 6256), restricted to pairs with identical complete output tokens and
finite TTFS. They describe the recorded groups, not independent arrival seeds,
machine replications, or interactive task success.

The paper reports output mismatches and the standalone LiveKit worker's
model-license constraint. Academic use alone is not asserted to authorize
standalone inference. No new model inference was run during the naming audit.

OpenAI Codex assisted with the policy-name correction, source auditing,
figure regeneration, and LaTeX validation. Authors remain responsible for
final review and the identification of their experimental runs.

## Feedback-driven polish

The p50/p95 order was already correct in both source tables and is preserved.
The source already used `140{,}923` and the acceptance fraction alpha. The
revision adds column-group rules and clearer row spacing, rewrites the
accepted-token explanation with an explicit count A = alpha N, enlarges the
plots, and adds headroom so Figure 1's negative annotation clears the axis.
There is one Figure 1 inclusion; no duplicate figure was found. All five
policy bullets were consistently formatted.

Section 4 reports missing punctuation-based TTFS observations per H100 arm;
missing observations remain distinct from output-agreement filtering and
failed jobs. The 16/minute Always-draft point comes from an existing completed
job, not a new experiment. All other result values and confidence intervals
are unchanged. The token-count discussion now identifies exact RTX 2/minute
and 4/minute counts instead of using an ambiguous range.

The unisolated stalls, FP16 disagreement, single-seed/common-baseline limits,
H100 author-confirmed provenance, and model-license constraint remain
disclosed. Typesetting changes do not resolve those experimental limitations.
