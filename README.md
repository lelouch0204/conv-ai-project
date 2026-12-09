# When Should a Voice Agent Think Ahead?
## Scheduling Early Drafts on a Shared GPU

Final project for ECE 6256 / CS 6604, Fall 2026.

We study when a voice agent should start drafting a response before the user
finishes speaking. The experiments compare drafting policies under different
loads on a shared GPU, measuring response latency, drafted tokens, and output
agreement.

The final report is [paper/final_report.pdf](paper/final_report.pdf). Its LaTeX
source and figures are in [paper/](paper/).

## Repository layout

| Folder | Contents |
|---|---|
| `paper/` | Report PDF, LaTeX source, ACL style files, and figures |
| `PredGen/` | Drafting engine, multi-user replay, and experiment code |
| `analysis/` | Scripts to generate tables and figures from the saved logs |
| `data/` | LMSYS prompts and MT-Bench conversations |
| `results/` | Saved experiment logs for both GPUs |
| `scripts/` | Slurm scripts for the PACE cluster |
| `src/engine/` | Engine interfaces and mock implementation |
| `tests/` | Scheduler tests that run without a GPU |

## View the results without a GPU

Run from the repository root with Python 3.11 or later:

```bash
# Print the tables and other reported statistics.
python3 analysis/make_tables.py

# Print individual result tables.
python3 analysis/make_tables.py table1 table2 uncertainty

# Run the scheduler tests.
python3 -m unittest discover -s tests
```

The table script uses only the Python standard library. To regenerate the
figures, install Matplotlib in your Python environment and run:

```bash
python3 analysis/make_figures.py
```

The saved logs are grouped under `results/single_user/`,
`results/interference/`, `results/rtx6000/`, and `results/h100/`.

## Run the experiments

GPU experiments use Python 3.12, vLLM, and Qwen/Qwen2.5-7B-Instruct in FP16.
The model is downloaded on first use. Semantic readiness scoring uses the
LiveKit turn detector on CPU.

On PACE, create the environment from the repository root:

```bash
module load uv
uv sync --extra dev
```

Submit the experiments from the same directory:

```bash
# Single-user baseline.
sbatch scripts/run_lmsys.sbatch

# Controlled interference experiment.
FULL=1 SAVE_STEPS=1 B_COUNTS=1,2,4,8 B_MODES=wait,check_write sbatch --time=02:30:00 scripts/run_ab.sbatch

# RTX 6000: Always draft and Semantic readiness.
ARRIVAL=poisson RATES=2,4,8 ARMS=wait,interrupt,readiness SAVE_STEPS=1 sbatch scripts/run_multi_user.sbatch

# RTX 6000: Priority and Probabilistic drafting.
ARRIVAL=poisson RATES=2,4,8 PRIORITY=1 GATE_MS=35 GATE_RESUME_MS=32 ARMS=wait,priochange,changegated0.25 SAVE_STEPS=1 sbatch scripts/run_multi_user.sbatch
```

The scripts default to an RTX 6000 on `ice-gpu`. For H100 runs, use
`DATASET=mtbench`, `RATES=4,8,16,32`, and pass
`-p coe-gpu -A ece -q coe-ice --gres=gpu:h100:1` to `sbatch`.
New run logs are written to `PredGen/`.

## Data and evaluation

The LMSYS experiments use 96 prompts that fit the 60-second input limit.
The MT-Bench experiments use 69 two-turn conversations, or 138 turns, with
the first exchange included as history for the second turn. Partial transcripts
reveal text at 600 characters per minute. Generation is greedy, with a maximum
of 256 new tokens per response.

The saved runs use an RTX 6000 (24 GB) for LMSYS and an H100 (80 GB) for
MT-Bench. Experiment settings, metrics, and limitations are described in the
report.

## Build the paper

Upload the contents of `paper/` to Overleaf and select `final_report.tex` as
the main document. To build locally with a LaTeX installation:

```bash
cd paper
pdflatex final_report.tex
pdflatex final_report.tex
```

## AI assistance

We used Claude and OpenAI Codex for code review, debugging, tests, and analysis
scripts. The team ran the experiments and reviewed the results and report.
