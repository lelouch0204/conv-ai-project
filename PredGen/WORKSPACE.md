# Abhishek's PredGen workspace

This directory is the starting point for Abhishek's serving and profiling work
on branch `abhishek-branch` of `conv-ai-project`.

The goal is to reproduce PredGen-Greedy's text-generation behavior through vLLM
for one conversation, then evaluate input-time speculation across concurrent
conversations sharing one model and GPU. The single-user replay is implemented
in [vllm_predgen.py](vllm_predgen.py).

From the project root on a machine with vLLM and CUDA:

```bash
python -m PredGen.vllm_predgen --model Qwen/Qwen2.5-7B-Instruct \
  --prompt "Explain why the seasons change, then give an example from each hemisphere."
```

The JSON output includes each transcript snapshot, its candidate before and
after verification, the accepted token count, and request timings. The run
exits nonzero if the final tokens differ from a direct greedy response.

Run the same command with `--mode wait` for the baseline that starts generating
when the full prompt arrives. The default is `--mode draft`. Both stream the
final answer internally and report `ttfs_ms` from final input arrival to the
first sentence. In draft mode a sentence already verified in the final check
counts at the end of that check. If the response never completes a sentence,
`ttfs_ms` is null.

## Paired LMSYS benchmark

Run the benchmark from the project root on PACE once the locked environment is
installed. It reads the 100 prompt records in the saved LMSYS output under
`PredGen/outputs/`, keeping their recorded order and duplicates.

```bash
uv run --no-sync python -m PredGen.benchmark_lmsys --limit 3 --output lmsys-smoke.jsonl
uv run --no-sync python -m PredGen.benchmark_lmsys --output lmsys-full.jsonl
```

The runner uses Qwen2.5-7B-Instruct, FP16, and a 2,048-token output cap by
default. It warms both modes, clears the prefix cache before each timed run,
and alternates which mode goes first. Each completed pair is written to disk.
The summary compares mean first-sentence times with the paper's 488 ms wait
and 248 ms draft figures. It averages pairs with matching final tokens and a
measured sentence in both modes, and reports exclusions separately.

Each update includes vLLM queue, prefill, decode, and cached prompt token
metrics where available. The output path must be new for each run.

## Contents

- [docs/PREDGEN_EVALUATION.md](docs/PREDGEN_EVALUATION.md): how the existing generation loop, verification, caching, and evaluation work.
- [docs/VLLM_PLAN.md](docs/VLLM_PLAN.md): port, validation, and shared-GPU experiment plan.

## Work in this folder

Build the vLLM implementation and its experiment entry points under `PredGen/`.
Use the existing Hugging Face implementation to check the generation and
verification behavior. The parent repository's `src/` harness is a separate
prototype; it currently replaces intermediate drafts and verifies only at final
input.

## Implementation order

1. Implement the single-user generate, verify, and update loop through vLLM.
2. Check accepted prefixes and final answers against direct greedy generation.
3. Measure prefill, verification, continuation, and post-utterance latency.
4. Run independent conversation loops against one shared engine.
5. Profile interference as foreground and speculative concurrency increase.
6. Compare unrestricted speculation with load-only and selective scheduling.

The first milestone covers text replay and greedy verification. Live ASR and
TTS are outside its scope. Capacity thresholds and a possible K/2 operating
region are hypotheses to measure, not assumed results.
