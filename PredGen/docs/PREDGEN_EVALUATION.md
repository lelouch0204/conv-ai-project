# How PredGen works and is evaluated

These notes describe the code in this folder, based on source and saved-artifact
inspection. No new GPU run has been performed. The code here does not include
all components of the paper's full evaluation.

## Execution and modes

`main.py` loads a Hugging Face causal language model in FP16 on CUDA and processes
dataset entries sequentially. It does not use vLLM or a concurrent-client server.

| Mode | Behavior |
| --- | --- |
| `hf` | Full-prompt greedy baseline via `model.generate`. |
| `greedy` | Input-time generation with greedy-prefix verification. |
| `sd` | Input-time generation with relaxed top-K candidate acceptance. This is not a separate small draft model. |
| `model` | Model-query/reflection acceptance path. |
| `cllm` | Jacobi generation; the runner supports loading an adapter. |

## Input replay

Without `--simulate`, `InputTextStreamer` reveals text at `speed / 60`
characters per second. The CLI default of 600 therefore means 10 characters
per second. It removes the unfinished last word from partial input.

With `--simulate`, `SimulatedTextStreamer` uses timestamped snapshots from
`simulated_inputs.json`. `simulation.py` converts previously recorded Whisper
outputs into this format; evaluation does not run live ASR. The snapshot has
256 prompt entries, 251 with nonempty logs. No TTS execution path was found.

`streamer_generate` advances simulated input time by five seconds before its
initial generation of up to 30 tokens. It subsequently polls between compute
blocks, verifies the candidate, and allows up to ten additional AR steps while
input is incomplete. At final input it uses the configured maximum length.
Measured generation/update durations advance the simulated input clock.
Input updates do not interrupt an in-flight block.

## Verification and caches

`speculative_step` concatenates the newer formatted prompt with the old
candidate. It retains cache entries only through the common token prefix of
the old and new prompts. A forward pass over the uncached suffix returns
`y.logits`; `argmax` supplies the greedy prediction at each position.

Predictions are aligned starting at the last prompt position and compared
against candidate tokens. Greedy acceptance stops at the first mismatch.
The prediction at that mismatch supplies the replacement token. The cache is
trimmed to the new prompt plus the accepted answer prefix; the replacement
token is fed into subsequent decoding. Partial-input acceptance is provisional:
the candidate is checked again at later input updates and at final input.

## Datasets and scoring

- LMSYS: first user message; responses are saved, without an integrated external judge.
- MT-Bench: two turns; the first generated answer becomes history for turn two.
- MMLU-Pro: category-stratified selection and extracted answer-letter accuracy.
- GSM8K: four-shot prompting and numerical answer extraction.
- HumanEval: references external evaluation files/modules.

LMSYS and GSM8K force sampling seed 42 when subsampling. MT-Bench does not apply
the CLI question-count limit. No cross-method exact-output audit or integrated
GPT-4 scoring pipeline was found in the checkout.

## Metric interpretation

| Field | Meaning in the inspected code |
| --- | --- |
| `ttfs` | Stored sentence timestamp minus the start of an update call; not necessarily measured from final input arrival. |
| `nfe_to_first_sentence` | Forward-pass count to detected punctuation in the update. |
| `num_accepted_tokens` | Accepted candidate length in the final update, not accumulated reuse. |
| `nfe` | Forward passes in the final update. |
| `latency` | Simulated clock minus input duration after final generation completes; not first-audio latency. |

Sentence detection uses `.`, `?`, and `!`. If no new sentence timestamp is
returned, the loop can retain an earlier `ttfs` value. Final generation can
continue beyond the first sentence. Polling delay after actual input completion
is not included in the update-local TTFS calculation. CUDA synchronization
behavior also needs review before relying on fine-grained timings.

The included LMSYS Top-3 artifact contains 100 responses, with mean recorded
TTFS about 322 ms and mean `latency` about 8.24 s. Its empty metadata and lack
of a paired baseline do not independently establish model identity, hardware,
or speedup.

## Issues to address before evaluation

- The CLLM section of `run.sh` repeats the Top-3 command.
- GSM8K imports `live_mind`, absent from the snapshot, despite a local template.
- Completed-input handling in `SimulatedTextStreamer.get_prompt` appends the
  final transcript to itself. Correct this before using that replay path.

