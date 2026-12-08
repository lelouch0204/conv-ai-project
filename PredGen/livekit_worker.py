
"""LiveKit turn-detector worker for the multi_user "readiness" arm.

Each worker process loads its own ONNX session (a few threads) and scores one
partial transcript per call. Kept free of vLLM imports so worker processes start
fast. Preprocessing copied from livekit-plugins-turn-detector 1.9.1.

Note: the LiveKit Model License only permits use inside LiveKit Agents; this is a
standalone use for an academic comparison, and should be reported as such.
"""

import json
import time
from pathlib import Path

REPO, REVISION = "livekit/turn-detector", "v1.2.2-en"
# only what the worker needs: the INT8 ONNX model, the tokenizer and the thresholds
FILES = ["onnx/model_q8.onnx", "languages.json", "*.json", "*.txt", "*.model"]
_session = None
_tok = None


def download() -> str:
    """Fetch the model into the Hugging Face cache (HF_HOME) if it isn't there yet,
    like vLLM does for Qwen. Call once in the main process before starting the
    workers, which then load from the cache without touching the network."""
    from huggingface_hub import snapshot_download
    return snapshot_download(REPO, revision=REVISION, allow_patterns=FILES)


def english_threshold() -> float:
    """LiveKit's tuned English end-of-utterance threshold."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(REPO, "languages.json", revision=REVISION, local_files_only=True)
    return json.loads(Path(path).read_text())["en"]["threshold"]


def init(threads: int = 2) -> None:
    """Process-pool initializer: load the model once per worker."""
    global _session, _tok
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    onnx_path = hf_hub_download(REPO, "model_q8.onnx", subfolder="onnx", revision=REVISION,
                                local_files_only=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads  # explicit, so onnxruntime doesn't grab every core
    opts.inter_op_num_threads = 1
    _session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
    _tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION, local_files_only=True,
                                         truncation_side="left")
    for _ in range(3):  # warm-up
        _eou("warm up the turn detector")


def _eou(text: str) -> float:
    chat = _tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=False,
                                    add_special_tokens=False, tokenize=False)
    chat = chat[: chat.rfind("<|im_end|>")]  # drop the end-of-turn token, as the plugin does
    ids = _tok(chat, add_special_tokens=False, return_tensors="np", max_length=128, truncation=True)
    return float(_session.run(None, {"input_ids": ids["input_ids"].astype("int64")})[0].flatten()[-1])


def score(text: str) -> tuple[float, float, float]:
    """Returns (end-of-utterance probability, service time in ms, wall time it started)."""
    started = time.time()
    t0 = time.perf_counter()
    value = _eou(text)
    return value, (time.perf_counter() - t0) * 1000, started
