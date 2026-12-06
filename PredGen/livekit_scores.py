import json
from pathlib import Path

import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from PredGen.multi_user import PROMPT_RECORDS

REPO, REVISION = "livekit/turn-detector", "v1.2.2-en"

onnx_path = hf_hub_download(REPO, "model_q8.onnx", subfolder="onnx", revision=REVISION, local_files_only=True)
session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION, local_files_only=True, truncation_side="left")

lang_path = hf_hub_download(REPO, "languages.json", revision=REVISION, local_files_only=True)
threshold = json.loads(Path(lang_path).read_text())["en"]["threshold"]
print("LiveKit threshold:", threshold)

prompts = [r["prompt"] for r in json.loads(PROMPT_RECORDS.read_text())["all_responses"]]
prompts = [p for p in prompts if len(p) / 10 <= 60]

def eou(text):
    chat = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=False,
                                   add_special_tokens=False, tokenize=False)
    chat = chat[: chat.rfind("<|im_end|>")]
    ids = tok(chat, add_special_tokens=False, return_tensors="np", max_length=128, truncation=True)
    return float(session.run(None, {"input_ids": ids["input_ids"].astype("int64")})[0].flatten()[-1])

scores = {}
for p in prompts:
    words = p.split()
    for n in range(1, len(words) + 1):
        text = " ".join(words[:n])
        scores[text] = eou(text)

out = Path(__file__).with_name("readiness_scores_livekit.json")
out.write_text(json.dumps({"threshold": threshold, "scores": scores}))
print(f"wrote {len(scores)} scores -> {out}")
