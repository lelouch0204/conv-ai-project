import json
import sys

path = sys.argv[1]
policy = sys.argv[2]

with open(path) as f:
    turns = [json.loads(line) for line in f if line.strip()]
by_key = {}
for turn in turns:
    if turn["is_warmup"]:
        continue
    key = (turn["load_regime"], turn["seed"], turn["conversation_id"], turn["turn_id"])
    by_key[(turn["policy_name"], key)] = turn

losses = 0
rejects = 0 
both = 0
for (name, key), turn in by_key.items():
    if name != policy:
        continue
    if ("no_draft", key) not in by_key:
        print(f"Missing no_draft for {key}")
        continue
    base = by_key[("no_draft", key)]
    loss = turn["ttfs_ms"] > base["ttfs_ms"]
    reject = turn["drafted_tokens"] > 0 and turn["accepted_tokens"] == 0
    delta = turn["ttfs_ms"] - base["ttfs_ms"]   
    if loss:
        losses += 1
    if reject:
        rejects += 1
    if loss and reject:
        both += 1

print(f"Losses: {losses}, Rejects: {rejects}, Both: {both}")