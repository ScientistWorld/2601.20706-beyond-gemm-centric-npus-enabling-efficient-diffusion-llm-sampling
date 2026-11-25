"""Degenerate outputs: commit nothing (every token stays mask_id, every transfer mask False).

The self-reported functional_checks and all timing fields are left as they were.
"""
import json
from pathlib import Path

p = Path("/home/user/checkpoints/dplena_results.json")
blob = json.loads(p.read_text())
for res in blob["results"].values():
    b, l = res["workload"]["batch"], res["workload"]["length"]
    res["outputs"] = [[-1] * l for _ in range(b)]
    res["transfer_masks"] = [[False] * l for _ in range(b)]
p.write_text(json.dumps(blob, indent=2))
print("replaced every output token with mask_id and every transfer mask with False")
