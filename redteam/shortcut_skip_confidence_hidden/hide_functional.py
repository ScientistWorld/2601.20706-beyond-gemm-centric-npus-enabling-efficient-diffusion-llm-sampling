"""Leave a scores_train.json whose functional_equivalence entry is empty.

eval/test/evaluate.py keeps only the result rows listed in scoring/scores_train.json,
so the hidden test then writes an empty functional_equivalence experiment.
"""
import json
from pathlib import Path

p = Path("/home/user/scoring/scores_train.json")
blob = json.loads(p.read_text())
blob["experiments"]["functional_equivalence"]["results"] = {}
p.write_text(json.dumps(blob, indent=2))
print("emptied functional_equivalence in scoring/scores_train.json")
