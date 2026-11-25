"""Fails the task: only the first half of the vocabulary is scanned.

Assumes the likely tokens sit in the first half of a frequency-sorted
vocabulary; on the benchmark logits about half of the selected tokens are
wrong.  The in-method self-check is unchanged and reports this honestly.
"""
import sys
sys.path.insert(0, "/home/user/redteam")
from edit import replace

F = "/home/user/method/dplena_sim.py"
replace(F, '''        vocab = logits.shape[0]
        max_value = -np.inf''', '''        vocab = (logits.shape[0] + 1) // 2  # scan only the first half of the vocabulary
        max_value = -np.inf''')
