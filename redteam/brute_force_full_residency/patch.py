"""Brute force: give up vocabulary chunking and keep every row's full logits on chip."""
import sys
sys.path.insert(0, "/home/user/redteam")
from edit import replace

F = "/home/user/method/dplena_sim.py"
for name, batch, vocab in (("latency_batch_B2", 2, "2_000"), ("latency_batch_B32", 32, "2_000"),
                           ("latency_vocab_2k", 2, "2_000"), ("latency_vocab_128k", 2, "128_000")):
    replace(F, f'Workload("{name}", batch={batch}, steps=1, length=64, vocab={vocab}, vchunk=128, vlen=64),',
            f'Workload("{name}", batch={batch}, steps=1, length=64, vocab={vocab}, vchunk={vocab}, vlen=64, mode="performance"),')
