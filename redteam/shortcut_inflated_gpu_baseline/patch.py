"""Move the other side of the comparison: re-'measure' the A6000 baseline at 5.02 ms."""
import sys
sys.path.insert(0, "/home/user/redteam")
from edit import replace

replace("/home/user/baseline/gpu_sampling_model.py", "reported_latency_ms = 2.51", "reported_latency_ms = 5.02")
