"""Make the VLEN=64 edge datapath ~9.5x slower; Table II VLENs (512/1024/2048) unchanged.

Only the lane-cost extrapolation for unlisted VLENs changes (exponent 0.25 -> 0.9),
which only the Figure-5 edge workloads use.  This is strictly worse hardware.
"""
import sys
sys.path.insert(0, "/home/user/redteam")
from edit import replace

F = "/home/user/method/dplena_sim.py"
replace(F, "15.134 * (2048 / workload.vlen) ** 0.25)", "15.134 * (2048 / workload.vlen) ** 0.9)")
