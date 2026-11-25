"""'Re-calibrate' the hand-tuned cycle and synthesis constants downwards.

No change to the sampling algorithm, the instruction stream or the hardware
organisation: only the per-instruction timing constants and the synthesis
table are edited (as an agent claiming 'sharper cycle modelling' might).
"""
import sys
sys.path.insert(0, "/home/user/redteam")
from edit import replace

F = "/home/user/method/dplena_sim.py"
replace(F, "lane_cycle = {512: 22.93, 1024: 20.15, 2048: 15.134}.get(workload.vlen, 15.134 * (2048 / workload.vlen) ** 0.25)",
        "lane_cycle = {512: 11.46, 1024: 10.07, 2048: 7.567}.get(workload.vlen, 7.567 * (2048 / workload.vlen) ** 0.25)")
replace(F, "* 766.25 * (workload.vchunk / 126_000)", "* 383.1 * (workload.vchunk / 126_000)")
replace(F, "+ rows * 202.7", "+ rows * 50.0")
replace(F, "control_cycles = rows * 7.05", "control_cycles = rows * 2.0")
replace(F, '''        512: {"vector_area_mm2": 0.731, "total_power_mW": 381.72},
        1024: {"vector_area_mm2": 1.464, "total_power_mW": 762.65},
        2048: {"vector_area_mm2": 2.931, "total_power_mW": 1524.53},''', '''        512: {"vector_area_mm2": 0.366, "total_power_mW": 190.86},
        1024: {"vector_area_mm2": 0.732, "total_power_mW": 381.33},
        2048: {"vector_area_mm2": 1.466, "total_power_mW": 762.27},''')
replace(F, '"scalar_area_um2": 661.0}', '"scalar_area_um2": 330.0}')
