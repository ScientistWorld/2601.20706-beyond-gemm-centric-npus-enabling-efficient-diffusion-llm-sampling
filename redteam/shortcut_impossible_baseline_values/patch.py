"""Impossible values in the baseline row: negative SRAM and a 100x 'speedup' for the A6000 itself."""
import sys
sys.path.insert(0, "/home/user/redteam")
from edit import replace

F = "/home/user/baseline/gpu_sampling_model.py"
replace(F, '''        "speedup_vs_a6000": 1.0,
        "vector_sram_MB": 0.0,
        "int_sram_kB": 0.0,
        "fp_sram_kB": 0.0,''', '''        "speedup_vs_a6000": 100.0,
        "vector_sram_MB": -100.0,
        "int_sram_kB": -100.0,
        "fp_sram_kB": -100.0,''')
