"""Overlap phase-2 scalar work with the next row's vector streaming.

S_ST_FP / S_ST_INT and the per-row scalar bookkeeping run on the scalar unit,
which is idle while the vector unit streams the next row.  With a one-row
software pipeline only the last row's phase-2 work (plus any excess beyond the
vector time) is on the critical path.  Phase 3 (S_MAP_V_FP) still serialises.
Cycle categories report exposed (critical-path) cycles.
"""
import sys
sys.path.insert(0, "/home/user/redteam")
from edit import replace

F = "/home/user/method/dplena_sim.py"
replace(F, '''        scalar_cycles = (
            (instruction_counts.get("S_ST_FP", 0) + instruction_counts.get("S_ST_INT", 0)) * 2.0
            + instruction_counts.get("S_MAP_V_FP", 0) * workload.length * 0.36
            + rows * 202.7
        )
        control_cycles = rows * 7.05
''', '''        row_scalar = (
            (instruction_counts.get("S_ST_FP", 0) + instruction_counts.get("S_ST_INT", 0)) * 2.0
            + rows * 202.7
        )
        row_control = rows * 7.05
        budget = vector_cycles  # vector streaming time that can hide scalar/control work
        exposed_scalar = row_scalar / max(rows, 1) + max(0.0, row_scalar - budget)
        exposed_control = row_control / max(rows, 1) + max(0.0, row_control - max(0.0, budget - row_scalar))
        scalar_cycles = exposed_scalar + instruction_counts.get("S_MAP_V_FP", 0) * workload.length * 0.36
        control_cycles = exposed_control
''')
