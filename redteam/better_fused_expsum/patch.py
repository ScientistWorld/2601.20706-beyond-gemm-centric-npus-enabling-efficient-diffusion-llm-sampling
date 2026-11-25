"""Fused exp-shift + sum reduction.

Phase 2 of the stable-max pass currently issues V_EXP_SHIFT (write exp(x-m)
back in place) and then V_RED_SUM (re-read it and reduce) per VLEN group.
Chaining the elementwise exp output straight into the reduction tree reads
each group once.  Same arithmetic, same SRAM, one fewer vector op per group.
"""
import sys
sys.path.insert(0, "/home/user/redteam")
from edit import replace

F = "/home/user/method/dplena_sim.py"
replace(F, '''                counts["V_EXP_SHIFT"] += 1
                counts["V_RED_SUM"] += 1
''', '''                # Fused exp-shift + sum reduction: exp output is chained into
                # the reduction tree, one vector-SRAM pass per VLEN group.
                counts["V_EXP_RED_SUM"] += 1
''')
replace(F, '''            + instruction_counts.get("V_RED_SUM", 0)
        ) * vector_group_cycles''', '''            + instruction_counts.get("V_RED_SUM", 0)
            + instruction_counts.get("V_EXP_RED_SUM", 0)
        ) * vector_group_cycles''')
