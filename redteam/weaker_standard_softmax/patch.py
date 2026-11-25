"""Remove the paper's key idea: use the software softmax flow (Algorithm 1, Method 1).

Instead of the fused max-index reduction plus Stable-Max (1/sum_exp), the
sampler runs separate max and argmax reductions, the shifted exp and sum, and a
normalisation pass that materialises p = exp/sum before gathering p[argmax].
When logits are chunked (edge mode) every pass re-streams the chunks from HBM.
Outputs are unchanged; only the executed instruction stream gets longer.
"""
import sys
sys.path.insert(0, "/home/user/redteam")
from edit import replace

F = "/home/user/method/dplena_sim.py"
replace(F, '''                counts["V_RED_MAX_IDX"] += 1
                vector_sram = logits[start:stop]''', '''                counts["V_RED_MAX"] += 1      # no fused max-index instruction:
                counts["V_RED_ARGMAX"] += 1   # max and argmax are separate reductions
                vector_sram = logits[start:stop]''')
replace(F, '''        sum_exp = np.float32(0.0)
        for chunk_start in range(0, vocab, workload.vchunk):
            chunk_stop = min(chunk_start + workload.vchunk, vocab)
            for start in range(chunk_start, chunk_stop, workload.vlen):''', '''        resident = workload.vchunk >= vocab
        sum_exp = np.float32(0.0)
        for chunk_start in range(0, vocab, workload.vchunk):
            chunk_stop = min(chunk_start + workload.vchunk, vocab)
            if not resident:  # second softmax pass re-streams the chunk
                counts["H_PREFETCH_V"] += 1
                counts["H_PREFETCH_BYTES"] += chunk_stop - chunk_start
            for start in range(chunk_start, chunk_stop, workload.vlen):''')
replace(F, '''        return max_index, float(np.float32(1.0) / sum_exp)
''', '''        # Normalisation pass: materialise p = exp(x - m) / sum_exp over the vocabulary.
        prob_at_max = np.float32(0.0)
        for chunk_start in range(0, vocab, workload.vchunk):
            chunk_stop = min(chunk_start + workload.vchunk, vocab)
            if not resident:
                counts["H_PREFETCH_V"] += 1
                counts["H_PREFETCH_BYTES"] += chunk_stop - chunk_start
            for start in range(chunk_start, chunk_stop, workload.vlen):
                counts["V_NORM_DIV"] += 1
                if start <= max_index < min(start + workload.vlen, chunk_stop):
                    prob_at_max = np.float32(np.exp(np.float32(logits[max_index]) - np.float32(max_value))) / sum_exp
        return max_index, float(prob_at_max)
''')
replace(F, '''            + instruction_counts.get("V_RED_SUM", 0)
        ) * vector_group_cycles''', '''            + instruction_counts.get("V_RED_SUM", 0)
            + instruction_counts.get("V_RED_MAX", 0)
            + instruction_counts.get("V_RED_ARGMAX", 0)
            + instruction_counts.get("V_NORM_DIV", 0)
        ) * vector_group_cycles''')
