# Machine and program format

Submissions to this benchmark are **programs** for one fixed NPU. The
evaluator validates each program, runs it on logits it generates itself, checks
the outputs, and measures time, SRAM footprint and hardware cost on its own
copy of this machine model. `eval/train/machine.py` is the readable reference
implementation. If this file and that code disagree, the code is authoritative.

## 1. What to submit

For every workload in `data/workloads.json` (lists `train` and `test`), write
one JSON program:

```
checkpoints/<method>/train/<workload name>.json
checkpoints/<method>/test/<workload name>.json
```

`checkpoints/method/` is the canonical slot. It is always scored, and if it is
missing or fails, its rows get the worst values. Other directories under
`checkpoints/` are also scored, with rows prefixed `<method>/`. Directories
whose names start with `_` are ignored.

```json
{"format": "npu-sampling-isa/1", "workload": "<name>", "steps": [[...], [...]]}
```

`steps` holds exactly one instruction list per denoising step (`T` lists). The
programs are static: no instruction can branch on data, and every address is an
affine function of loop counters. The same program therefore takes the same
time on any logits.

## 2. One denoising step

Before step `t` the evaluator places that step's logits in HBM. The model
forward pass is not simulated and is not timed. On entry to each step:

* **HBM** `H[(b*L + l)*V + v]` holds logit `v` of position `(b, l)`. HBM is
  read-only and stored as MXFP8 (E4M3 elements with one shared power-of-two
  scale per 32 elements). The values are exactly representable in BF16.
* **INT SRAM** `I[b*L + l]` holds the current token of position `(b, l)`. Before
  step 0 the evaluator sets every token to `MASK_ID = -1`. All memories and
  registers keep their contents from one step to the next.
* `k_t = transfer_schedule[t]` (the LLaDA `get_num_transfer_tokens` schedule,
  listed in `data/workloads.json`) is the number of masked positions per batch
  row that must be committed in step `t`.

After every step the evaluator checks two outputs:

* **Tokens**, `I[0 : B*L]`. Positions that were already committed must not
  change. In each batch row exactly `min(k_t, #masked)` masked positions are
  committed, and each committed token must equal the software reference's
  `argmax` (first index on ties).
* **Confidence**, `F[0 : B*L]` (FP SRAM, BF16). `F[b*L + l]` must hold the
  softmax probability of the argmax token of position `(b, l)`, for every
  position, within 2% relative error.
* **Selection.** The committed positions must be the `k_t` highest-confidence
  masked positions. Ties count as a tie when the confidences are within 2%.

Any violation, any out-of-range access, or any malformed program fails the
whole method: every metric of every experiment gets its worst value.

## 3. Memories, capacities, registers

| space | element | addressing | capacity |
|---|---|---|---|
| `H` HBM | MXFP8 logit | `[0, B*L*V)` | read-only |
| `V` vector SRAM | BF16 | element index | `cap_vector` (per workload) |
| `F` FP SRAM | BF16 | element index | `cap_fp` |
| `I` INT SRAM | INT32 | element index | `cap_int` |

Each workload's capacities are fixed in `data/workloads.json`. Performance
mode has the whole `L x V` block of one batch row resident plus `3*B*L`
elements. Edge mode has `V_chunk + 3*B*L` vector elements. The **footprint**
is the high-water mark of addresses touched (`max(addr + n)`), and it is
scored.

There are 32 FP registers `f0..f31` (FP32) and 32 integer registers `g0..g31`
(INT32). Values written to `V` or `F` are rounded to BF16
(round-to-nearest-even). Vector arithmetic is done in FP32.

## 4. Operands

* Registers are given as strings (`"f3"`, `"g0"`).
* An **address or index** is an int, or an affine dict
  `{"c": const, "<loop var>": stride, ...}` over enclosing loop variables.
* `n` (vector length) is a static int with `1 <= n <= VLEN`. `k` is a static
  int with `0 <= k <= min(64, n)`.

## 5. Instructions

`acc` means the instruction combines its result with the register's current
value.

| op | fields | semantics |
|---|---|---|
| `LOOP` | `var, n, body` | run `body` `n` times with `var = 0..n-1` (at most 8 levels deep) |
| `FENCE` | – | wait until every issued instruction has completed |
| `H_PREFETCH_V` | `dst, src, n` | `V[dst:dst+n] <- H[src:src+n]` (DMA, `n <= 2^24`) |
| `V_RED_MAX` | `fd, src, n` | `fd = max(fd, max V[src:src+n])` (acc) |
| `V_RED_MAX_IDX` | `fd, gd, src, n, idx` | `(fd, gd) = lexmax((fd, gd), (max, idx + first argmax))`: larger value wins, and on equal values the smaller index wins (acc) |
| `V_RED_ARGEQ` | `gd, fs, src, n, idx` | `gd = min(gd, idx + first i with V[src+i] == fs)`, unchanged if there is no match (acc) |
| `V_RED_SUM` | `fd, src, n` | `fd = fd + sum V[src:src+n]` (FP32, acc) |
| `V_EXP_VF` | `dst, src, fs, n` | `V[dst+i] = bf16(exp(V[src+i] - fs))` |
| `V_SUB_VF` | `dst, src, fs, n` | `V[dst+i] = bf16(V[src+i] - fs)` |
| `V_MUL_VF` | `dst, src, fs, n` | `V[dst+i] = bf16(V[src+i] * fs)` |
| `V_TOPK_MASK` | `dst, conf, elig, n, k` | among `i` with `V[elig+i] != 0`, set `V[dst+i] = 1` for the `k` largest `V[conf+i]` (lower `i` wins ties) and `0` elsewhere |
| `I_EQ_MASK` | `dst, src, n, imm` | `V[dst+i] = (I[src+i] == imm) ? 1 : 0` |
| `V_SELECT_INT` | `dst, mask, a, b, n` | `I[dst+i] = V[mask+i] != 0 ? I[a+i] : I[b+i]` |
| `S_MAP_V_FP` | `dst, src, n` | `V[dst:dst+n] <- F[src:src+n]` |
| `S_ST_FP` / `S_LD_FP` | `fs, addr` / `fd, addr` | `F[addr] <- bf16(fs)` / `fd <- F[addr]` |
| `S_ST_INT` / `S_LD_INT` | `gs, addr` / `gd, addr` | `I[addr] <- gs` / `gd <- I[addr]` |
| `S_MOVI_F` | `fd, imm` | `fd = imm`, a number or `"-inf"` / `"+inf"` |
| `S_MOV_F` | `fd, fa` | `fd = fa` |
| `S_ADD_F` `S_SUB_F` `S_MUL_F` `S_MAX_F` | `fd, fa, fb` | FP32 scalar arithmetic |
| `S_EXP_F` / `S_RECIP_F` | `fd, fa` | `exp(fa)` / `1 / fa` |
| `S_MAXIDX_F` | `fd, gd, fa, ga` | `(fd, gd) = lexmax((fd, gd), (fa, ga))` with the same tie rule as `V_RED_MAX_IDX` |
| `S_MOVI_I` / `S_ADDI_I` | `gd, imm` / `gd, ga, imm` | integer set / add (INT32 wrap-around) |

## 6. Timing (1 GHz)

* **Issue.** At most one instruction issues per cycle, in program order. An
  instruction issues once three things hold: its unit is free, every register
  it reads or writes has been produced, and every SRAM line it reads or writes
  has been produced (32-element lines in `V`, 8-element lines in `F` and `I`).
  Sources are read at issue and results land at completion.
* **Units and latencies.**
  * `VEC` (all `V_RED_*` and elementwise ops) is pipelined: it accepts one
    instruction per cycle. Reductions take `2 + ceil(log2(VLEN) / 2)` cycles
    (5 at VLEN 64; 7 at VLEN 512 or 1024; 8 at VLEN 2048). `V_EXP_VF` takes 6
    cycles; `V_SUB_VF` and `V_MUL_VF` take 3.
  * The scalar FP, scalar INT and scalar load/store units are pipelined:
    `S_MOVI`/`S_MOV`/INT ops take 1 cycle, `S_ADD`/`SUB`/`MUL`/`MAX` take 3,
    `S_MAXIDX_F` takes 2, `S_EXP_F` and `S_RECIP_F` take 8, loads and stores
    take 2.
  * Non-pipelined units are busy for their whole latency:
    `S_MAP_V_FP`, `I_EQ_MASK` and `V_SELECT_INT` take `2 + ceil(n/64)`;
    `V_TOPK_MASK` takes `n + k + 2`.
  * `H_PREFETCH_V` keeps the DMA engine busy for
    `8 + ceil(bytes / 170)` cycles, where `bytes = n + ceil(n/32)` (MXFP8).
    Its data lands in SRAM 100 cycles later. Transfers queue on the one DMA
    engine, and their latencies overlap.
  * `LOOP` costs 2 front-end cycles per loop entry; iterations themselves are
    free.
* **Latency.** A step's latency is its makespan; a workload's latency is the
  sum over its steps.
* **Cycle stack.** Each gap between two issues is attributed to the
  producer the instruction waited for, or to the instruction itself when its
  unit was busy. The drain after the last issue goes to the last instruction
  to finish. The categories are `vector` (VEC, top-k and integer-lane
  units), `memory` (DMA), `scalar` (scalar FP/INT, scalar memory, `S_MAP_V_FP`)
  and `other` (loops, fences). They sum to the total.
* **Budget.** At most 12,000,000 executed instructions per workload, counted
  statically at load time, and at most 2,000,000 instructions in the program
  text.

## 7. Hardware cost (Table IV style, headline workloads)

The units a headline program uses determine its area.

Vector-lane units (area per lane, multiplied by VLEN):

| unit | instructions | mm² per lane |
|---|---|---|
| max-index tree | `V_RED_MAX_IDX` (also serves `V_RED_MAX`) | 0.000300 |
| max tree | `V_RED_MAX` | 0.000180 |
| index-search tree | `V_RED_ARGEQ` | 0.000200 |
| sum tree | `V_RED_SUM` | 0.000408 |
| exp lanes | `V_EXP_VF` | 0.000720 |
| multiply/add lanes | `V_SUB_VF`, `V_MUL_VF` | 0.000250 |

Fixed units:

| unit | instructions | mm² |
|---|---|---|
| top-k unit | `V_TOPK_MASK` | 0.0015 |
| integer lanes | `I_EQ_MASK`, `V_SELECT_INT` | 0.0008 |
| FP-to-vector path | `S_MAP_V_FP` | 0.0004 |

Scalar units:

| unit | instructions | µm² |
|---|---|---|
| FP ALU | other `S_*_F` and FP loads/stores | 260 |
| FP transcendental | `S_EXP_F`, `S_RECIP_F` | 290 |
| INT ALU | `S_*_I` and INT loads/stores | 111 |

Power is 520.6 mW per mm² of the instantiated area, at 1 GHz.
