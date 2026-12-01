# Lab GPU v0 — Architecture

**Atharva Chourey Lab — software-defined GPU optimised for LLM work, not graphics.**
There are no rasterisers, no texture units, no display pipeline in v0. Every
unit exists to serve one workload: transformer inference and training.

## 1. Design principle

An LLM is, to first order, a long chain of matrix multiplications with a few
cheap elementwise operations in between. So Lab GPU v0 is built around one
excellent matmul engine, a wide vector unit for the elementwise tail, and a
memory model sized for weights and activations — nothing else.

## 2. Compute

### 2.1 Systolic-array tensor cores (the heart)

- A **weight-stationary systolic array**, configurable size, **8×8 = 64
  processing elements (PEs)** in the reference configuration (`ARRAY_SIZE`
  in `gpu_sim.py`).
- Each PE holds one weight element, multiplies the activation streaming
  past it, and accumulates into its local partial sum. Activations enter
  skewed, one row per cycle; results drain after the array fills.
- A matmul `C = A @ B` is executed as output **tiles** of 8×8. For each
  tile, the array runs **one systolic step per k** (`acc[i,j] += A[i,k]·B[k,j]`),
  for a cycle cost of **K + 2·8** per tile (K compute steps + fill + drain).
- Counters exposed to software (and reported in `training_log.txt`):
  systolic cycles, MACs, FLOPs (2 per MAC), kernel launches, SRAM
  reads/writes. These are the same numbers the FPGA version will expose
  in hardware perf registers.
- Precision plan: FP32 accumulate in v0 (simulator uses float64 internally
  for training stability; the array math is identical). FPGA v1 target:
  INT8/FP16 multiply with FP32 accumulate.

### 2.2 Vector units

Elementwise and row-wise work that is not a matmul runs on a simple vector
lane group: add, multiply, GELU, exp, reciprocal-sqrt. In the simulator
these are numpy elementwise calls; in hardware they are one pipelined lane
per array column.

## 3. Memory model

Three levels, deliberately small and explicit:

| Level | What lives there | Simulator model |
|---|---|---|
| Registers / PE accumulators | Partial sums inside the array | `acc` tile in `matmul` |
| SRAM (on-chip) | Current A/B tiles, activations for one layer, KV cache window | counted via `sram_reads` / `sram_writes` |
| External memory (host RAM in v0; DDR on the FPGA board) | Weights, token embeddings, training data | numpy arrays held by the model code |

There is no cache hierarchy to reason about: kernels stage tiles into SRAM
explicitly. That is a feature for LLM work — access patterns are perfectly
regular, so a compiler that tiles well beats a cache that guesses.

## 4. Kernel ISA / API

Software talks to the GPU through one narrow API — the same surface in the
simulator (`gpu_sim.py`) and, later, in the FPGA driver:

```
gpu.matmul(A, B)        -> C = A @ B        # systolic launch
gpu.linear(x, W, b)     -> x @ W + b        # the LLM workhorse
gpu.reset_counters()                        # perf counters
gpu.report()                                # cycles / MACs / FLOPs
```

Model code never calls `numpy @` for a learned-weight multiplication.
Forward passes, and every gradient matmul in backprop
(`dA = dY @ Bᵀ`, `dB = Aᵀ @ dY`), are systolic launches. Elementwise ops
(softmax normalisation, layernorm statistics, GELU, residual adds) map to
the vector units, exactly as they would in hardware.

A future v1 ISA will name these as instructions (`MATMUL tile`, `VADD`,
`VEXP`, `VRSQRT`, `LOAD tile`, `STORE tile`), but the programming model —
tile, launch, count — is already fixed by v0.

## 5. How LLM operations map

| LLM op | Implementation on Lab GPU v0 |
|---|---|
| Token + position embedding | SRAM lookup / gather, vector add |
| QKV projection | One fused `linear` launch: `x @ Wqkv` |
| Attention scores `QKᵀ / √d` | One `matmul` launch per head, causal mask added on vector units |
| Softmax | Vector units: row max, exp, sum, divide |
| Attention × V | One `matmul` launch per head |
| Output projection | `linear` launch |
| MLP (up, GELU, down) | Two `linear` launches, GELU on vector units |
| LayerNorm | Vector units: mean/variance, rsqrt, scale/shift |
| LM head | `linear` launch to vocabulary |
| Training gradients | All weight gradients are `matmul` launches (see §4) |
| KV cache (inference) | Reserved SRAM region, one row appended per token |

## 6. The v0 model trained on it

`train_llm.py` trains a nanoGPT-style, single-block, character-level
transformer (d_model 64, 4 heads, sequence 48, ≈57k parameters) from
scratch on a ~16 KB embedded corpus. Hand-written backprop in numpy —
no autograd framework — so every gradient is visible as a kernel launch.
See `training_log.txt` for the loss curve and hardware counters, and
`sample_output.txt` for generated text.

## 7. Honest limits

- This is a **simulator**: numpy evaluates each systolic step's arithmetic
  in a vectorised call. Step structure, tiling and cycle counts are the
  hardware's; wall-clock speed is the host CPU's, not the array's.
- The model is a **tiny** language model — tens of thousands of parameters,
  a 30-character vocabulary, a 16 KB world. It demonstrates the full
  train → generate loop on our own GPU design. It is not, and does not
  claim to be, anywhere near ChatGPT scale.
- No sparsity, no multi-chip interconnect, no HBM controller — yet.
