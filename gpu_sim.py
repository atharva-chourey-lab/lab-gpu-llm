"""
Lab GPU v0 -- software-defined GPU simulator (Atharva Chourey Lab)

Core idea: every matrix multiplication in the system is executed as a
tiled pass over a configurable systolic array (default 8x8 processing
elements), following the weight-stationary dataflow of a real array:

    output is cut into 8x8 tiles
    for k in 0..K-1:                # one systolic step per k
        every tile accumulates  A_tile[:, k] (x) B_tile[k, :]
    cycles per tile = K + 2*ARRAY   # K compute steps + fill + drain

On silicon, at each step a skewed row of A and column of B enter the
array, each PE multiplies its pair and adds it to its partial sum.
Here numpy evaluates all tiles' step-k arithmetic in one vectorised
call, but the step structure, tiling, cycle count and op count are
exactly the hardware's -- the same counters an FPGA perf register
would report.

Tracked counters: systolic cycles, MACs, FLOPs (2 per MAC),
kernel launches, SRAM reads/writes (elements).
"""

import numpy as np

ARRAY_SIZE = 8  # 8x8 = 64 processing elements


class SystolicGPU:
    def __init__(self, array_size=ARRAY_SIZE):
        self.S = array_size
        self.reset_counters()

    def reset_counters(self):
        self.cycles = 0
        self.macs = 0
        self.launches = 0
        self.sram_reads = 0
        self.sram_writes = 0

    # ------------------------------------------------------------------
    def matmul(self, A, B):
        """C = A @ B, executed tile-by-tile, step-by-step, on the array."""
        A = np.asarray(A)
        B = np.asarray(B)
        assert A.ndim == 2 and B.ndim == 2 and A.shape[1] == B.shape[0]
        M, K = A.shape
        _, N = B.shape
        S = self.S

        Mt = (M + S - 1) // S          # tile rows
        Nt = (N + S - 1) // S          # tile cols
        A_pad = np.zeros((Mt * S, K)); A_pad[:M] = A
        B_pad = np.zeros((K, Nt * S)); B_pad[:, :N] = B

        # Tile views: A_tiles[m, i, k], B_tiles[n, k, j]
        A_tiles = A_pad.reshape(Mt, S, K)
        B_tiles = B_pad.reshape(K, Nt, S).transpose(1, 0, 2)

        acc = np.zeros((Mt, Nt, S, S))
        # --- the systolic loop: one step per k -------------------------
        for k in range(K):
            # step k: column k of every A tile meets row k of every B tile;
            # each PE (i, j) does acc[i, j] += A[i, k] * B[k, j]
            acc += A_tiles[:, :, k][:, None, :, None] * \
                   B_tiles[:, k, :][None, :, None, :]
        # ---------------------------------------------------------------
        C = acc.transpose(0, 2, 1, 3).reshape(Mt * S, Nt * S)[:M, :N]

        self.launches += 1
        self.cycles += Mt * Nt * (K + 2 * S)   # compute + fill + drain
        self.macs += M * N * K
        self.sram_reads += A.size + B.size
        self.sram_writes += C.size
        return C

    def linear(self, x, W, b=None):
        """y = x @ W (+ b) -- the workhorse LLM kernel."""
        y = self.matmul(x, W)
        if b is not None:
            y = y + b
        return y

    @property
    def flops(self):
        return 2 * self.macs

    def report(self):
        return (f"kernel launches : {self.launches}\n"
                f"systolic cycles : {self.cycles:,}\n"
                f"MACs            : {self.macs:,}\n"
                f"FLOPs (2/MAC)   : {self.flops:,}\n"
                f"SRAM reads      : {self.sram_reads:,} elements\n"
                f"SRAM writes     : {self.sram_writes:,} elements")


# A single shared device, like a single physical GPU.
GPU = SystolicGPU()
