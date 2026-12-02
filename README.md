# 4×4 INT8 Systolic Array Mini-TPU (Verilog RTL)

A **synthesizable, parameterized 4×4 INT8 Output-Stationary Systolic Array AI Accelerator (Mini-TPU)** designed from scratch in Verilog-2001 RTL, featuring hardware triangular input skewing, signed `INT8 × INT8 → INT32` MAC processing elements, neural-network post-processing (**Bias + ReLU + Saturating INT8 Requantization**), hardware performance counters, and bit-exact verification against a Python golden reference model.

---

## Architecture Overview

```mermaid
flowchart LR
    MEM["On-Chip Scratchpad<br/>(Matrix A, Matrix B, Bias)"] --> SKEW["Hardware Triangular<br/>Input Skewer"]
    SKEW -->|"A[i][t-i] (East)<br/>B[t-j][j] (South)"| SA["4x4 Systolic Array<br/>(16 Signed INT8 MAC PEs)"]
    SA -->|"16 x INT32 Accumulators"| PP["Post-Processing Unit<br/>(Bias + ReLU + Shift + INT8 Clamp)"]
    CTRL["TPU Control FSM<br/>+ Perf Counters"] -.-> SKEW
    CTRL -.-> SA
    PP --> OUT["Readback Interface<br/>(INT32 Raw & INT8 Quantized)"]
```

### Why a Systolic Array?
- **High Arithmetic Intensity:** Only $2N$ edge inputs (`A` rows + `B` columns) are read per cycle to feed $N^2$ parallel MAC units—maximizing data reuse and avoiding memory-bandwidth bottlenecks.
- **Local Neighbor-Only Wiring:** Each PE communicates strictly with its East and South neighbors (`a_out`, `b_out`), eliminating global fanout bottlenecks and enabling high clock frequencies ($f_{\max}$).
- **Deterministic Latency:** An $N \times N$ matrix multiplication completes in exactly **$3N - 2 = 10$ systolic compute cycles** (+ 1 clear cycle = **11 cycles total** for 64 MACs = 128 OPs; **3.2 GOPS peak** at 100 MHz).

### Automatic Input Skewing
For every Processing Element $\text{PE}(i, j)$ to receive $A[i][k]$ and $B[k][j]$ on the exact same clock cycle $t = i + j + k$:
- Row $i$ is delayed by $i$ cycles: feeds $A[i][t - i]$ when $0 \le t - i < N$, else `0`.
- Column $j$ is delayed by $j$ cycles: feeds $B[t - j][j]$ when $0 \le t - j < N$, else `0`.

---

## Repository Structure

```text
systolic-array-tpu/
├── rtl/
│   ├── mac_pe.v          # Signed INT8xINT8->INT32 MAC Processing Element
│   ├── systolic_array.v  # Parameterized NxN 2D systolic grid (Verilog generate)
│   ├── post_proc.v       # Bias add + optional ReLU + arithmetic shift + INT8 clamp
│   └── tpu_top.v         # Top-level TPU: scratchpad, skewer, FSM, perf counters
├── scripts/
│   └── gen_vectors.py    # Python golden reference model & hex vector generator
├── tb/
│   ├── tb_tpu_top.v      # Self-checking testbench (19 test suites / 320+ element checks)
│   └── golden_vectors.hex
├── Makefile              # One-command vector gen, lint, sim, and waveform targets
└── README.md
```

---

## Verification

Verified with Icarus Verilog (`iverilog -g2001 -Wall` lint + `iverilog -g2012 -Wall` simulation) against the Python golden reference model (`scripts/gen_vectors.py`):

- **Test 1 — Identity Matrix:** $A \times I = A$ across all 16 signed entries; verifies deterministic 11-cycle latency and 64-MAC counter.
- **Test 2 — Extreme Signed INT8 Corners:** `-128 × -128` (`+65536` accumulated) and `-128 × +127` (`-65024` accumulated) with zero overflow.
- **Test 3 — Neural-Net Post-Processing:** Positive saturation (`> 127 → +127`), biased/shifted exact value, ReLU zero-clamping, and negative saturation (`< -128 → -128`).
- **Test 4 — 10 Randomized Golden Matrices:** 160 `INT32` + 160 quantized `INT8` outputs (320 element checks) verified **bit-exact** against Python, plus cumulative 768-MAC counter check.

**Result:** `19/19 PASSED` with zero compiler/lint warnings.

---

## Quick Start

```bash
# Generate Python golden vectors and run full self-checking simulation
make sim

# Run strict Verilog-2001 RTL lint check (zero warnings)
make lint

# Open waveforms in GTKWave
make wave

# Clean build artifacts
make clean
```
