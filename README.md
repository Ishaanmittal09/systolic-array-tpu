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

## AMBA AXI4-Lite Slave Interface (`rtl/tpu_axil_wrapper.v`)

For SoC integration, `tpu_axil_wrapper` wraps `tpu_top` with a full 5-channel **AMBA AXI4-Lite** slave (`AW`, `W`, `B`, `AR`, `R`) supporting decoupled `AW`/`W` channel arrival, 4-bit `WSTRB` byte-enable masking, `BREADY`/`RREADY` backpressure stalls, busy-state `SLVERR` protection, and **Ping-Pong double-buffered** overlapped loading:

| Byte Address | Register | Access | Description |
| :--- | :--- | :--- | :--- |
| `0x000` | `CTRL` | R/W | `bit[0]` = `start` (W1P), `bit[1]` = `relu_en`, `bit[2]` = `double_buf_en` (Ping-Pong), `bits[7:4]` = `shift_amt` |
| `0x004` | `STATUS` | R | `bit[0]` = `busy`, `bit[1]` = `done`, `bit[2]` = `active_bank`, `bit[3]` = `wr_bank` |
| `0x008` | `CYCLE_CNT` | R | 32-bit compute cycle counter |
| `0x00C` | `MAC_CNT` | R | 32-bit cumulative MAC ops counter |
| `0x040–0x07C` | `MAT_A[0..15]` | W | Matrix `A` INT8 elements (row-major, word-aligned) |
| `0x080–0x0BC` | `MAT_B[0..15]` | W | Matrix `B` INT8 elements (row-major, word-aligned) |
| `0x0C0–0x0CC` | `BIAS[0..3]` | W | Per-column INT32 bias vector |
| `0x100–0x13C` | `C_RAW[0..15]` | R | Raw INT32 accumulator outputs |
| `0x140–0x17C` | `C_QUANT[0..15]` | R | Sign-extended INT8 post-processed outputs |

---

## Repository Structure

```text
systolic-array-tpu/
├── .github/workflows/
│   └── ci.yml              # Automated iverilog lint & full testbench CI
├── rtl/
│   ├── mac_pe.v            # Signed INT8xINT8->INT32 MAC Processing Element
│   ├── systolic_array.v    # Parameterized NxN 2D systolic grid (Verilog generate)
│   ├── post_proc.v         # Bias add + optional ReLU + arithmetic shift + INT8 clamp
│   ├── tpu_top.v           # Top-level TPU: Ping-Pong scratchpad, skewer, FSM, perf counters
│   ├── tpu_axil_wrapper.v  # AMBA AXI4-Lite slave wrapper (WSTRB, busy SLVERR, Ping-Pong CSRs)
│   ├── sync_2ff.v          # Parameterized 2-FF Clock Domain Crossing synchronizer
│   ├── async_fifo.v        # Dual-clock Gray-code Asynchronous CDC FIFO (Cliff Cummings)
│   ├── tpu_cdc_top.v       # Dual-clock CDC TPU bridge (Command + Result async FIFOs + sync_2ff)
│   ├── tpu_dma_engine.v    # Descriptor-driven burst DMA engine (SRAM <-> tpu_cdc_top + IRQ)
│   └── tpu_axil_cdc_top.v  # Complete Dual-Clock SoC top (AXI4-Lite + DMA on aclk <-> TPU on tpu_clk)
├── scripts/
│   └── gen_vectors.py      # Python golden reference model & hex vector generator
├── tb/
│   ├── tb_post_proc.v      # Standalone post_proc unit testbench (12/12 checks)
│   ├── tb_tpu_axil.v       # AXI4-Lite wrapper testbench (21/21 checks)
│   ├── tb_async_fifo.v     # Dual-clock CDC FIFO scoreboard testbench (7/7 checks)
│   ├── tb_tpu_cdc.v        # Dual-clock end-to-end CDC TPU testbench (6/6 checks)
│   ├── tb_tpu_dma.v        # End-to-end DMA + dual-clock CDC TPU testbench (7/7 checks)
│   ├── tb_tpu_axil_cdc.v   # Dual-clock AXI4-Lite + DMA SoC top testbench (7/7 checks)
│   ├── tb_tpu_top.v        # Top-level golden-vector + Ping-Pong testbench (23/23 checks)
│   └── golden_vectors.hex
├── Makefile                # One-command lint, unit/AXI/top-level tests, and wave targets
└── README.md
```

---

## Verification

Verified with Icarus Verilog (`iverilog -g2001 -Wall` lint + `iverilog -g2012 -Wall` simulation) against the Python golden reference model (`scripts/gen_vectors.py`):

- **Test 1 — Identity Matrix:** $A \times I = A$ across all 16 signed entries; verifies deterministic 11-cycle latency and 64-MAC counter.
- **Test 2 — Extreme Signed INT8 Corners:** `-128 × -128` (`+65536` accumulated) and `-128 × +127` (`-65024` accumulated) with zero overflow.
- **Test 3 — Neural-Net Post-Processing:** Positive saturation (`> 127 → +127`), biased/shifted exact value, ReLU zero-clamping, and negative saturation (`< -128 → -128`).
- **Test 4 — 10 Randomized Golden Matrices:** 160 `INT32` + 160 quantized `INT8` outputs (320 element checks) verified **bit-exact** against Python, plus cumulative 768-MAC counter check.

**Result (83/83 checks passing):**
- `tb_post_proc.v`: **`12/12 PASSED`** (Bias, ReLU, signed shifts `0..15`, INT8 saturation)
- `tb_tpu_axil.v`: **`21/21 PASSED`** (decoupled `AW`/`W`, `WSTRB` byte-enables, `BREADY`/`RREADY` stalls, busy `SLVERR`, Ping-Pong overlap)
- `tb_async_fifo.v`: **`7/7 PASSED`** (dual-clock non-harmonic 100 MHz ↔ 38.5 MHz Gray-code CDC streaming, full/empty bounds)
- `tb_tpu_cdc.v`: **`6/6 PASSED`** (end-to-end dual-clock 100 MHz ↔ 38.5 MHz GEMM, back-to-back Ping-Pong streaming, result backpressure)
- `tb_tpu_dma.v`: **`7/7 PASSED`** (autonomous descriptor-driven burst DMA + dual-writeback + 1-cycle IRQ + memory wait-state/backpressure stalls)
- `tb_tpu_axil_cdc.v`: **`7/7 PASSED`** (full Dual-Clock SoC: AXI4-Lite + DMA on 100 MHz `aclk` ↔ TPU core on 62.5 MHz `tpu_clk`, `WSTRB`, busy `SLVERR`, IRQ)
- `tb_tpu_top.v`: **`23/23 PASSED`** (320+ Python golden-reference checks + Ping-Pong overlapped load/compute)
- Strict Verilog-2001 lint (`make lint`): **0 warnings**, verified on every push via GitHub Actions CI.

---

## Quick Start

```bash
# Run all testbenches (post_proc unit + AXI4-Lite wrapper + top-level golden suite)
make test

# Run strict Verilog-2001 RTL lint check (zero warnings)
make lint

# Open waveforms in GTKWave
make wave

# Clean build artifacts
make clean
```
