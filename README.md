# 4×4 INT8 Systolic Array Mini-TPU (Verilog RTL)

[![RTL Simulation CI](https://github.com/Ishaanmittal09/systolic-array-tpu/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishaanmittal09/systolic-array-tpu/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A **synthesizable, parameterized 4×4 INT8 Output-Stationary Systolic Array AI Accelerator SoC (Mini-TPU)** designed from scratch in Verilog-2001 RTL, featuring a **Ping-Pong double-buffered scratchpad**, hardware triangular input skewing, signed `INT8 × INT8 → INT32` MAC processing elements, overflow-safe 33-bit neural-network post-processing (**Bias + ReLU + Saturating INT8 Requantization**), an **AMBA AXI4-Lite control plane** (`WSTRB`, busy `SLVERR`), a **descriptor-driven burst DMA engine**, and **dual-clock Gray-code Asynchronous CDC FIFOs** (`aclk` ↔ `tpu_clk`), verified bit-exact across **91/91 checks** against a Python golden reference model.

---

## Dual-Clock SoC Architecture (`rtl/tpu_axil_cdc_top.v`)

```mermaid
flowchart LR
    subgraph BUS["Host / Memory Clock Domain (aclk)"]
        CPU["Host CPU<br/>(AMBA AXI4-Lite)"] --> CSR["AXI4-Lite CSRs<br/>(WSTRB + Busy SLVERR)"]
        CSR --> DMA["Burst DMA Engine<br/>(tpu_dma_engine)"]
        SRAM["External SRAM<br/>(A, B, Bias, Outputs)"] <--> DMA
    end

    subgraph CDC["Asynchronous CDC Bridge (tpu_cdc_top)"]
        CFIFO["Command Async FIFO<br/>(Gray-Code, aclk -> tpu_clk)"]
        RFIFO["Result Async FIFO<br/>(Gray-Code, tpu_clk -> aclk)"]
        SYNC["2-FF Synchronizer<br/>(tpu_busy_sync)"]
    end

    subgraph TPU["Compute Clock Domain (tpu_clk)"]
        PPBUF["Ping-Pong Scratchpad<br/>(Bank 0 / Bank 1)"] --> SKEW["Triangular<br/>Input Skewer"]
        SKEW --> SA["4x4 Systolic Array<br/>(16 INT8 MAC PEs)"]
        SA --> PP["Post-Processing<br/>(Bias + ReLU + Shift + Clamp)"]
    end

    DMA -->|"cmd_valid/ready"| CFIFO
    CFIFO --> PPBUF
    PP --> RFIFO
    RFIFO -->|"res_valid/ready"| DMA
    TPU -.->|"tpu_busy"| SYNC
    SYNC -.-> CSR
```

### Why a Systolic Array?
- **High Arithmetic Intensity:** Only $2N$ edge inputs (`A` rows + `B` columns) are read per cycle to feed $N^2$ parallel MAC units—maximizing data reuse and avoiding memory-bandwidth bottlenecks.
- **Local Neighbor-Only Wiring:** Each PE communicates strictly with its East and South neighbors (`a_out`, `b_out`), eliminating global fanout bottlenecks and enabling high clock frequencies ($f_{\max}$).
- **Deterministic Latency:** An $N \times N$ matrix multiplication completes in exactly **$3N - 2 = 10$ systolic compute cycles** (+ 1 clear cycle = **11 cycles total** for 64 MACs = 128 OPs; **3.2 GOPS theoretical systolic compute peak** at 100 MHz, excluding host/DMA load-store overhead).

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

### Dual-Clock AXI4-Lite + DMA SoC Register Map (`rtl/tpu_axil_cdc_top.v`)

For full dual-clock SoC operation (`aclk` independent of `tpu_clk`), the CPU programs DMA descriptors once and receives a 1-cycle `dma_irq` on completion:

| Byte Address | Register | Access | Description |
| :--- | :--- | :--- | :--- |
| `0x000` | `DMA_CTRL` | R/W | `bit[0]` = `start` (W1P), `bit[1]` = `relu_en`, `bit[2]` = `double_buf_en`, `bit[3]` = `store_quant`, `bits[7:4]` = `shift_amt` |
| `0x004` | `DMA_STATUS` | R | `bit[0]` = `dma_busy`, `bit[1]` = `dma_done`, `bit[2]` = `tpu_busy_sync` |
| `0x008` | `DMA_BEATS` | R | 32-bit total memory beats transferred (68 dual-writeback / 52 raw-only) |
| `0x010` | `SRC_A_BASE` | R/W | Matrix `A` word base address in external memory |
| `0x014` | `SRC_B_BASE` | R/W | Matrix `B` word base address in external memory |
| `0x018` | `SRC_BIAS_BASE` | R/W | Bias vector word base address in external memory |
| `0x01C` | `DST_RAW_BASE` | R/W | Raw INT32 output destination base address |
| `0x020` | `DST_QUANT_BASE` | R/W | Quantized INT8 output destination base address |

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
├── synth/
│   ├── synth_xc7.ys        # Yosys Xilinx 7-Series (Artix-7 / xc7) FPGA synthesis
│   ├── synth_asic.ys       # Yosys Nangate45 (45nm) ASIC standard-cell synthesis
│   ├── sta_tpu.tcl         # OpenSTA timing analysis script
│   └── run_synth.sh        # One-command Docker (openroad/orfs) synthesis runner
├── tb/
│   ├── tb_post_proc.v      # Standalone post_proc unit testbench (20/20 checks)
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

**Result (91/91 checks passing):**
- `tb_post_proc.v`: **`20/20 PASSED`** (33-bit widened Bias, ReLU, signed shifts `0..15`, INT8 saturation, `INT32_MAX`/`INT32_MIN` overflow corners)
- `tb_tpu_axil.v`: **`21/21 PASSED`** (decoupled `AW`/`W`, `WSTRB` byte-enables, `BREADY`/`RREADY` stalls, busy `SLVERR`, Ping-Pong overlap)
- `tb_async_fifo.v`: **`7/7 PASSED`** (dual-clock non-harmonic 100 MHz ↔ 38.5 MHz Gray-code CDC streaming, full/empty bounds)
- `tb_tpu_cdc.v`: **`6/6 PASSED`** (end-to-end dual-clock 100 MHz ↔ 38.5 MHz GEMM, back-to-back Ping-Pong streaming, result backpressure)
- `tb_tpu_dma.v`: **`7/7 PASSED`** (autonomous descriptor-driven burst DMA + dual-writeback + 1-cycle IRQ + memory wait-state/backpressure stalls)
- `tb_tpu_axil_cdc.v`: **`7/7 PASSED`** (full Dual-Clock SoC: AXI4-Lite + DMA on 100 MHz `aclk` ↔ TPU core on 62.5 MHz `tpu_clk`, `WSTRB`, busy `SLVERR`, IRQ)
- `tb_tpu_top.v`: **`23/23 PASSED`** (320+ Python golden-reference checks + Ping-Pong overlapped load/compute)
- Strict Verilog-2001 lint (`make lint`): **0 warnings**, verified on every push via GitHub Actions CI.

---

## Synthesis & Area Results (`synth/`)

Post-synthesis resource and cell-area estimates captured with **Yosys 0.68+post** (via `openroad/orfs:latest`, snapshot at commit `aa1df48`, prior to the 1-bit `post_proc` adder widening; post-P&R timing closure not yet run) — reproduce with `bash synth/run_synth.sh`.

### Xilinx 7-Series (Artix-7 / `xc7`) FPGA Utilization

| Design Target | DSP48E1 | LUTs (LUT1–LUT6) | Flip-Flops (FDCE/FDPE) | CARRY4 | Distributed RAM (`RAM32M`) | Clock Buffers (`BUFG`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tpu_top`** (4×4 Compute Core + Ping-Pong) | **16** | 6,333 | 1,607 | 227 | 0 | 1 (`clk`) |
| **`tpu_axil_cdc_top`** (Full Dual-Clock AXI4-Lite + DMA + CDC SoC) | **16** | 6,337 | 2,042 | 261 | **15** | **2** (`aclk`, `tpu_clk`) |

- **Exact 1:1 DSP Inference:** All 16 signed `INT8 × INT8 → INT32` MAC PEs map cleanly to **16 `DSP48E1`** slices.
- **Automatic Distributed SRAM Inference:** Both 32-entry dual-clock Gray-code `async_fifo` buffers map cleanly to **15 `RAM32M`** primitives across **2 independent clock domains (`BUFG`)**.

### Nangate45 (45nm) ASIC Standard-Cell Area (`tpu_top`)

| Module | Standard Cells | Chip Area ($\mu\text{m}^2$) | Share |
| :--- | :---: | :---: | :---: |
| `systolic_array` (16 × `mac_pe` @ 1,041.66 $\mu\text{m}^2$) | 12,496 | 16,666.50 | 52.0% |
| `post_proc` (16 × Bias+ReLU+Clamp @ 457.25 $\mu\text{m}^2$) | 5,600 | 7,316.06 | 22.8% |
| `tpu_top` local (Ping-Pong + Skewer + FSM) | 3,797 | 8,048.89 | 25.1% |
| **Total (`tpu_top`, 1,605 `DFFR_X1` FFs)** | **21,893** | **32,031.45 $\mu\text{m}^2$ (`0.032 mm²`)** | **100.0%** |

---

## Quick Start

```bash
# Run all 7 verification suites (91/91 checks)
make test

# Run individual targeted suites
make sim_post_proc   # Post-processing unit tests (20/20)
make sim_axil        # Direct AXI4-Lite wrapper + WSTRB + SLVERR + Ping-Pong (21/21)
make sim_cdc         # Standalone Gray-code Async CDC FIFO scoreboard (7/7)
make sim_tpu_cdc     # Dual-clock CDC TPU bridge (6/6)
make sim_dma         # Autonomous burst DMA + CDC TPU (7/7)
make sim_axil_cdc    # Full Dual-Clock AXI4-Lite + DMA SoC top (7/7)
make sim             # Top-level Python golden vectors + Ping-Pong (23/23)

# Run strict Verilog-2001 RTL lint check (zero warnings)
make lint

# Open waveforms in GTKWave
make wave

# Clean build artifacts
make clean
```

---

## License

Licensed under the [MIT License](LICENSE).
