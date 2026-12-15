#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ORFS_FLOW="$HOME/src/OpenROAD-flow-scripts/flow"
OUT_DIR="$REPO_DIR/synth/reports"
mkdir -p "$OUT_DIR"

if groups | grep -q '\bdocker\b'; then
    DOCKER_BIN="docker"
else
    DOCKER_BIN="sudo docker"
fi

echo "[1/2] Running Yosys Xilinx Artix-7 (xc7) FPGA synthesis..."
$DOCKER_BIN run --rm \
    -v "$REPO_DIR:/work" \
    openroad/orfs:latest \
    bash -lc "source /OpenROAD-flow-scripts/env.sh && cd /work && yosys -s synth/synth_xc7.ys" \
    | tee "$OUT_DIR/yosys_xc7.log"

echo "[2/2] Running Yosys Nangate45 ASIC synthesis + OpenSTA static timing..."
$DOCKER_BIN run --rm \
    -v "$REPO_DIR:/work" \
    -v "$ORFS_FLOW:/OpenROAD-flow-scripts/flow:ro" \
    openroad/orfs:latest \
    bash -lc "source /OpenROAD-flow-scripts/env.sh && cd /work && yosys -s synth/synth_asic.ys && sta -exit synth/sta_tpu.tcl" \
    | tee "$OUT_DIR/yosys_nangate45_sta.log"

echo "Done! Reports saved to:"
echo "  - $OUT_DIR/yosys_xc7.log"
echo "  - $OUT_DIR/yosys_nangate45_sta.log"
