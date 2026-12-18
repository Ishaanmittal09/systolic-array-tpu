#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ORFS_FLOW="$HOME/src/OpenROAD-flow-scripts/flow"
OUT_DIR="$REPO_DIR/synth/reports/orfs_nangate45"
mkdir -p "$OUT_DIR"

if groups | grep -q '\bdocker\b'; then
    DOCKER_BIN="docker"
else
    DOCKER_BIN="sudo docker"
fi

echo "Running OpenROAD-flow-scripts RTL-to-GDS (Nangate45, target 333.3 MHz / 3.0 ns)..."
$DOCKER_BIN run --rm \
    -v "$REPO_DIR:/work" \
    -v "$ORFS_FLOW:/OpenROAD-flow-scripts/flow" \
    openroad/orfs:latest \
    bash -lc '
        set -euo pipefail
        source /OpenROAD-flow-scripts/env.sh
        cd /OpenROAD-flow-scripts/flow

        # 1. Fail hard if clean or full RTL-to-GDS flow fails
        make DESIGN_CONFIG=/work/synth/orfs_nangate45/config.mk clean_all
        make DESIGN_CONFIG=/work/synth/orfs_nangate45/config.mk

        # 2. Require mandatory final GDS and signoff report to exist
        test -s results/nangate45/systolic_tpu/base/6_final.gds
        test -s logs/nangate45/systolic_tpu/base/6_report.json
        ls -lh results/nangate45/systolic_tpu/base/6_final.gds

        # 3. Copy signoff & optional reports only after flow succeeds
        cp -f logs/nangate45/systolic_tpu/base/6_report.json /work/synth/reports/orfs_nangate45/
        for rpt in \
            reports/nangate45/systolic_tpu/base/synth_stat.txt \
            reports/nangate45/systolic_tpu/base/6_finish.rpt \
            logs/nangate45/systolic_tpu/base/6_report.log; do
            if [ -f "$rpt" ]; then
                cp -f "$rpt" /work/synth/reports/orfs_nangate45/
            fi
        done
    ' | tee "$OUT_DIR/orfs_run.log"

echo "Done! Post-route reports copied to: $OUT_DIR"
ls -lh "$OUT_DIR"
