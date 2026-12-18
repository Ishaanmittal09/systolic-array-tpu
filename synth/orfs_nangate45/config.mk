export PLATFORM        = nangate45
export DESIGN_NAME     = tpu_top
export DESIGN_NICKNAME = systolic_tpu

export VERILOG_FILES = \
    /work/rtl/mac_pe.v \
    /work/rtl/systolic_array.v \
    /work/rtl/post_proc.v \
    /work/rtl/tpu_top.v

export SDC_FILE = /work/synth/orfs_nangate45/constraint.sdc

# Floorplan & Placement (50% core utilization for clean congestion-free routing)
export CORE_UTILIZATION       = 50
export CORE_ASPECT_RATIO      = 1
export CORE_MARGIN            = 2
export TNS_END_PERCENT        = 100
export SYNTH_REPEATABLE_BUILD = 1
export LEC_CHECK              = 0
