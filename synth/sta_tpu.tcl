# =============================================================================
# OpenSTA Static Timing Analysis Script: tpu_top (Nangate45 45nm Typical)
# Evaluates post-synthesis critical path delay, WNS, TNS, and achievable f_max.
# =============================================================================

read_liberty /OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib
read_verilog /tmp/tpu_top_nangate45.v
link_design tpu_top

# Target clock: 200 MHz (5.0 ns period)
create_clock -name clk -period 5.0 [get_ports clk]
set_input_delay  0.5 -clock clk [remove_from_collection [all_inputs] [get_ports clk]]
set_output_delay 0.5 -clock clk [all_outputs]

puts "=== OpenSTA Timing Summary (Target: 200 MHz / 5.0 ns) ==="
report_tns
report_wns
report_worst_slack -max
report_checks -path_delay max -fields {slew cap input_pins nets fanout} -digits 3
exit
