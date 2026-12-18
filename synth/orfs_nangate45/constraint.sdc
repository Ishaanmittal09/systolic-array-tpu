set_units -time ns -capacitance fF -resistance kOhm -voltage V -current mA -power nW
current_design tpu_top

# Target clock: 333.3 MHz (3.0 ns period) in Nangate45 (45nm typical)
set clk_period 3.0
set io_delay   [expr 0.20 * $clk_period]

create_clock -name core_clock -period $clk_period [get_ports clk]
set_max_fanout 16 [current_design]

set_input_delay  $io_delay -clock core_clock [all_inputs -no_clocks]
set_output_delay $io_delay -clock core_clock [all_outputs]
