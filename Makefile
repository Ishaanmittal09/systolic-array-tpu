IVERILOG ?= iverilog
VVP      ?= vvp
GTKWAVE  ?= gtkwave
PYTHON   ?= python3

RTL_SRCS = rtl/mac_pe.v rtl/systolic_array.v rtl/post_proc.v rtl/tpu_top.v
TB_SRC   = tb/tb_tpu_top.v
SIM_OUT  = build/tpu_top.vvp
PP_OUT   = build/tb_post_proc.vvp
VCD_OUT  = tpu_top.vcd

.PHONY: all vectors sim sim_post_proc test lint wave clean

all: test

vectors:
	$(PYTHON) scripts/gen_vectors.py

sim_post_proc:
	@mkdir -p build
	$(IVERILOG) -g2012 -Wall -o $(PP_OUT) rtl/post_proc.v tb/tb_post_proc.v
	$(VVP) $(PP_OUT)

sim: vectors
	@mkdir -p build
	$(IVERILOG) -g2012 -Wall -o $(SIM_OUT) $(RTL_SRCS) $(TB_SRC)
	$(VVP) $(SIM_OUT)

test: sim_post_proc sim

lint:
	@mkdir -p build
	$(IVERILOG) -g2001 -Wall -tnull $(RTL_SRCS)

wave: sim
	$(GTKWAVE) $(VCD_OUT) &

clean:
	rm -rf build $(VCD_OUT)
