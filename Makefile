IVERILOG ?= iverilog
VVP      ?= vvp
GTKWAVE  ?= gtkwave
PYTHON   ?= python3

RTL_SRCS     = rtl/mac_pe.v rtl/systolic_array.v rtl/post_proc.v rtl/tpu_top.v rtl/tpu_axil_wrapper.v rtl/sync_2ff.v rtl/async_fifo.v rtl/tpu_cdc_top.v rtl/tpu_dma_engine.v rtl/tpu_axil_cdc_top.v
TB_SRC       = tb/tb_tpu_top.v
SIM_OUT      = build/tpu_top.vvp
PP_OUT       = build/tb_post_proc.vvp
AXIL_OUT     = build/tb_tpu_axil.vvp
CDC_OUT      = build/tb_async_fifo.vvp
TPU_CDC_OUT  = build/tb_tpu_cdc.vvp
DMA_OUT      = build/tb_tpu_dma.vvp
AXIL_CDC_OUT = build/tb_tpu_axil_cdc.vvp
VCD_OUT      = tpu_top.vcd

.PHONY: all vectors sim sim_post_proc sim_axil sim_cdc sim_tpu_cdc sim_dma sim_axil_cdc test lint wave clean

all: test

vectors:
	$(PYTHON) scripts/gen_vectors.py

sim_post_proc:
	@mkdir -p build
	$(IVERILOG) -g2012 -Wall -o $(PP_OUT) rtl/post_proc.v tb/tb_post_proc.v
	$(VVP) $(PP_OUT)

sim_axil:
	@mkdir -p build
	$(IVERILOG) -g2012 -Wall -o $(AXIL_OUT) $(RTL_SRCS) tb/tb_tpu_axil.v
	$(VVP) $(AXIL_OUT)

sim_cdc:
	@mkdir -p build
	$(IVERILOG) -g2012 -Wall -o $(CDC_OUT) rtl/sync_2ff.v rtl/async_fifo.v tb/tb_async_fifo.v
	$(VVP) $(CDC_OUT)

sim_tpu_cdc:
	@mkdir -p build
	$(IVERILOG) -g2012 -Wall -o $(TPU_CDC_OUT) $(RTL_SRCS) tb/tb_tpu_cdc.v
	$(VVP) $(TPU_CDC_OUT)

sim_dma:
	@mkdir -p build
	$(IVERILOG) -g2012 -Wall -o $(DMA_OUT) $(RTL_SRCS) tb/tb_tpu_dma.v
	$(VVP) $(DMA_OUT)

sim_axil_cdc:
	@mkdir -p build
	$(IVERILOG) -g2012 -Wall -o $(AXIL_CDC_OUT) $(RTL_SRCS) tb/tb_tpu_axil_cdc.v
	$(VVP) $(AXIL_CDC_OUT)

sim: vectors
	@mkdir -p build
	$(IVERILOG) -g2012 -Wall -o $(SIM_OUT) $(RTL_SRCS) $(TB_SRC)
	$(VVP) $(SIM_OUT)

test: sim_post_proc sim_axil sim_cdc sim_tpu_cdc sim_dma sim_axil_cdc sim

lint:
	@mkdir -p build
	$(IVERILOG) -g2001 -Wall -tnull $(RTL_SRCS)

wave: sim
	$(GTKWAVE) $(VCD_OUT) &

clean:
	rm -rf build $(VCD_OUT)
