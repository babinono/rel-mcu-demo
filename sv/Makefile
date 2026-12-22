SHELL := /bin/bash

SOURCES_MACRO = sv/tb_macro.sv sv/sram_macro_top.sv sv/sram_array_rnm.sv sv/rnm_cell.sv sv/ecc_hsiao_39_32.sv sv/scrubber.sv

.PHONY: sim synth clean

# Regenerate the H-matrix include and event file, then run the full macro
# testbench (writes sv/work/macro_results.txt and a VCD of the most-hit
# cell). Needs Icarus Verilog (iverilog -g2012). Runs from the repo root
# (not from sv/) because tb_macro.sv's file I/O paths (sv/work/...) and
# this repo's Python package (mcu/) are both rooted there.
sim:
	@if ! command -v iverilog >/dev/null 2>&1; then \
		echo "iverilog not found -- install Icarus Verilog (e.g. 'brew install icarus-verilog') to run sv/Makefile's sim target"; \
		exit 1; \
	fi
	cd .. && python3 scripts/gen_h_matrix_sv.py
	cd .. && (source .venv/bin/activate 2>/dev/null; python3 scripts/export_events_for_sv.py)
	mkdir -p ../sv/work
	cd .. && iverilog -g2012 -I./sv -o sv/work/tb_macro $(SOURCES_MACRO)
	cd .. && vvp sv/work/tb_macro

# Synthesizable-only subset (ecc_hsiao_39_32, scrubber) through Yosys,
# generic gates, reporting cell counts. Skipped cleanly if Yosys isn't
# installed (it is not required to run `make sim`).
synth:
	@if ! command -v yosys >/dev/null 2>&1; then \
		echo "yosys not found -- skipping synth cleanly (install with 'brew install yosys' to enable); sim does not need it"; \
	else \
		mkdir -p work; \
		yosys -p "read_verilog -sv -I. h_matrix.svh ecc_hsiao_39_32.sv scrubber.sv; synth -top ecc_hsiao_39_32; stat" 2>&1 | tee work/synth_ecc.log; \
		yosys -p "read_verilog -sv -I. h_matrix.svh ecc_hsiao_39_32.sv scrubber.sv; synth -top scrubber; stat" 2>&1 | tee work/synth_scrubber.log; \
	fi

clean:
	rm -rf work
	rm -f event_params.svh h_matrix.svh
