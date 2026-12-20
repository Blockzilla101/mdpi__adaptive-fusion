# Wally SoC test: C program driving the accelerator, run on wallypipelinedsoc with Verilator.
#   make CVW=/path/to/cvw CFG=rv64gc   (cvw already patched with ../apply_wally_patch.py)
CVW   ?= $(HOME)/cvw
CFG   ?= rv64gc
ACC   ?= ../../accelerator
HDR   ?= $(ACC)/work/convert/sw/acc_weights.h
CC    := riscv64-unknown-elf-gcc
ifeq ($(CFG),rv64gc)
ARCH  := -march=rv64gc_zicbom -mabi=lp64d
WB    := 8
else
ARCH  := -march=rv32gc_zicbom -mabi=ilp32d
WB    := 4
endif

all: run

soc_vectors.h: gen_soc_vectors.py $(ACC)/tb/vec/cases.txt
	python3 gen_soc_vectors.py $(ACC)/tb/vec $@

soc_test.elf: crt0.S main.c link.ld soc_vectors.h $(ACC)/sw/acc_driver.h
	cp $(HDR) acc_weights.h
	$(CC) $(ARCH) -O2 -mcmodel=medany -nostdlib -nostartfiles -ffreestanding -T link.ld \
	  -I$(ACC)/sw -I. -o $@ crt0.S main.c

soc_test.memfile: soc_test.elf Makefile
	riscv64-unknown-elf-objcopy -O binary $< soc_test.bin
	python3 -c "import sys;b=open('soc_test.bin','rb').read();b+=bytes(-len(b)%$(WB));\
	open('$@','w').write(''.join('%0*x\n'%(2*$(WB),int.from_bytes(b[i:i+$(WB)],'little')) for i in range(0,len(b),$(WB))))"

obj_dir/Vtb_soc: tb_soc.sv dpi_getenv.c
	verilator --binary --timing -j 0 -Wno-fatal -Wno-lint -Wno-style --relative-includes \
	  --top-module tb_soc -I$(CVW)/config/shared -I$(CVW)/config/$(CFG) \
	  $(CVW)/src/cvw.sv $(sort $(wildcard $(CVW)/src/*/*.sv) $(wildcard $(CVW)/src/*/*/*.sv)) tb_soc.sv dpi_getenv.c

run: obj_dir/Vtb_soc soc_test.memfile
	./obj_dir/Vtb_soc | tee soc_$(CFG).log

clean:
	rm -rf obj_dir soc_test.* soc_vectors.h acc_weights.h
