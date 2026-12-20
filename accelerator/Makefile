# Fusion accelerator: trained weights -> int8 model + RTL configuration -> test vectors -> RTL sim
#
#   make convert WEIGHTS=<run>/weights.npz [CALIB=<cache>.npz]   # int8 model, rtl/gen, firmware header
#   make vectors [FUSION=qw|eq] [CALIB=<cache>.npz]              # test vectors (bit-exact golden model)
#   make sim        # Verilator, flip-flop memories
#   make sim_sram   # Verilator, SRAM build with behavioural macros
#   make lint       # Verilator lint of acc_top
#   make wally CVW=~/cvw ; make soc CVW=~/cvw [CFG=rv32gc]       # CORE-V Wally (see ../wally)
#
# The paper's chips with the shipped weights and vectors, MODEL_TYPE = <qw|eq>_<task>,
# task emotion6 / valence3 / binary2 (qw: quality weights, eq: equal-weight baseline):
#   make convert MODEL_TYPE=qw_valence3 && make sim MODEL_TYPE=qw_valence3
#
# Synthesis and place-and-route are not part of this release: they need the foundry PDK and
# memory compiler, which are under NDA.

MODEL_TYPE ?=
ifneq ($(MODEL_TYPE),)
  TASK_emotion6 := emotion
  TASK_valence3 := valence
  TASK_binary2  := binary
  MT_TASK := $(TASK_$(word 2,$(subst _, ,$(MODEL_TYPE))))
  $(if $(MT_TASK),,$(error MODEL_TYPE=$(MODEL_TYPE): expected <qw|eq>_<emotion6|valence3|binary2>))
  WEIGHTS ?= $(firstword $(wildcard ../weights/memoryholdout_$(MT_TASK)_*/weights.npz))
  VEC_DIR ?= $(abspath ../vectors/$(MODEL_TYPE))
endif

PY      ?= uv run
WEIGHTS ?= model/weights.npz
CALIB   ?=
FUSION  ?= qw
CONVERT ?= work/convert
VEC_DIR ?= $(CURDIR)/tb/vec
CVW     ?= $(HOME)/cvw
CFG     ?= rv64gc

RTL := $(filter-out rtl/acc_sram_sp.v,$(wildcard rtl/*.v)) rtl/gen/acc_desc_rom.v
VERILATOR := verilator --binary --timing -j 0 --language 1364-2005 -Wno-fatal \
  -I$(CURDIR)/rtl -I$(CURDIR)/rtl/gen -I$(VEC_DIR) -I$(CURDIR)/tb --top-module tb_acc

.PHONY: convert vectors sim sim_sram lint wally soc clean

# int8 model (work/convert), firmware header (work/convert/sw/acc_weights.h) and the RTL
# configuration of the network shape (rtl/gen). --emit-specs is left out: it writes memory
# compiler inputs, see SRAM_LIMITS in python/acc_convert.py.
convert:
	@test -f "$(WEIGHTS)" || { echo "WEIGHTS=$(WEIGHTS) not found (weights.npz of a training run)"; exit 1; }
	$(PY) python/acc_convert.py --weights $(WEIGHTS) $(if $(CALIB),--calib $(CALIB)) \
	  --out $(CONVERT) --emit-rtl rtl/gen

# FUSION=qw: quality weights + bypass; FUSION=eq: equal-weight baseline on the same hardware
vectors:
	@test -f "$(CONVERT)/quant.pkl" || { echo "run make convert first"; exit 1; }
	$(PY) python/acc_testvec.py --quant $(CONVERT)/quant.pkl $(if $(CALIB),--calib $(CALIB)) \
	  --fusion $(FUSION) --out $(VEC_DIR)

define need_vectors
	@test -f "$(VEC_DIR)/cases.txt" || { echo "no vectors in $(VEC_DIR), run make vectors"; exit 1; }
endef

sim:
	$(need_vectors)
	@mkdir -p work/sim/ff
	cd work/sim/ff && ln -sfn $(VEC_DIR) vec && \
	$(VERILATOR) $(CURDIR)/tb/tb_acc.v $(addprefix $(CURDIR)/,$(RTL)) --Mdir obj -o sim && ./obj/sim

sim_sram:
	$(need_vectors)
	@mkdir -p work/sim/sram
	cd work/sim/sram && ln -sfn $(VEC_DIR) vec && \
	$(VERILATOR) -DACC_USE_SRAM -DACC_SRAM_BEHAV $(CURDIR)/tb/tb_acc.v \
	  $(addprefix $(CURDIR)/,$(RTL)) $(CURDIR)/rtl/acc_sram_sp.v --Mdir obj -o sim && ./obj/sim

lint:
	verilator --lint-only -Wall -Wno-DECLFILENAME -Wno-UNUSEDPARAM -Wno-WIDTHEXPAND \
	  -Wno-UNUSEDSIGNAL -Wno-WIDTHTRUNC -Irtl -Irtl/gen --top-module acc_top $(RTL)

# add the accelerator to a CORE-V Wally checkout (address map, APB slot, PLIC, AHB arbiter)
wally:
	$(PY) ../wally/apply_wally_patch.py $(CVW) --acc-dir $(CURDIR)

# Wally SoC running ../wally/soc_test/main.c (Verilator + riscv64-unknown-elf-gcc)
soc:
	$(need_vectors)
	$(MAKE) -C ../wally/soc_test ACC=$(CURDIR) CVW=$(CVW) CFG=$(CFG) \
	  HDR=$(CURDIR)/$(CONVERT)/sw/acc_weights.h

clean:
	rm -rf work tb/vec
	$(MAKE) -C ../wally/soc_test clean
