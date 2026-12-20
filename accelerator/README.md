# Fusion accelerator (RTL)

Verilog-2001 accelerator for the quality-weighted EEG + ECG + PPG fusion network, with the
Python tools that turn trained weights into an int8 model, the RTL configuration and test
vectors. See the top-level [README](../README.md) for the whole flow.

```
rtl/        accelerator RTL; rtl/gen is generated from the network shape by `make convert`
python/     acc_convert.py   weights -> int8 model, memory images, firmware header, rtl/gen
            acc_model.py     bit-exact integer golden model
            acc_testvec.py   test vectors from the golden model
            make_dummy_model.py, train_model_ref.py   stand-in model / reference network
            results_summary.py  tables and figures from post-layout results (not included)
tb/         self-checking testbenches (APB register path; DMA + AHB arbiter)
sw/         acc_driver.h, bare-metal driver for Wally
Makefile    convert / vectors / sim / sim_sram / sim_ahb / lint / wally / soc
```

## Architecture

```
 raw samples ──► SQI estimators (EEG×7, ECG, PPG) ──► q8 ─┐  (or quality written by software)
                                                          ▼
                              fusion weight unit: p = PLUT[q] = 65535·(q/255)^γ,  w = p·2^16/Σp
                                                          │  p = 0  → modality BYPASSED
 int8 windows ──► IN buffer ──► shared layer engine, run per active modality:
                                 conv(k7,s2)+BN+GELU → conv(k5,s2) → conv(k5,s2) → conv(k3,s2)
                                 → mean/max pool → linear → int16 embedding
                                                          ▼
                              fusion datapath: z = Σ w_m·e_m  → int8 → head (linear) → argmax → IRQ
```

| Block | RTL |
|---|---|
| Signal-quality estimators | `acc_sqi.v` (band-energy ratio with Butterworth band-pass pairs) |
| Selective computation / bypass | controller in `acc_top.v` skips every op of a modality with zero weight |
| Clock gating | `acc_icg` in `acc_mem.v` on the engine/fusion and SQI domains |
| Layer engine (8 MAC lanes, shared by the modalities) | `acc_engine.v` |
| Fusion weights and datapath | `acc_fusion.v` |
| Memories (banked, SRAM or flip-flops) | `acc_mem.v`, `acc_sram_sp.v` |
| APB registers | `acc_top.v` |
| AHB-Lite DMA master and bus arbiter | `acc_dma.v`, `acc_ahb_arb.v` |

Fixed point: BatchNorm folded into each convolution, int8 weights per output channel, int32
bias, int8 activations with per-channel requantisation `(acc·M + 2^(sh-1)) >>> sh`, GELU as
a 256-entry table per layer, int16 embeddings on one common scale. Activation ranges are
calibrated on real windows (`CALIB=`).

The register map and the driver API are documented in `sw/acc_driver.h` and `rtl/acc_top.v`.

## Usage

```sh
uv sync
make convert WEIGHTS=<run>/weights.npz CALIB=<cache>.npz
make vectors CALIB=<cache>.npz            # FUSION=eq for the equal-weight baseline
make sim                                  # -> "PASS: ..."
make sim_sram                             # SRAM build, behavioural macros
make sim_ahb                              # needs Icarus Verilog
```

`<run>` is a training output folder of `../model` (`weights.npz` + `config.json`); `<cache>`
is the window cache written by the same training run. Without `CALIB` the tools calibrate on
synthetic windows, which is enough to check the RTL but not for accuracy numbers.

The RTL depends only on the network shape; new weights for the same shape are loaded at run
time. `make convert` rewrites `rtl/gen` for the shape of the given weights.

## SRAM macros

Synthesis and place-and-route used SRAM macros from a commercial memory compiler and a foundry
standard-cell library, both under NDA, so the macros, the compiler settings and the
Genus/Innovus scripts are not part of this release. In this copy:

* `rtl/gen/acc_sram_macros.vh` is a placeholder; RTL simulation of the SRAM build uses the
  behavioural model (`ACC_SRAM_BEHAV`).
* `SRAM_LIMITS` and `DEFAULT_SPEC` in `python/acc_convert.py` hold generic values. With them
  the memory banking can differ from the paper's chip, which changes neither the function nor
  the cycle counts. Fill in your own compiler's limits and pass `--spec-template` to generate
  macros for your process.
