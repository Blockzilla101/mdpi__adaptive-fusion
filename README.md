# Reliability-aware RISC-V SoC with adaptive multimodal biosignal fusion

Source code for the paper *A Reliability-Aware RISC-V SoC with Adaptive Multimodal Biosignal
Fusion and Selective Computation: RTL-to-GDSII Implementation in 65 nm CMOS* (MDPI Sensors).

A late-fusion CNN classifies emotion from EEG, ECG and PPG. A hardware signal-quality index
per sensor sets the fusion weights, and the encoder of a sensor with zero quality is skipped.
The accelerator is attached to the open-source CORE-V Wally RISC-V core.

![Equal-weight fusion against quality-driven fusion with selective computation](docs/figures/fig_intro_merged_draft.png)

## Highlights

| | Binary valence | Three-class valence | Six-class emotion |
|---|:---:|:---:|:---:|
| Video-level accuracy (18 held-out participants, int8) | 95.6 % | 75.9 % | 53.7 % |
| Accelerator die area (65 nm) | 2.24 mm² | 3.28 mm² | 1.48 mm² |
| Energy per inference (all sensors) | 1.01 mJ | 1.90 mJ | 0.34 mJ |
| Latency at 100 MHz | 45.7 ms | 72.8 ms | 17.9 ms |

* With a missing ECG or PPG, quality weighting keeps macro-F1 within 0.9 points of the
  clean value; equal-weight fusion loses up to 8.0 points.
* Skipping a missing ECG saves 38.5 % of the accelerator energy (39.1 % of the SoC energy);
  quality estimation costs 1.5 % in the accelerator.
* SRAM retention and power-down lower the idle power by 20–25 %.

Hardware numbers are post-layout simulation estimates (typical corner), not silicon
measurements.

## System

![SoC: sensors, adaptive fusion accelerator and CORE-V Wally on the AHB/APB bus](docs/figures/fig_soc.png)

## Repository layout

```
model/         data import, training and evaluation of the fusion network (Python, PyTorch)
accelerator/   accelerator RTL, int8 converter, bit-exact golden model, testbench, C driver
wally/         CORE-V Wally integration: patch script, patch, SoC test program
weights/       trained models (weights.npz, model.pt, config.json, metrics.json)
  memoryholdout_*  the network shapes built in hardware (80 % / 20 % participant hold-out)
  paperholdout_*   the hold-out models of the accuracy results
vectors/       RTL test vectors of the paper's chips: <qw|eq>_<emotion6|valence3|binary2>
docs/          figures of the paper
  svg/           SVG sources of every figure (Nunito font)
  layout/        layout pictures of the accelerators and the Wally core (used by svg/)
  figures/       PNGs shown in this README
results/       results of the paper
  training/      summary.csv: accuracy / macro-F1 of every training run (window and video level)
                 summary_unaligned.csv: earlier runs, before the timestamp alignment of the
                 sensors (each stream windowed independently by row offset)
  normal/        post-layout, SRAM macros without power gating: quality-weighted (qw_*) and
                 equal-weight baseline (eq_*) results per task
  power_gated/   post-layout, SRAM macros with power gating and retention (the numbers in the paper)
    wally/       (in both runs) CORE-V Wally core + accelerator: SoC energy per inference
```

`model/` and `accelerator/` have their own README with more detail.

## Requirements

| Step | Tools |
|---|---|
| Training | Python 3.13, [uv](https://docs.astral.sh/uv/), Docker (MariaDB), about 20 GB disk for the database |
| Conversion, test vectors | Python 3.13, uv |
| RTL simulation | Verilator 5 |
| SoC simulation | a CORE-V Wally checkout ([openhwgroup/cvw](https://github.com/openhwgroup/cvw), commit `4a741a1`), `riscv64-unknown-elf-gcc`, Verilator |

PyTorch is pulled as the CPU build. For CUDA, change the `pytorch-cpu` index in
`model/pyproject.toml`.

## 1. Data

The experiments use the public ECSMP dataset (Gao et al., 2021), available from Mendeley Data,
DOI [10.17632/vn5nknh3mn.3](https://doi.org/10.17632/vn5nknh3mn.3). Download it and extract it
into `model/extracted/`, so that it contains `E4/`, `ECG_experiment/`, `ECG_sleep/`,
`EEG_downsample/` and `experiment subjects.xlsx`.

Then start the database and import the recordings (once; takes a while):

```sh
cd model
uv sync
cp .env.example .env
(cd db && ./rebuild.sh)        # MariaDB with the MyRocks engine on localhost:3305
./import_data.sh
```

## 2. Training

`run_all.sh` holds the experiment plans of the paper. Each plan is selected with `PLAN=`;
`./run_all.sh --dry` lists the jobs without running them.

```sh
cd model
# window caches from the database (needed once; the server runs need no DB after this)
CACHE_ONLY=1 PLAN=validate ./run_all.sh --cache-only

# subject-independent validation (5 participant folds x 3 seeds) over the window grid,
# then final weights for the three tasks: six-class emotion, three-class valence, binary valence
PLAN=finalize WINDOW_GRID="5:2 10:5 20:10 30:15 40:20" ./run_all.sh

# smaller network shapes for the chip, ranked by accuracy and SRAM size, and their
# 80 % / 20 % participant hold-out fits (the weights used for the hardware)
PLAN=memory ./run_all.sh
PLAN=memoryholdout ./run_all.sh
```

GPUs are set with `GPUS="0 1"`, threads with `THREADS=`. `three_paper.sbatch` is a Slurm
example. A single model can also be trained directly:

```sh
uv run src/train_model.py --task valence --window-s 20 --stride-s 10 --cv --folds 5
```

Runs are written to `model/runs/<run name>/` (`weights.npz`, `config.json`, `metrics.json`)
and the window caches to `model/model/cache_timestamp_grid_v2_<window>s_<stride>s.npz`.

## 3. Accelerator: conversion and RTL simulation

The quickest check runs the paper's test vectors (`vectors/`, the ones used for the
gate-level power analysis) against the RTL, configured for the matching shipped model:

```sh
cd accelerator
uv sync
make convert MODEL_TYPE=qw_valence3     # rtl/gen for the shape of weights/memoryholdout_valence_*
make sim     MODEL_TYPE=qw_valence3     # -> "PASS: all cases match the bit-exact model"
```

`MODEL_TYPE` is `qw_` (quality weights, bypass) or `eq_` (equal-weight baseline) followed by
`emotion6`, `valence3` or `binary2`. Each set has six cases: all sensors good, PPG corrupted,
flat ECG found by the hardware SQI, ECG missing, PPG below the quality threshold, all missing.

To generate the vectors yourself, from a shipped model or one of your own training runs
(`CALIB`, a window cache from step 2, is optional, see below):

```sh
cd accelerator
uv sync
RUN=../weights/memoryholdout_valence_memopt_20261127_f0_seed42_f0
CACHE=../model/model/cache_timestamp_grid_v2_20s_10s.npz   # from step 2, optional

make convert WEIGHTS=$RUN/weights.npz CALIB=$CACHE   # int8 model, rtl/gen, firmware header
make vectors CALIB=$CACHE                             # test vectors from the bit-exact model
make sim                                              # RTL vs golden model -> "PASS: ..."
make sim_sram                                         # SRAM build (behavioural macros)
```

`make vectors FUSION=eq` generates the equal-weight baseline. The window settings of the
paper's chips are 30 s / 15 s for emotion and binary valence and 20 s / 10 s for three-class
valence. Without `CALIB` the tools calibrate on synthetic windows: the RTL check still works,
but the int8 scales differ from the chip's and the accuracy report in
`work/convert/report.txt` does not mean anything. The caches are not distributed (they are
derived from the dataset, about 900 MB each); step 2 rebuilds them.

## 4. CORE-V Wally SoC

```sh
git clone https://github.com/openhwgroup/cvw ~/cvw && git -C ~/cvw checkout 4a741a1
cd accelerator
make wally CVW=~/cvw              # adds the accelerator: address map, APB slot, PLIC, AHB arbiter
make soc   CVW=~/cvw              # wally/soc_test/main.c on wallypipelinedsoc -> PASS
make soc   CVW=~/cvw CFG=rv32gc   # 32-bit configuration
```

Run `make convert` and `make vectors` before `make wally` and `make soc`. The test program
loads the model through the accelerator DMA, runs three inferences and checks every result
record and the interrupt against the golden model. `wally/wally_acc.patch` holds the same
changes as a plain patch for reference.

## 5. Physical design results

Synthesis, place-and-route and gate-level power analysis used commercial EDA tools, a
foundry 65 nm standard-cell library and a commercial SRAM compiler. Their scripts,
libraries, macros and raw reports are covered by non-disclosure agreements and are not
included. Because of this:

* `accelerator/rtl/gen/acc_sram_macros.vh` is a placeholder; all RTL simulations use the
  behavioural SRAM model.
* `SRAM_LIMITS` and `DEFAULT_SPEC` in `accelerator/python/acc_convert.py` hold generic values,
  so the SRAM banking it reports can differ from the paper's chips. Neither the function nor
  the cycle counts depend on it.

### Results at a glance

Macro-F1 with noisy and missing sensors, equal weights against quality weights:

![Macro-F1 under sensor degradation](docs/figures/fig_res_degradation.png)

Accelerator power and energy, and SoC energy (accelerator + Wally core), for the six test
cases:

![Power and energy per inference](docs/figures/fig_res_power_soc.png)

Layouts of the power-gated chips (`results/power_gated`):

<table>
  <tr>
    <th></th><th>Three-class valence</th><th>Binary valence</th><th>Six-class emotion</th><th>Wally RV64GC core</th>
  </tr>
  <tr>
    <th>Routed</th>
    <td><img src="results/power_gated/qw_valence3/figures/layout_routed.png" alt="Three-class valence accelerator, routed layout"></td>
    <td><img src="results/power_gated/qw_binary2/figures/layout_routed.png" alt="Binary valence accelerator, routed layout"></td>
    <td><img src="results/power_gated/qw_emotion6/figures/layout_routed.png" alt="Six-class emotion accelerator, routed layout"></td>
    <td><img src="results/power_gated/wally/figures/layout.png" alt="Wally core, routed layout"></td>
  </tr>
  <tr>
    <th>Blocks</th>
    <td><img src="results/power_gated/qw_valence3/figures/layout_blocks.png" alt="Three-class valence accelerator, placement by block"></td>
    <td><img src="results/power_gated/qw_binary2/figures/layout_blocks.png" alt="Binary valence accelerator, placement by block"></td>
    <td><img src="results/power_gated/qw_emotion6/figures/layout_blocks.png" alt="Six-class emotion accelerator, placement by block"></td>
    <td><img src="results/power_gated/wally/figures/placement_units.png" alt="Wally core, placement by block"></td>
  </tr>
  <tr>
    <th>Clock tree</th>
    <td><img src="results/power_gated/qw_valence3/figures/layout_clock_tree.png" alt="Three-class valence accelerator, clock tree"></td>
    <td><img src="results/power_gated/qw_binary2/figures/layout_clock_tree.png" alt="Binary valence accelerator, clock tree"></td>
    <td><img src="results/power_gated/qw_emotion6/figures/layout_clock_tree.png" alt="Six-class emotion accelerator, clock tree"></td>
    <td><img src="results/power_gated/wally/figures/clock_tree.png" alt="Wally core, clock tree"></td>
  </tr>
</table>

**Colors.** Accelerator blocks: quality unit red, layer engine blue, fusion unit green,
control magenta, DMA yellow, clock buffers cyan, SRAM orange. Wally blocks: IFU blue, IEU
green, LSU orange, FPU red, MDU purple, PRIV yellow, EBU cyan. Clock tree: the clock nets
(yellow in the accelerators).

| | Binary valence | Three-class valence | Six-class emotion | Wally core |
|---|:---:|:---:|:---:|:---:|
| Die size (µm) | 1863 × 1204 | 2801 × 1170 | 1256 × 1178 | 1460 × 1560 |
| SRAM macros (number, mm²) | 13, 1.73 | 15, 2.70 | 10, 1.03 | 42, 0.99 |
| Standard cells (excl. fillers) | 30,130 | 31,279 | 30,966 | 135,377 |
| Setup / hold slack at 100 MHz (ps) | 88 / 15 | 61 / 11 | 102 / 8 | 1 / 91 |
| Inference / idle power (mW) | 21.9 / 8.9 | 26.0 / 11.6 | 18.3 / 6.8 | – |
| Leakage active / sleep (mW) | 11.0 / 8.7 | 14.3 / 11.3 | 7.9 / 6.5 | 5.4 / 5.2 |

TSMC 65 nm GP; timing at the slow corner, power at the typical corner, SRAMs with retention
and power-down (`results/power_gated`).

### Result files

`results/` holds the post-layout numbers behind the paper: area, timing, power per window,
energy per inference and per case, and layout pictures. Each run has a `summary.txt` and
`summary.csv` across all models, and one folder per model with `summary.txt`,
`results.json` and `macros.tex` (the LaTeX macros used in the paper).

`results/<run>/wally/` holds the SoC results: for each model, `soc_energy.txt` / `.csv` give
the power of the Wally core in each phase (setup, quality estimation, waiting for the
accelerator, reading the result) and the energy per inference of core, firmware and
accelerator for the six test cases; `soc_energy.csv` combines all models. The header of
each `soc_energy.txt` names the accelerator results it used. `figures/` has the layout of
the core.

## Citation

If you use this code, please cite the paper (citation to be added on publication).
