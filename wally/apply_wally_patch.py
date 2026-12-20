#!/usr/bin/env python3
"""Add the fusion accelerator to a CORE-V Wally (openhwgroup/cvw) checkout.

    python apply_wally_patch.py /path/to/cvw [--acc-dir /path/to/accelerator]

Checked against cvw commit 4a741a1 (10 Dec 2026). The same edits are in wally_acc.patch
(git apply). What it changes:
  config/*/config.vh          ACC_SUPPORTED / ACC_BASE / ACC_RANGE / PLIC_ACC_ID (rv64gc, rv32gc on)
  config/shared/parameter-defs.vh, src/cvw.sv     the new parameters
  src/mmu/adrdecs.sv, src/mmu/pmachecker.sv       new address region 13 (word access only)
  src/uncore/uncore.sv        8th APB slot on the AHB-APB bridge, acc_wally instance, DMA ports
  src/uncore/plic_apb.sv      accelerator interrupt source
  src/wally/wallypipelinedsoc.sv   acc_ahb_arb between the core and the accelerator DMA
  src/acc/*.sv, config/shared/acc_*.vh            accelerator RTL (copied from --acc-dir)
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

ACC_BASE = "64'h10080000"
ACC_RANGE = "64'h00000FFF"
ENABLED = {"rv64gc", "rv32gc"}


def edit(path, old, new, count=1):
    s = path.read_text()
    if new in s:
        return
    if s.count(old) < 1:
        sys.exit(f"patch: pattern not found in {path}:\n{old}")
    path.write_text(s.replace(old, new, count))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cvw")
    ap.add_argument("--acc-dir", default=str(Path(__file__).resolve().parent.parent / "accelerator"))
    a = ap.parse_args()
    W = Path(a.cvw)
    A = Path(a.acc_dir)

    # ---------------------------------------------------------------- configs
    for cfg in sorted((W / "config").glob("*/config.vh")):
        if cfg.parent.name in ("shared", "deriv"):
            continue
        on = cfg.parent.name in ENABLED
        edit(cfg, "// Bus Interface width",
             "// Fusion accelerator (reliability-aware EEG/ECG/PPG fusion, APB slave + AHB master)\n"
             f"localparam logic ACC_SUPPORTED = {1 if on else 0};\n"
             f"localparam logic [63:0] ACC_BASE         = {ACC_BASE};\n"
             f"localparam logic [63:0] ACC_RANGE        = {ACC_RANGE};\n\n"
             "// Bus Interface width")
        s = cfg.read_text()
        if on:
            s = s.replace("localparam PLIC_NUM_SRC = 32'd14;", "localparam PLIC_NUM_SRC = 32'd15;")
        if "PLIC_ACC_ID" not in s:
            s = re.sub(r"(localparam PLIC_PWM_ID = [^\n]*\n)",
                       r"\1" + f"localparam PLIC_ACC_ID = 32'd{15 if on else 0}; // fusion accelerator\n", s)
        cfg.write_text(s)

    edit(W / "config/shared/parameter-defs.vh", "  PWM_RANGE :        PWM_RANGE,\n",
         "  PWM_RANGE :        PWM_RANGE,\n  ACC_SUPPORTED :        ACC_SUPPORTED,\n"
         "  ACC_BASE :        ACC_BASE,\n  ACC_RANGE :        ACC_RANGE,\n")
    edit(W / "config/shared/parameter-defs.vh", "  PLIC_PWM_ID :        PLIC_PWM_ID,\n",
         "  PLIC_PWM_ID :        PLIC_PWM_ID,\n  PLIC_ACC_ID :        PLIC_ACC_ID,\n")
    edit(W / "src/cvw.sv", "  logic [63:0]  PWM_RANGE;\n",
         "  logic [63:0]  PWM_RANGE;\n  logic         ACC_SUPPORTED;\n  logic [63:0]  ACC_BASE;\n"
         "  logic [63:0]  ACC_RANGE;\n")
    edit(W / "src/cvw.sv", "  int           PLIC_PWM_ID;\n",
         "  int           PLIC_PWM_ID;\n  int           PLIC_ACC_ID;\n")

    # ---------------------------------------------------------------- address decode / PMA
    p = W / "src/mmu/adrdecs.sv"
    edit(p, "  output logic [12:0]          SelRegions", "  output logic [13:0]          SelRegions")
    edit(p, "  logic [12:1]                 Sel;", "  logic [13:1]                 Sel;")
    edit(p, "P.PWM_SUPPORTED, AccessRW, Size, SIZE_W, Sel[12]);",
         "P.PWM_SUPPORTED, AccessRW, Size, SIZE_W, Sel[12]);\n"
         "  adrdec #(P.PA_BITS) accdec(PhysicalAddress, P.ACC_BASE[P.PA_BITS-1:0], P.ACC_RANGE[P.PA_BITS-1:0], "
         "P.ACC_SUPPORTED, AccessRW, Size, SIZE_W, Sel[13]);  // fusion accelerator: word access only")
    p = W / "src/mmu/pmachecker.sv"
    edit(p, "  logic [12:0]                 SelRegions;", "  logic [13:0]                 SelRegions;")
    edit(p, "11 SPI, 12 PWM", "11 SPI, 12 PWM, 13 ACC")

    # ---------------------------------------------------------------- PLIC
    p = W / "src/uncore/plic_apb.sv"
    edit(p, "  input  logic [3:0]          PWMIntr,                        // one source per PWM comparator\n",
         "  input  logic [3:0]          PWMIntr,                        // one source per PWM comparator\n"
         "  input  logic                ACCIntr,                        // fusion accelerator done\n")
    edit(p, "      for (int i = 0; i < 4; i++) requests[P.PLIC_PWM_ID+i] = PWMIntr[i];\n",
         "      for (int i = 0; i < 4; i++) requests[P.PLIC_PWM_ID+i] = PWMIntr[i];\n"
         "    if (P.PLIC_ACC_ID != 0)  requests[P.PLIC_ACC_ID]  = ACCIntr;\n")

    # ---------------------------------------------------------------- uncore
    p = W / "src/uncore/uncore.sv"
    edit(p, "  output logic [3:0]           PWMGPIO\n);",
         "  output logic [3:0]           PWMGPIO,\n"
         "  // fusion accelerator AHB master (DMA, result write-back) -> acc_ahb_arb in wallypipelinedsoc\n"
         "  output logic [P.PA_BITS-1:0] AccHADDR,\n"
         "  output logic [1:0]           AccHTRANS,\n"
         "  output logic                 AccHWRITE,\n"
         "  output logic [2:0]           AccHSIZE, AccHBURST,\n"
         "  output logic [3:0]           AccHPROT,\n"
         "  output logic                 AccHMASTLOCK,\n"
         "  output logic [P.AHBW-1:0]    AccHWDATA,\n"
         "  output logic [P.XLEN/8-1:0]  AccHWSTRB,\n"
         "  input  logic                 AccHREADY\n);")
    edit(p, "  logic [12:0]                 HSELRegions;", "  logic [13:0]                 HSELRegions;")
    edit(p, "HSELSDC, HSELSPI, HSELPWM;\n", "HSELSDC, HSELSPI, HSELPWM, HSELACC;\n")
    edit(p, "HSELSDCD, HSELSPID, HSELPWMD;\n", "HSELSDCD, HSELSPID, HSELPWMD, HSELACCD;\n")
    edit(p, "  logic                        UARTIntr, GPIOIntr, SPIIntr;\n",
         "  logic                        UARTIntr, GPIOIntr, SPIIntr, ACCIntr;\n")
    edit(p, "  logic [6:0]                  PSEL;", "  logic [7:0]                  PSEL;")
    edit(p, "  logic [6:0]                  PREADY;\n  logic [6:0][P.XLEN-1:0]      PRDATA;",
         "  logic [7:0]                  PREADY;\n  logic [7:0][P.XLEN-1:0]      PRDATA;")
    edit(p, "  assign {HSELPWM, HSELSPI, HSELSDC, HSELPLIC, HSELUART, HSELGPIO, HSELCLINT, HSELRam, HSELBootRom, HSELEXT, HSELIROM, HSELDTIM} = HSELRegions[12:1];",
         "  assign {HSELACC, HSELPWM, HSELSPI, HSELSDC, HSELPLIC, HSELUART, HSELGPIO, HSELCLINT, HSELRam, HSELBootRom, HSELEXT, HSELIROM, HSELDTIM} = HSELRegions[13:1];")
    edit(p, "  ahbapbbridge #(P, 7) ahbapbbridge (\n    .HCLK, .HRESETn, .HSEL({HSELPWM,",
         "  ahbapbbridge #(P, 8) ahbapbbridge (\n    .HCLK, .HRESETn, .HSEL({HSELACC, HSELPWM,")
    edit(p, "HSELSPI | HSELSDC | HSELPWM; // if any",
         "HSELSPI | HSELSDC | HSELPWM | HSELACC; // if any")
    edit(p, ".SPIIntr, .PWMIntr, .MExtInt, .SExtInt);", ".SPIIntr, .PWMIntr, .ACCIntr, .MExtInt, .SExtInt);")
    edit(p, "  // AHB Read Multiplexer",
         "  // fusion accelerator: APB slave on bridge slot 7, AHB master out to the SoC arbiter\n"
         "  if (P.ACC_SUPPORTED == 1) begin : acc\n"
         "    acc_wally #(P) acc(\n"
         "      .PCLK, .PRESETn, .PSEL(PSEL[7]), .PADDR(PADDR[11:0]), .PWDATA, .PSTRB, .PWRITE, .PENABLE,\n"
         "      .PRDATA(PRDATA[7]), .PREADY(PREADY[7]), .ACCIntr,\n"
         "      .HADDR(AccHADDR), .HTRANS(AccHTRANS), .HWRITE(AccHWRITE), .HSIZE(AccHSIZE), .HBURST(AccHBURST),\n"
         "      .HPROT(AccHPROT), .HMASTLOCK(AccHMASTLOCK), .HWDATA(AccHWDATA), .HWSTRB(AccHWSTRB),\n"
         "      .HRDATA, .HREADY(AccHREADY), .HRESP);\n"
         "  end else begin : acc\n"
         "    assign ACCIntr = 1'b0;\n"
         "    assign {AccHADDR, AccHTRANS, AccHWRITE, AccHSIZE, AccHBURST, AccHPROT, AccHMASTLOCK, AccHWDATA, AccHWSTRB} = '0;\n"
         "  end\n\n  // AHB Read Multiplexer")
    edit(p, "  flopenl #(13) hseldelayreg(HCLK, ~HRESETn, HREADY, {HSELRegions[12:1], HSELNone}, 13'b1,\n    {HSELPWMD,",
         "  flopenl #(14) hseldelayreg(HCLK, ~HRESETn, HREADY, {HSELRegions[13:1], HSELNone}, 14'b1,\n    {HSELACCD, HSELPWMD,")
    edit(p, "  flopenr #(1) hselbridgedelayreg", "  /* verilator lint_off UNUSEDSIGNAL */ // HSELACCD: the accelerator answers through the bridge\n  flopenr #(1) hselbridgedelayreg", )

    # ---------------------------------------------------------------- SoC: arbiter
    p = W / "src/wally/wallypipelinedsoc.sv"
    edit(p, "  logic                       MExtInt, SExtInt;  // from PLIC\n",
         "  logic                       MExtInt, SExtInt;  // from PLIC\n"
         "  // core bus master before arbitration, accelerator DMA master\n"
         "  logic [P.PA_BITS-1:0]       CoreHADDR, AccHADDR;\n"
         "  logic [P.AHBW-1:0]          CoreHWDATA, AccHWDATA;\n"
         "  logic [P.XLEN/8-1:0]        CoreHWSTRB, AccHWSTRB;\n"
         "  logic                       CoreHWRITE, AccHWRITE, CoreHMASTLOCK, AccHMASTLOCK, CoreHREADY, AccHREADY;\n"
         "  logic [2:0]                 CoreHSIZE, AccHSIZE, CoreHBURST, AccHBURST;\n"
         "  logic [3:0]                 CoreHPROT, AccHPROT;\n"
         "  logic [1:0]                 CoreHTRANS, AccHTRANS;\n")
    edit(p, "    .HRDATA, .HREADY, .HRESP, .HCLK, .HRESETn, .HADDR, .HWDATA, .HWSTRB,\n    .HWRITE, .HSIZE, .HBURST, .HPROT, .HTRANS, .HMASTLOCK, .ExternalStall\n  );",
         "    .HRDATA, .HREADY(CoreHREADY), .HRESP, .HCLK, .HRESETn, .HADDR(CoreHADDR), .HWDATA(CoreHWDATA),\n"
         "    .HWSTRB(CoreHWSTRB), .HWRITE(CoreHWRITE), .HSIZE(CoreHSIZE), .HBURST(CoreHBURST), .HPROT(CoreHPROT),\n"
         "    .HTRANS(CoreHTRANS), .HMASTLOCK(CoreHMASTLOCK), .ExternalStall\n  );\n\n"
         "  // two-master AHB-Lite arbiter: core (M0) and fusion accelerator DMA (M1)\n"
         "  if (P.BUS_SUPPORTED & P.ACC_SUPPORTED) begin : accarb\n"
         "    acc_ahb_arb #(.AW(P.PA_BITS), .DW(P.AHBW)) arb(.HCLK, .HRESETn,\n"
         "      .m0_haddr(CoreHADDR), .m0_htrans(CoreHTRANS), .m0_hwrite(CoreHWRITE), .m0_hsize(CoreHSIZE),\n"
         "      .m0_hburst(CoreHBURST), .m0_hprot(CoreHPROT), .m0_hmastlock(CoreHMASTLOCK), .m0_hwdata(CoreHWDATA),\n"
         "      .m0_hwstrb(CoreHWSTRB), .m0_hready(CoreHREADY),\n"
         "      .m1_haddr(AccHADDR), .m1_htrans(AccHTRANS), .m1_hwrite(AccHWRITE), .m1_hsize(AccHSIZE),\n"
         "      .m1_hburst(AccHBURST), .m1_hprot(AccHPROT), .m1_hmastlock(AccHMASTLOCK), .m1_hwdata(AccHWDATA),\n"
         "      .m1_hwstrb(AccHWSTRB), .m1_hready(AccHREADY),\n"
         "      .s_haddr(HADDR), .s_htrans(HTRANS), .s_hwrite(HWRITE), .s_hsize(HSIZE), .s_hburst(HBURST),\n"
         "      .s_hprot(HPROT), .s_hmastlock(HMASTLOCK), .s_hwdata(HWDATA), .s_hwstrb(HWSTRB),\n"
         "      .s_hready(HREADY), .grant_m1());\n"
         "  end else begin : noaccarb\n"
         "    assign {HADDR, HTRANS, HWRITE, HSIZE, HBURST, HPROT, HMASTLOCK, HWDATA, HWSTRB} =\n"
         "           {CoreHADDR, CoreHTRANS, CoreHWRITE, CoreHSIZE, CoreHBURST, CoreHPROT, CoreHMASTLOCK, CoreHWDATA, CoreHWSTRB};\n"
         "    assign CoreHREADY = HREADY;\n"
         "    assign AccHREADY  = 1'b0;\n"
         "  end")
    edit(p, ".SDCIn, .SDCCmd, .SDCCS, .SDCCLK, .PWMGPIO);\n  end else begin",
         ".SDCIn, .SDCCmd, .SDCCS, .SDCCLK, .PWMGPIO,\n"
         "      .AccHADDR, .AccHTRANS, .AccHWRITE, .AccHSIZE, .AccHBURST, .AccHPROT, .AccHMASTLOCK, .AccHWDATA,\n"
         "      .AccHWSTRB, .AccHREADY);\n  end else begin")
    edit(p, "            MTIME_CLINT, GPIOOUT, GPIOEN, UARTSout, SPIOut, SPICS, SPICLK, SDCCmd, SDCCS, SDCCLK, PWMGPIO} = '0;",
         "            MTIME_CLINT, GPIOOUT, GPIOEN, UARTSout, SPIOut, SPICS, SPICLK, SDCCmd, SDCCS, SDCCLK, PWMGPIO} = '0;\n"
         "    assign {AccHADDR, AccHTRANS, AccHWRITE, AccHSIZE, AccHBURST, AccHPROT, AccHMASTLOCK, AccHWDATA, AccHWSTRB} = '0;")

    # ---------------------------------------------------------------- accelerator sources
    d = W / "src/acc"
    d.mkdir(exist_ok=True)
    for f in ["acc_mem", "acc_engine", "acc_fusion", "acc_sqi", "acc_dma", "acc_ahb_arb", "acc_top",
              "acc_sram_sp"]:
        src = (A / "rtl" / f"{f}.v").read_text()
        (d / f"{f}.sv").write_text("/* verilator lint_off WIDTH */\n" + src)
    src = (A / "rtl/gen/acc_desc_rom.v").read_text()
    (d / "acc_desc_rom.sv").write_text("/* verilator lint_off WIDTH */\n" + src)
    shutil.copy(Path(__file__).resolve().parent / "acc_wally.sv", d / "acc_wally.sv")
    for f in ["rtl/acc_defines.vh", "rtl/gen/acc_cfg.vh", "rtl/gen/acc_sram_macros.vh"]:
        shutil.copy(A / f, W / "config/shared" / Path(f).name)
    print(f"accelerator added to {W}")


if __name__ == "__main__":
    main()
