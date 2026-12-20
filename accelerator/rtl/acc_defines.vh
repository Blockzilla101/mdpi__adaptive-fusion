// ---------------------------------------------------------------------------------------------
// acc_defines.vh - build options for the fusion accelerator. Define these on the tool command
// line (iverilog -D..., Genus: set_attr hdl_verilog_defines / read_hdl -define) or uncomment.
//
//   ACC_USE_SRAM     every memory (weights, requant params, GELU LUTs, fusion table, activation
//                    buffers) is built from single-port SRAM macros (acc_sram_sp). Without it the
//                    same memories are flip-flop arrays (acc_ff_ram). Read latency is 1 cycle in
//                    both cases, so the rest of the RTL is identical.
//   ACC_SRAM_BEHAV   with ACC_USE_SRAM: use a behavioural model in place of the compiler macros
//                    (RTL simulation of the SRAM build without the macro Verilog models).
//   ACC_ICG_CELL     name of the library integrated clock-gating cell to instantiate in acc_icg,
//                    e.g. -DACC_ICG_CELL=CKLNQD4 for TSMC 65 nm (pins CP, E, TE, Q). Without it
//                    acc_icg is a latch + AND, which Genus maps to an ICG anyway.
//   ACC_NO_CG        tie every gated clock to the free-running clock (debug / FPGA).
// ---------------------------------------------------------------------------------------------
//`define ACC_USE_SRAM
//`define ACC_SRAM_BEHAV
