// SRAM macro instances for acc_sram_sp (ACC_USE_SRAM builds without ACC_SRAM_BEHAV).
// Placeholder: the macros of the paper come from a memory compiler under NDA. Regenerate
// this file with `make convert` (python/acc_convert.py --emit-rtl) and adapt the port
// connections in acc_convert.py:macro_conns to your compiler. RTL simulation uses
// ACC_SRAM_BEHAV (behavioural model) and does not need this file.
if (1) begin : g_no_macro
  initial $display("ERROR acc_sram_sp: no SRAM macros configured for %0dx%0d", DEPTH, WIDTH);
end
