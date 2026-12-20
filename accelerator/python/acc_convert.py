#!/usr/bin/env python3
"""Convert train_model.py output (weights.npz + config.json) into what the accelerator RTL needs.
 
    python acc_convert.py --weights model/weights.npz --config model/config.json \
        --calib model/cache_10s_5s.npz --out acc_out \
        --emit-rtl rtl/gen --emit-specs sram
 
What it does
  1. folds BatchNorm into the convolutions, quantises every weight to int8 (per output channel),
  2. calibrates int8 activation ranges on real windows from the training cache (--calib), or on
     synthetic windows if no cache is given (works, but use the cache for the real chip),
  3. builds the requantisation (multiplier, shift), GELU look-up tables and the fusion power table,
  4. checks the integer model against the float model (and the labels, with --calib),
  5. writes:
       <out>/mem/w.hex  p.hex  lut.hex  plut.hex   memory images, one word per line (hex), for
                                                  $readmemh, the testbench and the firmware
       <out>/sw/acc_weights.h                     the same images as C arrays + scales + CSR values
       <out>/quant.pkl                            everything the bit-exact model needs (acc_testvec.py)
       <out>/report.txt                           sizes, scales and accuracy
     with --emit-rtl DIR (only needed when the network SHAPE changes):
       DIR/acc_cfg.vh  DIR/acc_desc_rom.v  DIR/acc_sram_macros.vh  DIR/sram_macros.txt  DIR/sram_macros.tcl
     with --emit-specs DIR (memory compiler inputs):
       DIR/ram_<depth>x<width>/ram_<depth>x<width>.spec   one folder + spec per distinct macro
       DIR/run_compiler.sh                                 (only with --compiler) runs them all
 
SRAM macro planning
  Every memory is split into NB equal banks, each bank ONE macro. The mux (4/8/16/32), the bank
  depth and NB are chosen so that every macro is inside the compiler limits (SRAM_LIMITS: words per mux,
  bits per mux, total bits; generic values, see there). --sram-type selects the
  limit table (dp = dual port, sp = single port). Fewest macros wins, then
  least padding, then the mux closest to --sram-mux-pref. --sram-mux forces one mux.
"""
 
import argparse
import json
import math
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
 
# one BLAS thread per call: acc_model runs the batches on its own threads (ACC_THREADS, default all
# cores), which beats BLAS threading on these small GEMMs. Must be set before numpy is imported.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
 
sys.path.insert(0, str(Path(__file__).resolve().parent))
import acc_model as am  # noqa: E402
 
MAX_MACRO = 8192  # kept for other scripts; the real limit now depends on mux / compiler
MIN_MACRO = 128
 
# descriptor encodings (must match rtl/acc_engine.v)
OP_CONV, OP_POOL = 0, 1
MODE_ACT, MODE_EMB, MODE_LOGIT = 0, 1, 2
MEM_IN, MEM_A, MEM_B = 0, 1, 2
 
# ------------------------------------------------------------------ compiler limits
# mux -> (min words, max words, max bits); total_bits = (min, max) bits of one macro.
# GENERIC values: the limits of the memory compiler used for the paper are covered by an NDA.
# Replace them with the limits of your own SRAM compiler before generating macros.
SRAM_LIMITS = {
    "dp": dict(mux={4: (128, 16384, 144), 8: (128, 16384, 144), 16: (128, 16384, 144)},
               total_bits=(256, 1 << 20)),
    "sp": dict(mux={4: (128, 16384, 144), 8: (128, 16384, 144), 16: (128, 16384, 144),
                    32: (128, 16384, 144)},
               total_bits=(256, 1 << 20)),
}

# Minimal spec: only the keys acc_convert.py reads. Pass --spec-template with the spec file
# format of your own SRAM compiler to generate real compiler inputs (--emit-specs).
DEFAULT_SPEC = """\
instname=ram
words=256
bits=64
mux=8
bmux=off
atf=off
retention=on
power_gating=on
write_thru=on
"""
 
 
# ------------------------------------------------------------------ memory layout
def build_layout(arch, sram=None):
    """Op list and base addresses. Depends only on the network shape (and the macro limits)."""
    sram = sram or {}
    mods = arch["mods"]
    ops, lay = [], dict(in_base={}, op_start={})
    wptr = pptr = lutn = 0
    inptr = 0
    a_need = b_need = 0
    for m in mods:
        lay["in_base"][m] = inptr
        inptr += arch["cin"][m] * arch["lin"][m]
    for m in mods:
        lay["op_start"][m] = len(ops)
        chain = [(MEM_IN, MEM_A), (MEM_A, MEM_B), (MEM_B, MEM_A), (MEM_A, MEM_B)]
        for blk, (src, dst) in enumerate(chain):
            L = arch["layers"][m][blk]
            ng = math.ceil(L["cout"] / am.LANES)
            ops.append(dict(name=f"{m}.conv{blk}", type=OP_CONV, mode=MODE_ACT, src=src, dst=dst,
                            src_base=lay["in_base"][m] if src == MEM_IN else 0, dst_base=0,
                            cin=L["cin"], cout=L["cout"], k=L["k"], stride=L["stride"],
                            pad=L["pad"], lin=L["lin"], lout=L["lout"], wbase=wptr, pbase=pptr,
                            lutbase=lutn * 256, slot=mods.index(m), pool_r=0))
            wptr += ng * L["cin"] * L["k"]
            pptr += ng * am.LANES
            lutn += 1
            out = L["cout"] * L["lout"]
            if dst == MEM_A:
                a_need = max(a_need, out)
            else:
                b_need = max(b_need, out)
        L4 = arch["layers"][m][3]
        ops.append(dict(name=f"{m}.pool", type=OP_POOL, mode=MODE_ACT, src=MEM_B, dst=MEM_A,
                        src_base=0, dst_base=0, cin=L4["cout"], cout=L4["cout"], k=1, stride=1,
                        pad=0, lin=L4["lout"], lout=1, wbase=0, pbase=0, lutbase=0,
                        slot=mods.index(m),
                        pool_r=int(round((1 << am.POOL_SH) / L4["lout"]))))
        a_need = max(a_need, 2 * L4["cout"])
        cin = 2 * L4["cout"]
        ng = math.ceil(arch["emb"] / am.LANES)
        ops.append(dict(name=f"{m}.proj", type=OP_CONV, mode=MODE_EMB, src=MEM_A, dst=MEM_A,
                        src_base=0, dst_base=0, cin=cin, cout=arch["emb"], k=1, stride=1, pad=0,
                        lin=1, lout=1, wbase=wptr, pbase=pptr, lutbase=0, slot=mods.index(m),
                        pool_r=0))
        wptr += ng * cin
        pptr += ng * am.LANES
    lay["head_op"] = len(ops)
    ng = math.ceil(arch["ncls"] / am.LANES)
    ops.append(dict(name="head", type=OP_CONV, mode=MODE_LOGIT, src=MEM_B, dst=MEM_B, src_base=0,
                    dst_base=0, cin=arch["emb"], cout=arch["ncls"], k=1, stride=1, pad=0, lin=1,
                    lout=1, wbase=wptr, pbase=pptr, lutbase=0, slot=0, pool_r=0))
    wptr += ng * arch["emb"]
    pptr += ng * am.LANES
    b_need = max(b_need, arch["emb"])
    lay["ops"] = ops
    lay["need"] = dict(W=wptr, P=pptr, LUT=lutn * 256, PLUT=256, IN=inptr, A=a_need, B=b_need)
    lay["width"] = dict(W=8 * am.LANES, P=64, LUT=8, PLUT=16, IN=8, A=8, B=8)
    plans = {k: bank_plan(lay["need"][k], lay["width"][k], sram.get("type", "dp"),
                          sram.get("mux"), sram.get("pref", 8))
             for k in lay["need"]}
    lay["banks"] = {k: (p[0], p[1]) for k, p in plans.items()}   # (n_banks, bank_depth)
    lay["mux"] = {k: p[2] for k, p in plans.items()}
    return lay
 
 
def bank_plan(need, width, sram_type="dp", force_mux=None, pref_mux=8, granule=256):
    """-> (n_banks, bank_depth, mux). Each bank is one macro inside the compiler limits:
    words per mux, bits per mux and total bits. Depth is a multiple of `granule` (128 for tiny
    memories), so rows = depth / mux is always an integer."""
    lim = SRAM_LIMITS[sram_type]
    tlo, thi = lim["total_bits"]
    best = None
    for mux, (minw, maxw, maxb) in lim["mux"].items():
        if force_mux and mux != force_mux:
            continue
        if width < 2 or width > maxb:
            continue
        nb = max(1, math.ceil(need / maxw))
        while True:
            d = math.ceil(need / nb)
            d = 128 if d <= 128 else math.ceil(d / granule) * granule
            d = max(d, minw, 128 * math.ceil(tlo / width / 128))
            if d * width <= thi or d <= minw:
                break
            nb += 1                                    # too many bits for one macro: more banks
        if d > maxw or not (tlo <= d * width <= thi):
            continue
        key = (nb, nb * d, abs(math.log2(mux / pref_mux)), -mux)
        if best is None or key < best[0]:
            best = (key, nb, d, mux)
    if best is None:
        raise ValueError(f"no {sram_type} macro fits {need} words x {width} bits"
                         + (f" at mux {force_mux}" if force_mux else "")
                         + f" (max width {max(v[2] for v in lim['mux'].values())} bits)")
    return best[1], best[2], best[3]
 
 
# ------------------------------------------------------------------ memory images
def images(Q, lay):
    ops = lay["ops"]
    W = np.zeros(lay["need"]["W"], dtype=object)
    P = np.zeros(lay["need"]["P"], dtype=object)
    LUT = np.zeros(lay["need"]["LUT"], dtype=np.int64)
    for op in ops:
        if op["type"] != OP_CONV:
            continue
        q = Q["ops"][op["name"]]
        w = q["w"]  # (cout, cin, k)
        ng = math.ceil(op["cout"] / am.LANES)
        a = op["wbase"]
        for g in range(ng):
            for ci in range(op["cin"]):
                for k in range(op["k"]):
                    word = 0
                    for l in range(am.LANES):
                        co = g * am.LANES + l
                        if co < op["cout"]:
                            word |= (int(w[co, ci, k]) & 0xFF) << (8 * l)
                    W[a] = word
                    a += 1
        for co in range(op["cout"]):
            P[op["pbase"] + co] = ((int(q["sh"][co]) & 0x3F) << 48) | (
                (int(q["M"][co]) & 0xFFFF) << 32) | (int(q["bias"][co]) & 0xFFFFFFFF)
        if op["mode"] == MODE_ACT:
            LUT[op["lutbase"] : op["lutbase"] + 256] = q["lut"] & 0xFF
    return dict(W=W, P=P, LUT=LUT, PLUT=Q["plut"].copy())
 
 
def write_hex(path, data, width):
    nd = width // 4
    with open(path, "w") as f:
        for v in data:
            f.write(f"{int(v):0{nd}x}\n")
 
 
def zq_csr(Q):
    return ((Q["zsh"] & 0x3F) << 16) | (Q["zM"] & 0xFFFF)
 
 
def write_c_header(path, Q, lay, img):
    a = Q["arch"]
    L = []
    L.append("/* Generated by acc_convert.py - do not edit. Weights for the fusion accelerator. */")
    L.append("#ifndef ACC_WEIGHTS_H\n#define ACC_WEIGHTS_H\n#include <stdint.h>\n")
    L.append(f"#define ACC_N_CLASSES {a['ncls']}")
    if a.get("labels"):
        L.append("static const char *const acc_labels[] = {" +
                 ", ".join(f'"{x}"' for x in a["labels"]) + "};")
    L.append(f"#define ACC_ZQ_CSR 0x{zq_csr(Q):08x}u  /* write to ACC_REG_ZQ */")
    L.append(f"#define ACC_MOD_PRESENT 0x{sum(1 << am.MODS.index(m) for m in a['mods']):x}u")
    for m in am.MODS:
        if m in a["mods"]:
            L.append(f"/* {m.upper()}: {a['cin'][m]} ch x {a['lin'][m]} samples, int8 = round(x / scale) */")
            L.append(f"#define ACC_{m.upper()}_IN_SCALE {Q['scales'][m + '.in']:.9g}f")
            L.append(f"#define ACC_{m.upper()}_IN_BASE {lay['in_base'][m]}u")
            L.append(f"#define ACC_{m.upper()}_IN_CH {a['cin'][m]}u")
            L.append(f"#define ACC_{m.upper()}_IN_LEN {a['lin'][m]}u")
    L.append(f"#define ACC_IN_BYTES {lay['need']['IN']}u  /* input buffer image for AUTO_IN */")
    L.append(f"#define ACC_LOGIT_SCALE {Q['scales']['logit']:.9g}f\n")
 
    def arr(name, ctype, data, per=8):
        L.append(f"#define {name.upper()}_WORDS {len(data)}u")
        L.append(f"static const {ctype} {name}[{len(data)}] __attribute__((aligned(64))) = {{")
        nd = {"uint64_t": 16, "uint16_t": 4, "uint8_t": 2}[ctype]
        suf = "ull" if ctype == "uint64_t" else ""
        for i in range(0, len(data), per):
            L.append("  " + ", ".join(f"0x{int(v):0{nd}x}{suf}" for v in data[i : i + per]) + ",")
        L.append("};\n")
 
    arr("acc_w_img", "uint64_t", img["W"], 4)
    arr("acc_p_img", "uint64_t", img["P"], 4)
    arr("acc_lut_img", "uint8_t", img["LUT"], 16)
    arr("acc_plut_img", "uint16_t", img["PLUT"], 12)
    L.append("#endif")
    Path(path).write_text("\n".join(L) + "\n")
 
 
# ------------------------------------------------------------------ SRAM macros: spec + wrapper
def parse_spec(text):
    """key=value (or 'key value') lines -> ordered dict; '#' lines are comments."""
    d = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
        else:
            k, _, v = line.partition(" ")
        d[k.strip()] = v.strip()
    return d
 
 
def build_base_spec(args):
    base = parse_spec(Path(args.spec_template).read_text() if args.spec_template else DEFAULT_SPEC)
    base["write_thru"] = args.write_thru
    for kv in args.spec_set or []:
        k, _, v = kv.partition("=")
        base[k.strip()] = v.strip()
    bad = [k for k, v in (("redundancy", "on"), ("pipeline", "on"), ("write_mask", "on"))
           if base.get(k) == v]
    if base.get("ser", "none") != "none":
        bad.append("ser")
    if bad:
        sys.exit(f"spec options not supported by the generated wrapper / limit tables: {bad}")
    return base
 
 
def make_spec(base, name, dep, w, mux, sram_type):
    s = dict(base)
    s.update({"instname": name, "words": dep, "bits": w, "mux": mux, "synopsys.libname": name})
    if sram_type == "sp":
        s.pop("dpccm", None)                      # dual-port only
    stamp = datetime.now(timezone.utc).strftime("%a %b %d %H:%M:%S UTC %Y")
    out = ["#user spec file, generated by acc_convert.py", f"#{stamp}"]
    out += [f"{k}={v}" for k, v in s.items()]
    return "\n".join(out) + "\n"
 
 
def macro_name(fmt, dep, w, mux):
    return fmt.format(depth=dep, width=w, mux=mux)
 
 
def macro_conns(sram_type, pin_style, dep, spec):
    """Port connections for one macro inside acc_sram_sp (clk en we addr wdata rdata, WIDTH)."""
    if pin_style == "tsmc":
        return [".CLK(clk)", ".CEB(~en)", ".WEB(~we)", ".A(addr)", ".D(wdata)",
                ".BWEB({WIDTH{1'b0}})", ".Q(rdata)"]
    m = max(1, (dep - 1).bit_length())            # address bits
    z = "{WIDTH{1'b0}}"
    za = f"{{{m}{{1'b0}}}}"
    bmux = spec.get("bmux") == "on"
    ports = ["A", "B"] if sram_type == "dp" else [""]
    c = []
    for p in ports:
        active = p in ("A", "")
        c += [f".CLK{p}({'clk' if active else chr(49) + chr(39) + 'b0'})",
              f".CEN{p}({'~en' if active else chr(49) + chr(39) + 'b1'})",
              f".WEN{p}({'~we' if active else chr(49) + chr(39) + 'b1'})",
              f".A{p}({'addr' if active else za})",
              f".D{p}({'wdata' if active else z})",
              f".Q{p}({'rdata' if active else ''})",
              f".EMA{p}(3'b000)"]
        if bmux:
            c += [f".TEN{p}(1'b1)", f".TCEN{p}(1'b1)", f".TWEN{p}(1'b1)", f".TA{p}({za})",
                  f".TD{p}({z})", f".TQ{p}({z})", f".BEN{p}(1'b1)", f".CENY{p}()",
                  f".WENY{p}()", f".AY{p}()", f".DY{p}()"]
    if spec.get("atf") == "on":
        c += [".WBT(1'b0)", ".RDT(1'b0)"]
    if spec.get("retention", "on") == "on":
        c += [".RETN(retn)"]                      # 1 = normal, 0 = retention (contents kept)
    if spec.get("power_gating", "off") == "on":
        c += [".PGEN(pgen)"]                      # 1 (with RETN=1) = power-down, contents lost
    return c
 
 
def macro_table(lay, sram_fmt):
    """(depth, width) -> dict(name, mux, users) for the distinct macros of this layout."""
    macros = {}
    for k in ("W", "P", "LUT", "PLUT", "IN", "A", "B"):
        nb, dep = lay["banks"][k]
        w, mux = lay["width"][k], lay["mux"][k]
        mm = macros.setdefault((dep, w), dict(name=macro_name(sram_fmt, dep, w, mux), mux=mux,
                                              users=[]))
        if mm["mux"] != mux:
            raise ValueError(f"{dep}x{w} planned with two different mux values; use --sram-mux")
        mm["users"].append(f"{k} x{nb}")
    return macros
 
 
def emit_specs(d, lay, sram_fmt, sram, compiler=None):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for (dep, w), mm in macro_table(lay, sram_fmt).items():
        sub = d / mm["name"]
        sub.mkdir(exist_ok=True)
        (sub / f"{mm['name']}.spec").write_text(
            make_spec(sram["spec"], mm["name"], dep, w, mm["mux"], sram["type"]))
        print(f"  spec {sub / (mm['name'] + '.spec')}: {dep} x {w}, mux {mm['mux']}")
    if compiler:
        sh = ["#!/bin/sh", "# run the memory compiler once per macro folder", "set -e",
              'cd "$(dirname "$0")"',
              'for d in */; do d=${d%/}; (cd "$d" && ' + f'{compiler} all -spec "$d.spec"); done']
        p = d / "run_compiler.sh"
        p.write_text("\n".join(sh) + "\n")
        p.chmod(0o755)
 
 
# ------------------------------------------------------------------ RTL configuration
def emit_rtl(d, Q, lay, sram_fmt, sram):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    a = Q["arch"]
    mods = a["mods"]
    present = sum(1 << am.MODS.index(m) for m in mods)
    v = ["// Generated by acc_convert.py --emit-rtl. Network SHAPE only (no weights).",
         f"// modalities {','.join(mods)}  emb {a['emb']}  classes {a['ncls']}  "
         f"window {a['window_s']} s",
         f"localparam integer ACC_LANES      = {am.LANES};",
         f"localparam integer ACC_EMB        = {a['emb']};",
         f"localparam integer ACC_NCLS       = {a['ncls']};",
         f"localparam [2:0]   ACC_MOD_PRESENT = 3'b{present:03b};",
         f"localparam integer ACC_EEG_NCH    = {a['cin']['eeg']};",
         f"localparam integer ACC_HEAD_OP    = {lay['head_op']};",
         f"localparam integer ACC_NOPS       = {len(lay['ops'])};",
         ]
    for m in am.MODS:
        v.append(f"localparam integer ACC_OPS_{m.upper()} = {lay['op_start'].get(m, 0)};")
    for k in ("W", "P", "LUT", "PLUT", "IN", "A", "B"):
        nb, dep = lay["banks"][k]
        v.append(f"localparam integer ACC_{k}_W  = {lay['width'][k]};")
        v.append(f"localparam integer ACC_{k}_NB = {nb};")
        v.append(f"localparam integer ACC_{k}_BD = {dep};")
        v.append(f"localparam integer ACC_{k}_N  = {lay['need'][k]};   // words used")
    # SQI coefficients
    co = am.sqi_coeffs({m: a["fs"][m] for m in mods})
    v.append("// SQI IIR coefficients, signed Q2.29: [mod][filter band/all][section][b0 b1 b2 a1 a2]")
    v.append("function automatic signed [31:0] acc_sqi_coef(input [1:0] mod, input f, input s,"
             " input [2:0] i);")
    v.append("  reg [7:0] k; begin k = {mod, f, s, i}; acc_sqi_coef = 32'sd0; case (k)")
    for mi, m in enumerate(am.MODS):
        if m not in mods:
            continue
        for f in range(2):
            for s in range(2):
                for i in range(5):
                    c = int(co[m][f][s][i])
                    key = (mi << 5) | (f << 4) | (s << 3) | i
                    sign = "-" if c < 0 else ""
                    v.append(f"    8'd{key}: acc_sqi_coef = {sign}32'sd{abs(c)};")
    v.append("    default: acc_sqi_coef = 32'sd0; endcase end endfunction")
    (d / "acc_cfg.vh").write_text("\n".join(v) + "\n")
 
    # descriptor ROM
    r = ["// Generated by acc_convert.py --emit-rtl: layer descriptor ROM.",
         "module acc_desc_rom (",
         "  input  wire [5:0]  idx,",
         "  output reg         op_type,   // 0 conv, 1 pool",
         "  output reg  [1:0]  mode,      // 0 int8 act + GELU LUT, 1 int16 embedding, 2 logits",
         "  output reg  [1:0]  src,       // 0 IN, 1 A, 2 B",
         "  output reg  [1:0]  dst,",
         "  output reg  [15:0] src_base,",
         "  output reg  [15:0] dst_base,",
         "  output reg  [9:0]  cin,",
         "  output reg  [9:0]  cout,",
         "  output reg  [3:0]  k,",
         "  output reg  [1:0]  stride,",
         "  output reg  [3:0]  pad,",
         "  output reg  [15:0] lin,",
         "  output reg  [15:0] lout,",
         "  output reg  [17:0] wbase,",
         "  output reg  [13:0] pbase,",
         "  output reg  [13:0] lutbase,",
         "  output reg  [1:0]  slot,",
         "  output reg  [23:0] pool_r",
         ");",
         "  always @(*) begin",
         "    {op_type,mode,src,dst,src_base,dst_base,cin,cout,k,stride,pad,lin,lout,wbase,pbase,"
         "lutbase,slot,pool_r} = 0;",
         "    case (idx)"]
    for i, op in enumerate(lay["ops"]):
        r.append(f"      6'd{i}: begin // {op['name']}")
        r.append(f"        op_type={op['type']}; mode={op['mode']}; src={op['src']}; dst={op['dst']};"
                 f" src_base={op['src_base']}; dst_base={op['dst_base']};")
        r.append(f"        cin={op['cin']}; cout={op['cout']}; k={op['k']}; stride={op['stride']};"
                 f" pad={op['pad']}; lin={op['lin']}; lout={op['lout']};")
        r.append(f"        wbase={op['wbase']}; pbase={op['pbase']}; lutbase={op['lutbase']};"
                 f" slot={op['slot']}; pool_r={op['pool_r']};")
        r.append("      end")
    r += ["      default: ;", "    endcase", "  end", "endmodule"]
    (d / "acc_desc_rom.v").write_text("\n".join(r) + "\n")
 
    # SRAM macros: one per distinct (depth, width)
    macros = macro_table(lay, sram_fmt)
    s = ["// Generated by acc_convert.py --emit-rtl: SRAM macro selection for acc_sram_sp.",
         f"// Compiler: {sram['type']} ({sram['pin_style']} pin names). Every macro is used with a",
         "// 1-cycle read latency. Port B (dp) and all test / margin pins are tied off.",
         "// Check the pin list against the generated <name>.v of your compiler run."]
    first = True
    for (dep, w), mm in macros.items():
        kw = "if" if first else "else if"
        first = False
        s.append(f"{kw} (DEPTH == {dep} && WIDTH == {w}) begin : g_{mm['name']}  "
                 f"// mux {mm['mux']}, {', '.join(mm['users'])}")
        conns = macro_conns(sram["type"], sram["pin_style"], dep, sram["spec"])
        s.append(f"  {mm['name']} u_macro (")
        s.append("    " + ",\n    ".join(conns))
        s.append("  );")
        s.append("end")
    s.append("else begin : g_no_macro")
    s.append("  initial $display(\"ERROR acc_sram_sp: no macro for %0dx%0d\", DEPTH, WIDTH);")
    s.append("end")
    (d / "acc_sram_macros.vh").write_text("\n".join(s) + "\n")
    lst = [f"# SRAM macros to generate with the memory compiler ({sram['type']})",
           "# name depth width mux users"]
    for (dep, w), mm in macros.items():
        lst.append(f"{mm['name']} {dep} {w} {mm['mux']} {';'.join(mm['users'])}")
    (d / "sram_macros.txt").write_text("\n".join(lst) + "\n")
    tcl = ["# Generated: SRAM macro names (sourced by syn/ and pnr/ scripts)",
           "set ACC_SRAM_MACROS [list " + " ".join(mm["name"] for mm in macros.values()) + "]"]
    (d / "sram_macros.tcl").write_text("\n".join(tcl) + "\n")
 
 
# ------------------------------------------------------------------ calibration data
_NPZ = {}


def read_npz(path, keys):
    """Arrays of an npz, each decompressed once per process (an NpzFile inflates the whole member
    on every access), the large ones in parallel (zlib releases the GIL)."""
    c = _NPZ.setdefault(str(Path(path).resolve()), {})
    need = [k for k in keys if k not in c]

    def one(k):
        with np.load(path, allow_pickle=False) as d:
            return d[k]

    if need:
        with ThreadPoolExecutor(len(need)) as ex:
            c.update(zip(need, ex.map(one, need)))
    return {k: c[k] for k in keys}


def load_calib(path, arch, n, seed=0):
    d = read_npz(path, ["y"] + [f"{p}_{m}" for m in arch["mods"] for p in ("x", "q")])
    bad = [f"{m}: cache {d[f'x_{m}'].shape[-1]} vs model {arch['lin'][m]}"
           for m in arch["mods"] if d[f"x_{m}"].shape[-1] != arch["lin"][m]]
    if bad:
        sys.exit(f"calibration cache {path} window length does not match the network input "
                 f"(samples per window, {'; '.join(bad)}): use the cache for this window size")
    N = len(d["y"])
    idx = np.sort(np.random.default_rng(seed).choice(N, min(n, N), replace=False))
    xs = {m: d[f"x_{m}"][idx].astype(np.float64) for m in arch["mods"]}
    qs = {m: d[f"q_{m}"][idx].astype(np.float64) for m in arch["mods"]}
    y = d["y"][idx]
    return xs, qs, y
 
 
def synth_calib(arch, n, seed=0):
    """Placeholder windows when no cache is given: robust-scaled signals are ~N(0, 0.74)."""
    rng = np.random.default_rng(seed)
    xs = {}
    for m in arch["mods"]:
        L = arch["lin"][m]
        t = np.arange(L) / arch["fs"][m]
        f = rng.uniform(0.5, 12, size=(n, arch["cin"][m], 1))
        x = np.sin(2 * np.pi * f * t) + 0.5 * rng.standard_normal((n, arch["cin"][m], L))
        xs[m] = np.clip(0.74 * x, -20, 20)
    qs = {m: rng.uniform(0.1, 1.0, n) for m in arch["mods"]}
    return xs, qs, None
 
 
# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="weights.npz from train_model.py")
    ap.add_argument("--config", help="config.json from train_model.py (default: next to weights)")
    ap.add_argument("--calib", help="cache_*.npz from train_model.py (real windows for calibration)")
    ap.add_argument("--calib-n", type=int, default=512, help="windows used for calibration")
    ap.add_argument("--eval-n", type=int, default=2000, help="windows for the float vs int check")
    ap.add_argument("--pct", type=float, default=99.99, help="activation range percentile")
    ap.add_argument("--out", default="acc_out")
    ap.add_argument("--emit-rtl", metavar="DIR", help="also write the RTL configuration files")
    ap.add_argument("--emit-specs", metavar="DIR",
                    help="write one <DIR>/<macro>/<macro>.spec folder per distinct SRAM macro")
    ap.add_argument("--compiler", metavar="EXE",
                    help="memory compiler executable; with --emit-specs also writes run_compiler.sh")
    ap.add_argument("--sram-name", default="ram_{depth}x{width}",
                    help="macro / folder name pattern; fields {depth} {width} {mux}")
    ap.add_argument("--sram-type", choices=("dp", "sp"), default="sp",
                    help="compiler limits to respect: dp = dual port, sp = single port")
    ap.add_argument("--sram-mux", type=int, choices=(4, 8, 16, 32),
                    help="force one mux for every macro (default: chosen per memory)")
    ap.add_argument("--sram-mux-pref", type=int, default=8, choices=(4, 8, 16, 32),
                    help="tie-break: mux closest to this one when several fit equally well")
    ap.add_argument("--pin-style", choices=("artisan", "tsmc"), default="artisan",
                    help="port names in acc_sram_macros.vh (artisan: CLK[A] CEN[A] WEN[A] A D Q ...)")
    ap.add_argument("--write-thru", choices=("on", "off"), default="on",
                    help="write_thru key of the generated specs (off fails tiling at some sizes)")
    ap.add_argument("--spec-template", metavar="FILE", help="spec file to start from (default: built in)")
    ap.add_argument("--spec-set", action="append", metavar="KEY=VALUE",
                    help="override a spec key in every generated spec (repeatable)")
    args = ap.parse_args()
 
    base = build_base_spec(args)
    sram = dict(type=args.sram_type, mux=args.sram_mux, pref=args.sram_mux_pref,
                pin_style=args.pin_style, spec=base)
 
    W = dict(np.load(args.weights))
    cfgp = Path(args.config) if args.config else Path(args.weights).with_name("config.json")
    cfg = json.loads(cfgp.read_text()) if cfgp.exists() else {}
    if not cfg:
        print(f"note: no {cfgp}; assuming 10 s windows at EEG 125 / ECG 128 / PPG 64 Hz")
    arch = am.arch_from_weights(W, cfg)
    lay = build_layout(arch, sram)
 
    if args.calib:
        xs, qs, _ = load_calib(args.calib, arch, args.calib_n, seed=0)
        src = f"{len(qs['eeg'])} windows from {args.calib}"
    else:
        xs, qs, _ = synth_calib(arch, min(args.calib_n, 256))
        src = "SYNTHETIC windows (pass --calib <cache.npz> for the real chip)"
    print(f"calibrating on {src}")
    Q = am.quantise(W, arch, xs, qs, pct=args.pct)
    img = images(Q, lay)
 
    out = Path(args.out)
    (out / "mem").mkdir(parents=True, exist_ok=True)
    (out / "sw").mkdir(parents=True, exist_ok=True)
    for k, wd in (("W", lay["width"]["W"]), ("P", 64), ("LUT", 8), ("PLUT", 16)):
        write_hex(out / "mem" / f"{k.lower()}.hex", img[k], wd)
    write_c_header(out / "sw" / "acc_weights.h", Q, lay, img)
    with open(out / "quant.pkl", "wb") as f:
        pickle.dump(dict(Q=Q, lay=lay, img=img), f)
    if args.emit_rtl:
        emit_rtl(args.emit_rtl, Q, lay, args.sram_name, sram)
    if args.emit_specs:
        emit_specs(args.emit_specs, lay, args.sram_name, sram, args.compiler)
 
    # ---- float vs integer check
    rep = [f"source weights: {args.weights}", f"calibration: {src}",
           f"modalities {arch['mods']}, emb {arch['emb']}, classes {arch['ncls']}, "
           f"gamma = exp(log_gamma) = {Q['gamma']:.4f}"]
    if args.calib:
        ex, eq, ey = load_calib(args.calib, arch, args.eval_n, seed=1)
    else:
        ex, eq, ey = synth_calib(arch, 64, seed=1)
    lf = am.float_forward(W, arch, ex, eq)
    xq = {m: am.quantise_input(Q, m, ex[m]) for m in arch["mods"]}
    q8 = {m: am.quality_to_q8(eq[m]) for m in arch["mods"]}
    li, ci, _ = am.int_forward(Q, xq, q8)
    agree = float((lf.argmax(1) == ci).mean())
    rep.append(f"float vs int8 accelerator model: same class on {agree:.1%} of {len(ci)} windows")
    if ey is not None and arch.get("labels"):
        lab = arch["labels"]
        if all(e in lab for e in ey):
            yy = np.array([lab.index(e) for e in ey])
            rep.append(f"accuracy (these windows, includes training participants): "
                       f"float {np.mean(lf.argmax(1) == yy):.3f}, int8 HW {np.mean(ci == yy):.3f}")
    rep.append(f"\nmemories (words x bits -> banks x macro depth, mux), compiler {args.sram_type}:")
    for k in ("W", "P", "LUT", "PLUT", "IN", "A", "B"):
        nb, d = lay["banks"][k]
        rep.append(f"  {k:<5} {lay['need'][k]:>6} x {lay['width'][k]:<3} -> {nb} x {d}  "
                   f"(mux {lay['mux'][k]})")
    tot_bits = sum(lay["need"][k] * lay["width"][k] for k in lay["need"])
    rep.append(f"  total {tot_bits / 8 / 1024:.1f} KiB")
    rep.append("\nscales: " + ", ".join(f"{k} {v:.4g}" for k, v in Q["scales"].items()))
    rep.append(f"ZQ CSR = 0x{zq_csr(Q):08x} (zM {Q['zM']}, zsh {Q['zsh']})")
    macs = 0
    for op in lay["ops"]:
        if op["type"] == OP_CONV:
            macs += math.ceil(op["cout"] / am.LANES) * op["lout"] * op["cin"] * op["k"]
    rep.append(f"MAC cycles per inference (all sensors on): {macs:,} (+ pooling, fusion, drain)")
    (out / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"\nwrote {out}/mem/*.hex, {out}/sw/acc_weights.h, {out}/quant.pkl, {out}/report.txt"
          + (f", RTL config in {args.emit_rtl}" if args.emit_rtl else "")
          + (f", specs in {args.emit_specs}" if args.emit_specs else ""))
 
 
if __name__ == "__main__":
    main()
 