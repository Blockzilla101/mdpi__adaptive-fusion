#!/usr/bin/env python3
"""Test vectors for the RTL testbench, from the bit-exact integer model.

    python acc_testvec.py --quant acc_out/quant.pkl [--calib cache.npz] --out ../tb/vec

Writes <out>/{w,p,lut,plut}.hex (memory images), case<N>_in.hex (input buffer image),
case<N>_sqi.hex (raw samples streamed into SQI_DATA, hardware-SQI cases only) and cases.txt
(one line per case: settings and expected results). The cases cover the conditions of the
abstract: all sensors good, a sensor missing, a sensor corrupted below the threshold, all
sensors missing, and the hardware SQI path.

--fusion eq writes the baseline of the same cases: the inputs are unchanged, but every case runs
with software quality 255 for all modalities and threshold 0, so the fusion weights are equal,
no modality is bypassed and the SQI unit stays idle (equal-weight fusion, no adaptive control).
"""

import argparse
import os
import pickle
import shutil
import sys
from pathlib import Path

# one BLAS thread per call: acc_model runs the batches on its own threads (ACC_THREADS, default all
# cores), which beats BLAS threading on these small GEMMs. Must be set before numpy is imported.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acc_model as am  # noqa: E402
import acc_convert as ac  # noqa: E402


def raw_from_window(x, rng, scale, corrupt=False, flat=False):
    """Stand-in raw int16 samples for the SQI stream (real firmware streams the ADC samples)."""
    if flat:
        return np.zeros_like(x, dtype=np.int64)
    r = x * scale + rng.normal(0, 0.05 * scale, x.shape)
    if corrupt:
        r = r + rng.normal(0, 3 * scale, x.shape)  # broadband noise -> lower band share
    return np.clip(np.round(r), -32768, 32767).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", required=True)
    ap.add_argument("--calib", help="cache npz for real windows (default: synthetic)")
    ap.add_argument("--out", default="vec")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fusion", choices=("qw", "eq"), default="qw",
                    help="qw: quality weights + bypass (default); eq: equal-weight baseline")
    a = ap.parse_args()
    d = pickle.load(open(a.quant, "rb"))
    Q, lay, img = d["Q"], d["lay"], d["img"]
    arch = Q["arch"]
    mods = arch["mods"]
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, wd in (("W", lay["width"]["W"]), ("P", 64), ("LUT", 8), ("PLUT", 16)):
        ac.write_hex(out / f"{k.lower()}.hex", img[k], wd)

    ncase = 6
    if a.calib:
        xs, qs, _ = ac.load_calib(a.calib, arch, ncase, seed=a.seed)
    else:
        xs, qs, _ = ac.synth_calib(arch, ncase, seed=a.seed)
    coefs = am.sqi_coeffs({m: arch["fs"][m] for m in mods})
    # (name, q_src, thresh, q_sw dict or None for HW SQI, eeg mask, hw-sqi corrupt/flat modality)
    cases = [
        ("hw_sqi_all_good", 1, 0, None, 0x7F, None),
        ("hw_sqi_ppg_corrupted", 1, 0, None, 0x7F, ("ppg", "corrupt")),
        ("hw_sqi_ecg_flat_5eeg", 1, 0, None, 0x1F, ("ecg", "flat")),
        ("sw_ecg_missing", 0, 0, dict(eeg=200, ecg=0, ppg=150), 0x7F, None),
        ("sw_ppg_below_thresh", 0, 60, dict(eeg=230, ecg=180, ppg=40), 0x7F, None),
        ("sw_all_missing", 0, 0, dict(eeg=0, ecg=0, ppg=0), 0x7F, None),
    ]
    if a.fusion == "eq":
        full = {m: 255 for m in am.MODS}
        cases = [("eq_" + name.removeprefix("hw_sqi_").removeprefix("sw_"), 0, 0, dict(full), mask, None)
                 for name, _, _, _, mask, _ in cases]
    lines = []
    for n, (name, qsrc, th, qsw, mask, bad) in enumerate(cases):
        xq = {m: am.quantise_input(Q, m, xs[m][n : n + 1]) for m in mods}
        image = np.zeros(lay["need"]["IN"], np.int64)
        for m in mods:
            b = lay["in_base"][m]
            v = xq[m][0].reshape(-1)  # [ci][pos]
            image[b : b + v.size] = v & 0xFF
        ac.write_hex(out / f"case{n}_in.hex", image, 8)
        if qsrc == 1:
            raw = {}
            for m in mods:
                corrupt = bad is not None and bad[0] == m and bad[1] == "corrupt"
                flat = bad is not None and bad[0] == m and bad[1] == "flat"
                raw[m] = raw_from_window(xs[m][n], rng, 1500.0, corrupt, flat)
            q8 = am.sqi_hw(coefs, raw, mask)
            words = []
            for mi, m in enumerate(am.MODS):
                if m not in mods:
                    continue
                for c in range(raw[m].shape[0]):
                    for s in raw[m][c]:
                        words.append((int(s) & 0xFFFF) | (mi << 16) | (c << 18))
            ac.write_hex(out / f"case{n}_sqi.hex", words, 32)
            nsqi = len(words)
        else:
            q8 = qsw
            nsqi = 0
        q8a = {m: np.array([q8.get(m, 0)]) for m in mods}
        lg, cls, w = am.int_forward(Q, xq, q8a, thresh=th)
        _, _, byp = am.int_fusion_weights(Q, q8a, th)
        wv = {m: int(w[0, i]) for i, m in enumerate(mods)}
        bv = sum(1 << am.MODS.index(m) for i, m in enumerate(mods) if byp[0, i])
        bv |= sum(1 << i for i, m in enumerate(am.MODS) if m not in mods)
        qword = sum(int(q8.get(m, 0)) << (8 * i) for i, m in enumerate(am.MODS))
        lgs = [int(v) for v in lg[0]] + [0] * (8 - arch["ncls"])
        lines.append(" ".join(str(v) for v in [
            n, qsrc, th, f"{qword:06x}", f"{mask:02x}", nsqi, wv.get("eeg", 0), wv.get("ecg", 0),
            wv.get("ppg", 0), bv, int(cls[0])] + [f"{v & 0xFFFFFFFF:08x}" for v in lgs]) + f"  # {name}")
        print(f"case {n} {name:<22} q8 {q8}  bypass {bv:03b}  class {int(cls[0])}")
    (out / "cases.txt").write_text("\n".join(lines) + "\n")
    hdr = [f"`define TV_NCASE {len(cases)}",
           f"`define TV_W_WORDS {lay['need']['W']}", f"`define TV_P_WORDS {lay['need']['P']}",
           f"`define TV_LUT_WORDS {lay['need']['LUT']}", f"`define TV_IN_WORDS {lay['need']['IN']}",
           f"`define TV_ZQ 32'h{ac.zq_csr(Q):08x}", f"`define TV_NCLS {arch['ncls']}"]
    (out / "tv_params.vh").write_text("\n".join(hdr) + "\n")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
