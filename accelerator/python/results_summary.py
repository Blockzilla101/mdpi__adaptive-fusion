#!/usr/bin/env python3
"""Combine the post-layout results of every MODEL_TYPE for the paper.

    python results_summary.py --root run/<tag>/03-results/results

Reads <root>/<MODEL_TYPE>/results.json (flow.sram/results.tcl) and writes to <root>:
    summary.txt   one table: area, timing, power, energy, bypass saving, break-even per MODEL_TYPE,
                  power by unit (SRAM, engine, fusion, SQI, ...) during the clean inference,
                  and the quality-weighted design against its equal-weight baseline
    summary.csv   the same numbers, one row per MODEL_TYPE
    macros.tex    every per-model macros.tex, plus the qw vs eq comparison macros
    figures/      energy per case, qw vs eq (only when matplotlib is installed)

MODEL_TYPE = <fusion>_<task>: fusion qw (quality weights, gating, bypass) or eq (equal-weight
baseline on the same chip); task emotion6 / valence3 / binary2. Missing models are skipped, so the
summary can be rebuilt after each run.

The eq baseline runs on the qw chip, so it still carries the SQI unit, which it never uses (its clock
stays gated: what remains is leakage). For eq models the *_nosqi numbers take the SQI block's power
out (results.tcl p_inf_sqi_mw during inference, p_leak_sqi_mw at idle, times each window's duration)
and the qw vs eq comparison uses them. The SQI's clock gate and its share of the clock tree stay in
(icg / buffers blocks, leakage only). The raw numbers are kept.
"""

import argparse
import csv
import json
from pathlib import Path

TASKS = ("emotion6", "valence3", "binary2")
FUSIONS = ("qw", "eq")
# case index -> label (tb vectors, acc_testvec.py)
CASES = {0: "clean", 1: "PPG corrupted", 2: "ECG flat (HW SQI)", 3: "ECG missing",
         4: "PPG low quality", 5: "all missing"}

COLUMNS = [
    ("model", "model", None),
    ("die_area_mm2", "die mm2", 3),
    ("std_area_mm2", "std mm2", 3),
    ("area_memory_mm2", "SRAM mm2", 3),
    ("area_sqi_mm2", "SQI mm2", 4),
    ("clock_mhz", "clk MHz", 0),
    ("fmax_mhz", "fmax MHz", 1),
    ("setup_wns_ns", "WNS ns", 3),
    ("hold_whs_ns", "WHS ns", 3),
    ("power_inf_mw", "P mW", 2),
    ("p_idle_mw", "Pidle mW", 3),
    ("latency_ms", "lat ms", 2),
    ("energy_all_uj", "E uJ", 3),
    ("energy_sqi_overhead_uj", "Eovh uJ", 4),
    ("overhead_share_pct", "ovh %", 2),
    ("saving_ecg_pct", "skip ECG %", 1),
    ("saving_ppg_pct", "skip PPG %", 1),
    ("breakeven_ecg", "N ECG", 0),
    ("breakeven_ppg", "N PPG", 0),
    ("power_inf_nosqi_mw", "P noSQI", 2),
    ("p_idle_nosqi_mw", "Pidle noSQI", 3),
    ("energy_all_nosqi_uj", "E noSQI", 3),
]

# units of results.tcl (inst_block): power of each during the clean inference, p_inf_<unit>_mw
UNITS = ("memory", "engine", "fusion", "sqi", "dma", "icg", "top", "buffers", "filler")

# per-model LaTeX names of the *_nosqi numbers (eq models only)
NOSQI_TEX = [("power_inf_nosqi_mw", 2, "PowerNoSqi"), ("p_idle_nosqi_mw", 3, "IdlePowerNoSqi"),
             ("energy_all_nosqi_uj", 3, "EnergyAllNoSqi"), ("energy_inf_nosqi_uj", 3, "EnergyInfNoSqi")]


def fmt(v, digits):
    if v is None or v == "":
        return "n/a"
    if digits is None or isinstance(v, str):
        return str(v)
    return f"{v:.{digits}f}"


def tex_name(text):
    words = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six",
             "7": "Seven", "8": "Eight", "9": "Nine"}
    out = []
    for part in text.replace("-", "_").split("_"):
        part = "".join(words.get(ch, ch) if ch.isdigit() else ch for ch in part)
        out.append(part[:1].upper() + part[1:])
    return "".join(out)


def case_energy(r, n):
    return r.get(f"e_total_c{n}_uj")


def add_nosqi(r):
    """eq baseline without its unused SQI unit: subtract the SQI block's power from every window."""
    p_inf = r.get("p_inf_sqi_mw", r.get("p_leak_sqi_mw"))
    p_idle = r.get("p_leak_sqi_mw", p_inf)
    if p_inf is None:
        return
    r["p_sqi_excluded_mw"] = p_inf
    if r.get("power_inf_mw") is not None:
        r["power_inf_nosqi_mw"] = r["power_inf_mw"] - p_inf
    if r.get("p_idle_mw") is not None:
        r["p_idle_nosqi_mw"] = r["p_idle_mw"] - p_idle
    for k in list(r):
        if k.startswith("e_total_c") and k.endswith("_uj"):
            n = k[len("e_total_c"):-len("_uj")]
            t = r.get(f"t_inf_c{n}_ns")
            if r[k] is not None and t is not None:
                # mW * ns = pJ -> uJ
                r[f"e_total_nosqi_c{n}_uj"] = r[k] - p_inf * t * 1.0e-6
    if "e_total_nosqi_c0_uj" in r:
        r["energy_all_nosqi_uj"] = r["e_total_nosqi_c0_uj"]
        if r.get("t_inf_c0_ns") is not None and r.get("energy_inf_uj") is not None:
            r["energy_inf_nosqi_uj"] = r["energy_inf_uj"] - p_inf * r["t_inf_c0_ns"] * 1.0e-6


def cmp_energy(r, n):
    """energy used in the qw vs eq comparison: eq without the SQI unit when available"""
    v = r.get(f"e_total_nosqi_c{n}_uj")
    return v if v is not None else case_energy(r, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="03-results/results directory")
    a = ap.parse_args()
    root = Path(a.root)
    res = {}
    for f in sorted(root.glob("*/results.json")):
        res[f.parent.name] = json.loads(f.read_text())
    for m, r in res.items():
        if m.split("_")[0] == "eq":
            add_nosqi(r)
    if not res:
        raise SystemExit(f"no results.json under {root}")
    order = [f"{fu}_{t}" for t in TASKS for fu in FUSIONS]
    models = [m for m in order if m in res] + sorted(m for m in res if m not in order)

    # per-model table
    lines = ["Post-layout results per MODEL_TYPE", ""]
    head = [c[1] for c in COLUMNS]
    rows = [[fmt(res[m].get(k), d) for k, _, d in COLUMNS] for m in models]
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(head)]
    lines.append("  ".join(h.rjust(w) for h, w in zip(head, widths)))
    for r in rows:
        lines.append("  ".join(v.rjust(w) for v, w in zip(r, widths)))

    # power by unit, clean inference (case 0)
    units = [u for u in UNITS if any(res[m].get(f"p_inf_{u}_mw") for m in models)]
    if units:
        lines += ["", "Power by unit, clean inference (mW; share of the total in %)"]
        head = ["model"] + units + ["unassigned", "total"]
        rows = []
        for m in models:
            r = res[m]
            total = r.get("power_inf_mw")
            vals = [r.get(f"p_inf_{u}_mw") for u in units]
            known = [v for v in vals if v is not None]
            cells = [m]
            for v in vals:
                share = f" ({100.0 * v / total:.1f})" if v is not None and total else ""
                cells.append(fmt(v, 3) + share)
            rest = total - sum(known) if (known and total) else None
            share = f" ({100.0 * rest / total:.1f})" if rest is not None else ""
            cells += [fmt(rest, 3) + share, fmt(total, 3)]
            rows.append(cells)
        widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(head)]
        lines.append("  " + "  ".join(h.rjust(w) for h, w in zip(head, widths)))
        for r in rows:
            lines.append("  " + "  ".join(v.rjust(w) for v, w in zip(r, widths)))
        lines.append("  memory = SRAM macros, buffers = clock tree / optimisation buffers, top = remaining "
                     "top-level logic; unassigned = report_power total minus the per-instance sums "
                     "(power report_power does not attach to any instance)")

    # energy per case
    lines += ["", "Energy per inference by case (uJ, inference + SQI estimate)"]
    ncases = sorted({int(k[len("e_total_c"):-len("_uj")]) for m in models for k in res[m]
                     if k.startswith("e_total_c")})
    lines.append("  " + "model".ljust(14) + "".join(CASES.get(n, f"case {n}").rjust(20) for n in ncases))
    for m in models:
        lines.append("  " + m.ljust(14) + "".join(fmt(case_energy(res[m], n), 4).rjust(20) for n in ncases))
        if "e_total_nosqi_c0_uj" in res[m]:
            lines.append("  " + "  no SQI".ljust(14) + "".join(
                fmt(res[m].get(f"e_total_nosqi_c{n}_uj"), 4).rjust(20) for n in ncases))
    nosqi = [m for m in models if "p_sqi_excluded_mw" in res[m]]
    if nosqi:
        lines += ["", "eq baseline without its unused SQI unit (subtracted SQI block power, mW): "
                  + ", ".join(f"{m} {res[m]['p_sqi_excluded_mw']:.3f}" for m in nosqi)]

    # quality-weighted vs equal-weight baseline on the same chip
    cmp_macros = []
    lines += ["", "Quality weights + bypass (qw) against the equal-weight baseline (eq, without the SQI"
              " unit), energy saving"]
    for t in TASKS:
        qw, eq = res.get(f"qw_{t}"), res.get(f"eq_{t}")
        if not (qw and eq):
            continue
        parts = []
        for n in ncases:
            eq_e, qw_e = cmp_energy(eq, n), case_energy(qw, n)
            if eq_e and qw_e:
                saving = 100.0 * (1.0 - qw_e / eq_e)
                parts.append(f"{CASES.get(n, n)} {saving:+.1f} %")
                cmp_macros.append(f"\\newcommand{{\\Cmp{tex_name(t)}Case{tex_name(str(n))}}}{{{saving:.1f}}}")
        lines.append(f"  {t:<10} " + ", ".join(parts))
        lines.append(f"  {'':<10} clean-signal cost of the quality path: "
                     f"{fmt(qw.get('energy_all_uj'), 4)} vs "
                     f"{fmt(eq.get('energy_all_nosqi_uj', eq.get('energy_all_uj')), 4)} uJ")

    text = "\n".join(lines) + "\n"
    (root / "summary.txt").write_text(text)
    print(text)

    keys = sorted({k for m in models for k in res[m]})
    with open(root / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model"] + [k for k in keys if k != "model"])
        for m in models:
            w.writerow([m] + [res[m].get(k, "") for k in keys if k != "model"])

    tex = ["% post-layout results of every MODEL_TYPE (results_summary.py)"]
    for m in models:
        f = root / m / "macros.tex"
        if f.exists():
            tex.append(f.read_text().rstrip())
        for k, d, name in NOSQI_TEX:
            if res[m].get(k) is not None:
                tex.append(f"\\newcommand{{\\{tex_name(m)}{name}}}{{{fmt(res[m][k], d)}}}")
    for m in models:
        for u in UNITS:
            v = res[m].get(f"p_inf_{u}_mw")
            if v is not None:
                tex.append(f"\\newcommand{{\\{tex_name(m)}PowerUnit{tex_name(u)}}}{{{fmt(v, 3)}}}")
    tex += ["% qw against eq, energy saving in % per case"] + cmp_macros
    (root / "macros.tex").write_text("\n".join(tex) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: figures skipped (uv add matplotlib)")
        return
    fig_dir = root / "figures"
    fig_dir.mkdir(exist_ok=True)
    for t in TASKS:
        have = [fu for fu in FUSIONS if f"{fu}_{t}" in res]
        if not have:
            continue
        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        width = 0.8 / len(have)
        for i, fu in enumerate(have):
            r = res[f"{fu}_{t}"]
            vals = [cmp_energy(r, n) or 0.0 for n in ncases]
            xs = [x + i * width - 0.4 + width / 2 for x in range(len(ncases))]
            ax.bar(xs, vals, width, label="quality weights + bypass" if fu == "qw" else "equal weights (no SQI)")
        ax.set_xticks(range(len(ncases)), [CASES.get(n, str(n)) for n in ncases], rotation=20, ha="right")
        ax.set_ylabel("energy per inference (uJ)")
        ax.set_title(t)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / f"energy_{t}.pdf")
        fig.savefig(fig_dir / f"energy_{t}.png", dpi=200)
        plt.close(fig)
    print(f"figures in {fig_dir}")


if __name__ == "__main__":
    main()
