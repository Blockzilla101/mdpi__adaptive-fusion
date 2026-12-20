"""Figures for the paper abstract, straight from the MariaDB tables, the training cache and the
training metrics.

    A Reliability-Aware RISC-V SoC with Adaptive Multimodal Biosignal Fusion and
    Selective Computation (EEG + ECG + PPG)

Figures (PNG + PDF in --out). 1-6 read the database, 7-11 read the training cache written by
train_model.py, 12-14 read the metrics.json files written by train_model.py.

  DATASET (database)
  1  fig1_dataset_overview   Who has which modality, EEG marker completeness, sensor combinations.
  2  fig2_signal_examples    One trial: frontal EEG, ECG, PPG, accelerometer + ECG-vs-E4 heart-rate check.
  3  fig3_signal_quality     SQI of random 10 s windows per sensor, PPG quality against motion.
  4  fig4_conditions         Normal / corrupted / missing sensor and the fusion weights that follow.
  5  fig5_eeg_by_emotion     Frontal EEG theta / alpha / beta power per emotion video.
  6  fig6_clock_check        Evidence that ECG, E4 and EEG share one clock (lag scan, ECG vs E4 HR).
  TRAINING DATA (cache)
  7  fig7_windows            Windows per emotion class; how many windows have which sensor combination.
  8  fig8_sqi_weights        SQI distribution of the training windows and the fusion weights it implies.
  9  fig9_psd                Mean power spectrum per sensor with the filter band (justifies the filters).
  10 fig10_hr_by_emotion     ECG and PPG heart rate per emotion video (do the cardiac sensors carry label info).
  11 fig11_hr_agreement      ECG vs PPG heart rate per window (sensor redundancy, why PPG can stand in).
  RESULTS (metrics.json)
  12 fig12_robustness        Accuracy normal / corrupted / missing sensor: quality-weighted vs equal weights.
  13 fig13_confusion         Confusion matrix of the full model (summed over folds).
  14 fig14_ablation_quant    Modality ablation (EEG, EEG+ECG, ...) and float vs int16 / int8 weights.
Also writes dataset_facts.txt (numbers for the text of the abstract).

Usage:
    uv run visualize_data.py [--out figures] [--only 1,3] [--participant 002]
        [--cache model/cache_10s_5s.npz] [--metrics "model_fold*/metrics.json,model_eeg/metrics.json"]
        [--n-windows 12] [--max-participants 40] [--window-s 10] [--theme light|dark]
        [--formats png,pdf] [--seed 1] [--legacy-align --eeg-offset-s S --ecg-shift-s S]
Connection settings: .env / env vars DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME.
Figures 7-14 need no database: --only 7,8,9,10,11,12,13,14 works on a machine with only the files.

Time alignment: the three tables are on ONE clock (train_model.py relies on this), so fig 2 cuts
ECG / E4 at the same timestamps as the EEG video. Fig 6 checks that assumption on the data. The old
behaviour (EEG->E4 offset from tag matching, ECG-E4 whole-hour shift) is kept behind --legacy-align.

Metrics: pass one metrics.json per fold (glob allowed, comma separated). Folds with the same
modalities are averaged (mean +- SD); different modality sets become the ablation in fig 14. The
largest modality set is "the full model" in figs 12, 13 and 14b.
"""

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # only needed for the database figures
    pass

EMOTIONS = ["neutral", "fear", "sad", "happy", "anger", "disgust"]
MARK_CODES = (17, 19, 20, 21, 101, 102, 103, 104, 105, 106)
MODS = ["eeg", "ecg", "ppg"]
FS_MODEL = {"eeg": 125, "ecg": 128, "ppg": 64}  # rates of the windows in the cache
BANDS_MODEL = {
    "eeg": (1, 45),
    "ecg": (0.5, 40),
    "ppg": (0.5, 8),
}  # filters used in train_model.py
DB_FIGS = {"1", "2", "3", "4", "5", "6"}

# Reference palette (dataviz skill): slots 1-3 validated for all-pairs use. One fixed colour per
# modality in every figure; text always uses the ink tokens, never a series colour.
THEMES = {
    "light": dict(
        surface="#fcfcfb",
        ink="#0b0b0b",
        ink2="#52514e",
        muted="#898781",
        grid="#e1e0d9",
        axis="#c3c2b7",
        eeg="#2a78d6",
        ecg="#eb6834",
        ppg="#1baf7a",
        mk_complete="#184f95",
        mk_starts="#2a78d6",
        mk_partial="#86b6ef",
    ),
    "dark": dict(
        surface="#1a1a19",
        ink="#f0efec",
        ink2="#c3c2b7",
        muted="#898781",
        grid="#2c2c2a",
        axis="#383835",
        eeg="#3987e5",
        ecg="#d95926",
        ppg="#199e70",
        mk_complete="#9ec5f4",
        mk_starts="#3987e5",
        mk_partial="#1c5cab",
    ),
}
MOD = {"eeg": "EEG", "ecg": "ECG", "ppg": "PPG"}


# ------------------------------------------------------------------ database
def connect():
    import pymysql

    return pymysql.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "e4"),
        charset="utf8mb4",
    )


def q(conn, sql, params=()):
    cur = conn.cursor()
    try:
        cur.execute(sql, params)
        return cur.fetchall()
    finally:
        cur.close()


def ts_of(x):
    return x if isinstance(x, datetime) else datetime.fromisoformat(str(x))


def fetch_window(conn, table, cols, pid, t0, t1):
    """Rows with t0 <= timestamp < t1 -> (seconds since t0, array rows x cols), or (None, None)."""
    rows = q(
        conn,
        f"SELECT `timestamp`, {', '.join(cols)} FROM {table} WHERE participant_id = %s "
        f"AND `timestamp` >= %s AND `timestamp` < %s ORDER BY `timestamp`",
        (pid, t0, t1),
    )
    if not rows:
        return None, None
    t = np.array([(ts_of(r[0]) - t0).total_seconds() for r in rows])
    v = np.array([[np.nan if x is None else float(x) for x in r[1:]] for r in rows])
    return t, v


def fetch_eeg(conn, file_id, s0, s1, ncols, return_indices=False):
    """Fetch EEG rows; optionally return their sample indices for timestamp-grid alignment."""
    cols = ", ".join(f"ch{i}" for i in range(1, ncols + 1))
    rows = q(
        conn,
        f"SELECT sample_index, {cols} FROM eeg_downsample WHERE file_id = %s "
        f"AND sample_index >= %s AND sample_index < %s ORDER BY sample_index",
        (file_id, int(s0), int(s1)),
    )
    if not rows:
        return (None, None) if return_indices else None
    values = np.array([[np.nan if x is None else float(x) for x in r[1:]] for r in rows])
    if return_indices:
        return np.asarray([int(r[0]) for r in rows], dtype=np.int64), values
    return values


def rate(t):
    return 1.0 / np.median(np.diff(t)) if t is not None and len(t) > 2 else float("nan")


# ------------------------------------------------------------------ inventory
def inventory(conn):
    inv = dict(subjects={}, eeg={}, marks={}, ecg={}, e4={})
    for r in q(
        conn,
        "SELECT participant_id, eeg_complete, e4_complete, ecg_complete FROM subjects",
    ):
        inv["subjects"][r[0]] = r[1:]
    for r in q(
        conn,
        "SELECT id, participant_id, `timestamp`, fs, n_samples, n_channels, "
        "channel_names FROM eeg_downsample_files ORDER BY n_samples",
    ):
        names = json.loads(r[6]) if r[6] else [f"ch{i + 1}" for i in range(r[5])]
        inv["eeg"][r[1]] = dict(
            file_id=r[0],
            ts=ts_of(r[2]),
            fs=float(r[3]),
            n=int(r[4]),
            nch=int(r[5]),
            names=names,
        )
    for r in q(
        conn,
        "SELECT participant_id, SUM(code IN (101,102,103,104,105,106)), "
        "SUM(code = 20), SUM(code = 21), SUM(code IN (17, 19)) FROM eeg_events "
        "GROUP BY participant_id",
    ):
        s, e, c, rest = (int(x or 0) for x in r[1:])
        status = (
            "complete"
            if (s, e, c, rest) == (6, 6, 6, 2)
            else (
                "starts_only"
                if s == 6 and e + c + rest == 0
                else "partial" if s + e + c + rest else "none"
            )
        )
        inv["marks"][r[0]] = status
    for r in q(
        conn,
        "SELECT participant_id, `timestamp`, stop_time, fs, n_samples "
        "FROM ecg_experiment_files ORDER BY n_samples",
    ):
        inv["ecg"][r[0]] = dict(
            t0=ts_of(r[1]), t1=ts_of(r[2]), fs=float(r[3]), n=int(r[4])
        )
    for r in q(
        conn,
        "SELECT participant_id, MIN(`timestamp`), MAX(`timestamp`), COUNT(*) "
        "FROM e4_hr GROUP BY participant_id",
    ):
        inv["e4"][r[0]] = dict(t0=ts_of(r[1]), t1=ts_of(r[2]), n=int(r[3]))
    return inv


def modalities(inv, pid):
    return [
        m
        for m, d in (("EEG", inv["eeg"]), ("ECG", inv["ecg"]), ("E4", inv["e4"]))
        if pid in d
    ]


# ------------------------------------------------------------------ signal processing
def bandpass(x, fs, lo, hi, order=3):
    from scipy.signal import butter, sosfiltfilt

    hi = min(hi, fs / 2 * 0.95)
    return sosfiltfilt(butter(order, [lo, hi], btype="band", fs=fs, output="sos"), x)


def is_flat(x):
    x = np.asarray(x, float)
    return (
        x.size < 8
        or not np.isfinite(x).any()
        or np.ptp(np.nan_to_num(x)) <= 1e-9 * (1 + abs(np.nanmean(x)))
    )


def ecg_peaks(x, fs):
    from scipy.signal import find_peaks

    x = np.nan_to_num(np.asarray(x, float))
    if is_flat(x):
        return np.array([], int)
    env = bandpass(x, fs, 5, 15) ** 2
    k = max(1, int(0.1 * fs))
    env = np.convolve(env, np.ones(k) / k, mode="same")
    return find_peaks(
        env, height=0.4 * np.percentile(env, 99), distance=int(0.25 * fs)
    )[0]


def ppg_peaks(x, fs):
    from scipy.signal import find_peaks

    x = np.nan_to_num(np.asarray(x, float))
    if is_flat(x):
        return np.array([], int)
    y = bandpass(x, fs, 0.5, 5)
    return find_peaks(y, distance=int(0.3 * fs), prominence=0.3 * np.std(y))[0]


def beat_regularity(peaks, fs):
    """Fraction of inter-beat intervals that are physiological (0.3-2 s) and within 25% of the
    window median. 0 when fewer than 5 beats were found."""
    if len(peaks) < 5:
        return 0.0
    rr = np.diff(peaks) / fs
    med = np.median(rr)
    return float(np.mean((rr > 0.3) & (rr < 2.0) & (np.abs(rr - med) < 0.25 * med)))


def sqi_ecg(x, fs):
    return beat_regularity(ecg_peaks(x, fs), fs)


def sqi_ppg(x, fs):
    return beat_regularity(ppg_peaks(x, fs), fs)


def sqi_eeg(x, fs):
    """Share of 0.5-100 Hz power that lies in 1-40 Hz: muscle activity and mains hum push it
    down. Unit-free, so it needs no knowledge of the amplifier scale. 0 for a flat line.
    """
    from scipy.signal import welch

    x = np.nan_to_num(np.asarray(x, float))
    if is_flat(x):
        return 0.0
    f, p = welch(x - x.mean(), fs, nperseg=min(len(x), int(2 * fs)))
    hi = min(100, fs / 2)
    tot = p[(f >= 0.5) & (f <= hi)].sum()
    return float(p[(f >= 1) & (f <= 40)].sum() / tot) if tot > 0 else 0.0


SQI = {"eeg": sqi_eeg, "ecg": sqi_ecg, "ppg": sqi_ppg}


def band_power(x, fs, lo, hi):
    from scipy.signal import welch

    f, p = welch(x - np.mean(x), fs, nperseg=min(len(x), int(4 * fs)))
    return float(p[(f >= lo) & (f < hi)].sum())


def acc_activity(acc):
    """SD of the acceleration magnitude in g (E4 raw unit is 1/64 g)."""
    mag = np.sqrt((acc**2).sum(axis=1)) / 64.0
    return float(np.std(mag))


# ------------------------------------------------------------------ alignment (legacy)
def estimate_offset(tag_s, ev_s, tol=3.0):
    """Offset (s) such that tag ~ event + offset for as many events as possible.
    Returns (offset, matches, n_events)."""
    tag_s, ev_s = np.asarray(tag_s, float), np.asarray(ev_s, float)
    best = (0.0, 0)
    for t in tag_s:
        for e in ev_s:
            off = t - e
            m = int(sum(np.min(np.abs(tag_s - (ev + off))) <= tol for ev in ev_s))
            if m > best[1]:
                best = (off, m)
    return best[0], best[1], len(ev_s)


def eeg_to_e4_offset(conn, inv, pid, tol=3.0):
    tags = [
        ts_of(r[0]).timestamp()
        for r in q(
            conn,
            "SELECT `timestamp` FROM e4_tags WHERE participant_id = %s ORDER BY `timestamp`",
            (pid,),
        )
    ]
    evs = [
        ts_of(r[0]).timestamp()
        for r in q(
            conn,
            f"SELECT `timestamp` FROM eeg_events WHERE participant_id = %s AND code IN "
            f"({', '.join(map(str, MARK_CODES))}) ORDER BY sample_index",
            (pid,),
        )
    ]
    if len(tags) < 4 or len(evs) < 4:
        return None, f"{len(tags)} E4 tags / {len(evs)} EEG marks: too few to match"
    off, m, n = estimate_offset(tags, evs, tol)
    if m >= max(5, 0.5 * n):
        return off, f"{m}/{n} EEG marks matched an E4 tag within {tol:g} s"
    return None, f"only {m}/{n} EEG marks matched an E4 tag; no consistent offset"


# ------------------------------------------------------------------ plotting helpers
def setup(theme):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = THEMES[theme]
    plt.rcParams.update(
        {
            "figure.facecolor": T["surface"],
            "axes.facecolor": T["surface"],
            "savefig.facecolor": T["surface"],
            "axes.edgecolor": T["axis"],
            "axes.labelcolor": T["ink2"],
            "text.color": T["ink"],
            "xtick.color": T["ink2"],
            "ytick.color": T["ink2"],
            "grid.color": T["grid"],
            "grid.linewidth": 0.6,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 1.0,
            "figure.dpi": 110,
        }
    )
    return plt, T


def save(fig, out, name, fmts):
    paths = []
    for f in fmts:
        p = Path(out) / f"{name}.{f}"
        fig.savefig(p, dpi=300, facecolor=fig.get_facecolor())
        paths.append(str(p))
    import matplotlib.pyplot as plt

    plt.close(fig)
    print(f"  wrote {', '.join(paths)}")


def hgrid(ax, T):
    ax.grid(axis="y", color=T["grid"], lw=0.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ figure 1
def fig_overview(inv, plt, T, args):
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch

    pids = sorted(
        set(inv["subjects"]) | set(inv["eeg"]) | set(inv["ecg"]) | set(inv["e4"])
    )
    n = len(pids)
    rows = ["EEG recording", "EEG event marks", "ECG (experiment)", "E4 (PPG, ACC)"]
    absent = to_rgb(T["grid"])
    mk = {
        "complete": to_rgb(T["mk_complete"]),
        "starts_only": to_rgb(T["mk_starts"]),
        "partial": to_rgb(T["mk_partial"]),
    }
    rgb = np.tile(np.array(absent), (4, n, 1))
    for j, p in enumerate(pids):
        if p in inv["eeg"]:
            rgb[0, j] = to_rgb(T["eeg"])
            rgb[1, j] = mk.get(inv["marks"].get(p), absent)
        if p in inv["ecg"]:
            rgb[2, j] = to_rgb(T["ecg"])
        if p in inv["e4"]:
            rgb[3, j] = to_rgb(T["ppg"])
    pat = {}
    for p in pids:
        key = " + ".join(modalities(inv, p)) or "none"
        pat[key] = pat.get(key, 0) + 1

    fig = plt.figure(figsize=(7.2, 5.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15])
    ax = fig.add_subplot(gs[0])
    ax.imshow(rgb, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(4), rows)
    step = 2 if n > 45 else 1
    ax.set_xticks(
        range(0, n, step), [pids[i] for i in range(0, n, step)], rotation=90, fontsize=5
    )
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color=T["surface"], lw=1.2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Which participants have which sensor")
    ax.set_xlabel("participant")
    ax.legend(
        handles=[
            Patch(color=mk["complete"], label="all 20 marks"),
            Patch(color=mk["starts_only"], label="video starts only"),
            Patch(color=mk["partial"], label="some marks missing"),
            Patch(color=absent, label="not available"),
        ],
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
        title="EEG event marks / absent",
        title_fontsize=8,
    )

    ax2 = fig.add_subplot(gs[1])
    keys = sorted(pat, key=lambda k: pat[k])
    ax2.barh(range(len(keys)), [pat[k] for k in keys], color=T["muted"], height=0.62)
    ax2.set_yticks(range(len(keys)), keys)
    for i, k in enumerate(keys):
        ax2.text(pat[k] + 0.5, i, str(pat[k]), va="center", color=T["ink"], fontsize=8)
    ax2.set_xlabel("participants")
    ax2.set_title("Sensor combinations: how often a sensor is missing")
    ax2.grid(axis="x", color=T["grid"], lw=0.6)
    ax2.set_axisbelow(True)
    save(fig, args.out, "fig1_dataset_overview", args.fmts)

    facts = [
        f"participants in any table: {n}",
        f"EEG recordings: {len(inv['eeg'])}   ECG (experiment): {len(inv['ecg'])}   E4: {len(inv['e4'])}",
        f"all three modalities: {pat.get('EEG + ECG + E4', 0)}",
        "sensor combinations: "
        + "; ".join(f"{k}: {pat[k]}" for k in sorted(pat, key=lambda k: -pat[k])),
        "EEG marker status: "
        + ", ".join(
            f"{s}: {sum(1 for v in inv['marks'].values() if v == s)}"
            for s in ("complete", "starts_only", "partial", "none")
        ),
        f"EEG hours: {sum(v['n'] / v['fs'] for v in inv['eeg'].values()) / 3600:.1f}   "
        f"ECG hours: {sum(v['n'] / v['fs'] for v in inv['ecg'].values()) / 3600:.1f}   "
        f"E4 hours (1 Hz HR rows): {sum(v['n'] for v in inv['e4'].values()) / 3600:.1f}",
    ]
    return facts


# ------------------------------------------------------------------ example trial (figures 2, 4)
def pick_channels(names):
    pref = ["FP1", "AF3", "FP2", "AF4", "FPZ", "F7", "F8"]
    up = [str(x).upper() for x in names]
    idx = [up.index(p) for p in pref if p in up][:2]
    return idx or [0, 1][: len(names)]


def get_example(conn, inv, args):
    w = args.window_s
    cands = [p for p in sorted(inv["eeg"]) if p in inv["ecg"] and p in inv["e4"]]
    if args.participant:
        cands = [args.participant.zfill(3)]
    cands.sort(key=lambda p: inv["marks"].get(p) != "complete")
    for pid in cands:
        try:
            ex = _example_for(conn, inv, pid, w, args)
        except Exception as e:  # try the next participant
            print(f"  example {pid}: {e!r}")
            continue
        if ex:
            return ex
    return None


def _example_for(conn, inv, pid, w, args):
    e, c, d = inv["eeg"][pid], inv["ecg"][pid], inv["e4"][pid]
    segs = q(
        conn,
        "SELECT emotion, start_sample, end_sample, note FROM eeg_video_segments WHERE "
        "participant_id = %s AND segment_type = 'video' ORDER BY (note IS NOT NULL), seq",
        (pid,),
    )
    emotion, center = (
        (segs[0][0], (segs[0][1] + segs[0][2]) // 2) if segs else (None, e["n"] // 2)
    )
    half = int(w / 2 * e["fs"])
    ch = pick_channels(e["names"])
    eeg = fetch_eeg(conn, e["file_id"], center - half, center + half, e["nch"])
    if eeg is None or len(eeg) < half:
        return None
    eeg = eeg[:, ch]
    eeg_nominal = e["ts"] + timedelta(seconds=center / e["fs"])

    if args.legacy_align:
        off, why = (
            (args.eeg_offset_s, "given on the command line")
            if args.eeg_offset_s is not None
            else eeg_to_e4_offset(conn, inv, pid)
        )
        aligned = off is not None
        shift = (
            args.ecg_shift_s
            if args.ecg_shift_s is not None
            else round((c["t0"] - d["t0"]).total_seconds() / 3600) * 3600
        )
        if aligned:
            t_e4 = eeg_nominal + timedelta(seconds=off)
            t_ecg = t_e4 + timedelta(seconds=shift)
        else:
            t_e4 = d["t0"] + (d["t1"] - d["t0"]) / 2
            t_ecg = c["t0"] + (c["t1"] - c["t0"]) / 2
    else:  # one clock for all three tables, as in train_model.py
        aligned, shift = True, 0
        why = "one database clock, cut at the EEG video timestamp"
        t_e4 = t_ecg = eeg_nominal
    if not (d["t0"] <= t_e4 <= d["t1"]):
        raise ValueError(
            f"aligned E4 time {t_e4} is outside the E4 recording ({d['t0']} .. {d['t1']})"
        )
    hw = timedelta(seconds=w / 2)
    tb, bvp = fetch_window(conn, "e4_bvp", ["bvp"], pid, t_e4 - hw, t_e4 + hw)
    ta, acc = fetch_window(
        conn, "e4_acc", ["acc_x", "acc_y", "acc_z"], pid, t_e4 - hw, t_e4 + hw
    )
    tg, ecg = fetch_window(conn, "ecg_experiment", ["ecg"], pid, t_ecg - hw, t_ecg + hw)
    if bvp is None or ecg is None or acc is None:
        raise ValueError("no E4/ECG rows in the chosen window")
    h = timedelta(seconds=60)
    th, hr4 = fetch_window(conn, "e4_hr", ["hr"], pid, t_e4 - h, t_e4 + h)
    tgl, ecgl = fetch_window(conn, "ecg_experiment", ["ecg"], pid, t_ecg - h, t_ecg + h)
    hr_ecg = None
    if ecgl is not None and len(ecgl) > 1000:
        fs_l = rate(tgl)
        pk = ecg_peaks(ecgl[:, 0], fs_l)
        if len(pk) > 5:
            rr = np.diff(tgl[pk])
            hr_ecg = (tgl[pk][1:], 60.0 / rr)
    return dict(
        pid=pid,
        emotion=emotion,
        aligned=aligned,
        why=why,
        shift=shift,
        eeg=eeg,
        eeg_fs=e["fs"],
        eeg_names=[e["names"][i] for i in ch],
        ecg=ecg[:, 0],
        ecg_fs=rate(tg),
        ppg=bvp[:, 0],
        ppg_fs=rate(tb),
        acc=np.sqrt((acc**2).sum(axis=1)) / 64.0,
        acc_fs=rate(ta),
        hr_e4=(th, hr4[:, 0]) if th is not None else None,
        hr_ecg=hr_ecg,
        w=w,
    )


def fig_examples(ex, plt, T, args):
    w = ex["w"]
    fig = plt.figure(figsize=(7.2, 8.0), constrained_layout=True)
    gs = fig.add_gridspec(6, 1, height_ratios=[1, 1, 1, 1, 0.8, 1.2])
    axes = [fig.add_subplot(gs[i]) for i in range(5)]
    tx = lambda y, fs: np.arange(len(y)) / fs
    for k in range(ex["eeg"].shape[1]):
        y = ex["eeg"][:, k] - np.nanmedian(ex["eeg"][:, k])
        axes[k].plot(tx(y, ex["eeg_fs"]), y, color=T["eeg"], lw=0.7)
        axes[k].set_title(
            f"EEG {ex['eeg_names'][k]}  ({ex['eeg_fs']:g} Hz)", fontsize=8, pad=2
        )
        axes[k].set_ylabel("raw units")
    ecg = ex["ecg"] - np.nanmedian(ex["ecg"])
    axes[2].plot(tx(ecg, ex["ecg_fs"]), ecg, color=T["ecg"], lw=0.7)
    pk = ecg_peaks(ecg, ex["ecg_fs"])
    axes[2].plot(
        pk / ex["ecg_fs"],
        ecg[pk],
        "o",
        ms=3.2,
        mfc=T["surface"],
        mec=T["ink2"],
        mew=0.8,
    )
    axes[2].set_title(
        f"ECG  ({ex['ecg_fs']:g} Hz)   o = detected R peak", fontsize=8, pad=2
    )
    axes[2].set_ylabel("raw counts")
    ppg = ex["ppg"]
    axes[3].plot(tx(ppg, ex["ppg_fs"]), ppg, color=T["ppg"], lw=0.9)
    pk = ppg_peaks(ppg, ex["ppg_fs"])
    axes[3].plot(
        pk / ex["ppg_fs"],
        ppg[pk],
        "o",
        ms=3.2,
        mfc=T["surface"],
        mec=T["ink2"],
        mew=0.8,
    )
    axes[3].set_title(
        f"PPG / BVP, E4  ({ex['ppg_fs']:g} Hz)   o = detected pulse peak",
        fontsize=8,
        pad=2,
    )
    axes[3].set_ylabel("a.u.")
    axes[4].plot(tx(ex["acc"], ex["acc_fs"]), ex["acc"], color=T["ink2"], lw=0.9)
    axes[4].set_title(
        f"Accelerometer magnitude, E4  ({ex['acc_fs']:g} Hz)", fontsize=8, pad=2
    )
    axes[4].set_ylabel("g")
    for a in axes:
        a.set_xlim(0, w)
        hgrid(a, T)
    for a in axes[:-1]:
        a.tick_params(labelbottom=False)
    axes[-1].set_xlabel("seconds within the window")

    ax = fig.add_subplot(gs[5])
    lines = []
    if ex["hr_ecg"] is not None:
        (l1,) = ax.plot(
            ex["hr_ecg"][0],
            ex["hr_ecg"][1],
            color=T["ecg"],
            lw=1.0,
            label="from ECG (beat to beat)",
        )
        lines.append(l1)
    if ex["hr_e4"] is not None:
        (l2,) = ax.plot(
            ex["hr_e4"][0],
            ex["hr_e4"][1],
            color=T["ppg"],
            lw=1.4,
            label="E4 (from PPG)",
        )
        lines.append(l2)
    ax.set_xlabel("seconds within a 2-minute window")
    ax.set_ylabel("heart rate (bpm)")
    ax.set_title(
        "Heart-rate check: the two devices agree when the clocks are aligned",
        fontsize=8,
        pad=2,
    )
    hgrid(ax, T)
    if lines:
        ax.legend(handles=lines, loc="upper right", ncol=2)
    emo = f", {ex['emotion']} video" if ex["emotion"] else ""
    align = (
        ("time-aligned: " + ex["why"])
        if ex["aligned"]
        else "NOT time-aligned ("
        + ex["why"]
        + "): each modality shown from the middle of its own recording"
    )
    fig.suptitle(
        f"Multimodal example, participant {ex['pid']}{emo}\n{align}",
        fontsize=9,
        x=0.01,
        ha="left",
        color=T["ink"],
    )
    save(fig, args.out, "fig2_signal_examples", args.fmts)


# ------------------------------------------------------------------ figure 3
def collect_quality(conn, inv, args, rng):
    w, n = args.window_s, args.n_windows
    pids = [p for p in sorted(set(inv["eeg"]) | set(inv["ecg"]) | set(inv["e4"]))][
        : args.max_participants
    ]
    out = {"eeg": [], "ecg": [], "ppg": [], "ppg_motion": []}
    for pid in pids:
        if pid in inv["ecg"]:
            c = inv["ecg"][pid]
            span = (c["t1"] - c["t0"]).total_seconds() - w
            for off in rng.uniform(0, max(span, 1), n):
                t0 = c["t0"] + timedelta(seconds=float(off))
                t, v = fetch_window(
                    conn, "ecg_experiment", ["ecg"], pid, t0, t0 + timedelta(seconds=w)
                )
                if t is not None and len(t) > 0.8 * w * c["fs"]:
                    out["ecg"].append(sqi_ecg(v[:, 0], rate(t)))
        if pid in inv["e4"]:
            d = inv["e4"][pid]
            span = (d["t1"] - d["t0"]).total_seconds() - w
            for off in rng.uniform(0, max(span, 1), n):
                t0 = d["t0"] + timedelta(seconds=float(off))
                t1 = t0 + timedelta(seconds=w)
                t, v = fetch_window(conn, "e4_bvp", ["bvp"], pid, t0, t1)
                ta, a = fetch_window(
                    conn, "e4_acc", ["acc_x", "acc_y", "acc_z"], pid, t0, t1
                )
                if t is not None and len(t) > 0.8 * w * 64 and a is not None:
                    out["ppg"].append(sqi_ppg(v[:, 0], rate(t)))
                    out["ppg_motion"].append(acc_activity(a))
        if pid in inv["eeg"]:
            e = inv["eeg"][pid]
            ch = pick_channels(e["names"])
            for s in rng.integers(0, max(e["n"] - int(w * e["fs"]), 1), n):
                x = fetch_eeg(conn, e["file_id"], s, s + int(w * e["fs"]), e["nch"])
                if x is not None and len(x) > 0.8 * w * e["fs"]:
                    out["eeg"].append(
                        float(np.mean([sqi_eeg(x[:, k], e["fs"]) for k in ch]))
                    )
    return out


def fig_quality(res, plt, T, args):
    from scipy.stats import spearmanr

    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.3),
        constrained_layout=True,
        gridspec_kw=dict(width_ratios=[1, 1.15]),
    )
    rng = np.random.default_rng(0)
    for i, m in enumerate(("eeg", "ecg", "ppg")):
        v = np.array(res[m])
        if not len(v):
            continue
        a.boxplot(
            v,
            positions=[i],
            widths=0.5,
            showfliers=False,
            patch_artist=True,
            boxprops=dict(facecolor=T[m], alpha=0.35, edgecolor=T["axis"]),
            medianprops=dict(color=T["ink"], lw=1.4),
            whiskerprops=dict(color=T["axis"]),
            capprops=dict(color=T["axis"]),
        )
        a.scatter(
            i + rng.uniform(-0.18, 0.18, len(v)), v, s=6, color=T[m], alpha=0.45, lw=0
        )
        a.text(i, -0.12, f"n = {len(v)}", ha="center", color=T["ink2"], fontsize=7)
    a.set_xticks(range(3), [f"{MOD[m]}\nSQI" for m in ("eeg", "ecg", "ppg")])
    a.set_ylim(-0.17, 1.05)
    a.set_ylabel(f"signal-quality index of {args.window_s:g} s windows")
    a.set_title("Quality differs by sensor and window")
    hgrid(a, T)

    x, y = np.array(res["ppg_motion"]), np.array(res["ppg"])
    if len(x) > 3:
        b.scatter(x, y, s=8, color=T["ppg"], alpha=0.4, lw=0)
        rho, p = spearmanr(x, y)
        order = np.argsort(x)
        bins = np.array_split(order, min(8, max(2, len(x) // 20)))
        b.plot(
            [np.median(x[i]) for i in bins],
            [np.median(y[i]) for i in bins],
            color=T["ink"],
            lw=1.6,
            marker="o",
            ms=4,
            mfc=T["surface"],
        )
        b.text(
            0.98,
            0.04,
            f"Spearman ρ = {rho:.2f}  (n = {len(x)})",
            transform=b.transAxes,
            ha="right",
            color=T["ink2"],
            fontsize=8,
        )
        b.text(
            0.02,
            0.06,
            "line: binned medians",
            transform=b.transAxes,
            color=T["ink2"],
            fontsize=7,
        )
    b.set_xlabel("wrist motion (SD of accelerometer magnitude, g)")
    b.set_ylabel("PPG quality index")
    b.set_title("PPG quality against motion")
    b.set_ylim(-0.05, 1.05)
    hgrid(b, T)
    save(fig, args.out, "fig3_signal_quality", args.fmts)
    return {
        m: (np.percentile(res[m], [25, 50, 75]).round(2).tolist() if res[m] else None)
        for m in ("eeg", "ecg", "ppg")
    }


# ------------------------------------------------------------------ figure 4
def corrupt_noise(x, rng, snr_db=0.0):
    return x + rng.normal(0, np.sqrt(np.var(x) / 10 ** (snr_db / 10)), x.size)


def corrupt_motion(x, fs, rng, gain=3.0):
    y = bandpass(rng.normal(size=x.size), fs, 0.5, 6.0)
    env = np.zeros(x.size)
    a, b = int(0.2 * x.size), int(0.8 * x.size)
    env[a:b] = np.hanning(b - a)
    return x + y / np.std(y) * np.std(x) * gain * env


def fig_conditions(ex, plt, T, args):
    rng = np.random.default_rng(args.seed)
    sig = {
        "eeg": (ex["eeg"][:, 0] - np.nanmedian(ex["eeg"][:, 0]), ex["eeg_fs"]),
        "ecg": (ex["ecg"] - np.nanmedian(ex["ecg"]), ex["ecg_fs"]),
        "ppg": (ex["ppg"] - np.nanmedian(ex["ppg"]), ex["ppg_fs"]),
    }
    scen = [
        ("Normal", {}),
        (
            "EEG corrupted\n(broadband noise)",
            {"eeg": lambda x, fs: corrupt_noise(x, rng, 0.0)},
        ),
        (
            "PPG corrupted\n(motion artefact)",
            {"ppg": lambda x, fs: corrupt_motion(x, fs, rng)},
        ),
        ("ECG missing\n(sensor off)", {"ecg": lambda x, fs: np.zeros_like(x)}),
    ]
    fig = plt.figure(figsize=(7.2, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 1.15])
    weights = []
    for j, (name, mods) in enumerate(scen):
        sq = {}
        for i, m in enumerate(("eeg", "ecg", "ppg")):
            x, fs = sig[m]
            x = mods[m](x, fs) if m in mods else x
            sq[m] = SQI[m](x, fs)
            ax = fig.add_subplot(gs[i, j])
            ax.plot(np.arange(len(x)) / fs, x, color=T[m], lw=0.6)
            ax.set_xlim(0, ex["w"])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ("left", "bottom"):
                ax.spines[s].set_visible(False)
            ax.text(
                0.98,
                0.93,
                f"SQI {sq[m]:.2f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                color=T["ink"],
                bbox=dict(fc=T["surface"], ec="none", pad=1.5),
            )
            if j == 0:
                ax.set_ylabel(
                    MOD[m],
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=6,
                    color=T["ink"],
                    fontsize=9,
                )
            if i == 0:
                ax.set_title(name, fontsize=8.5, pad=4)
        s = np.array([sq[m] for m in ("eeg", "ecg", "ppg")])
        weights.append(s / s.sum() if s.sum() > 0 else np.full(3, 1 / 3))
    ax = fig.add_subplot(gs[3, :])
    wd = 0.2
    for k, m in enumerate(("eeg", "ecg", "ppg")):
        xs = np.arange(4) + (k - 1) * (wd + 0.02)
        vals = [weights[j][k] for j in range(4)]
        ax.bar(xs, vals, width=wd, color=T[m], label=MOD[m])
        for x0, v in zip(xs, vals):
            ax.text(x0, v + 0.015, f"{v:.2f}", ha="center", fontsize=7, color=T["ink"])
    ax.axhline(1 / 3, color=T["muted"], lw=0.9, ls=(0, (4, 3)))
    ax.text(
        3.55,
        1 / 3,
        "equal weights",
        va="bottom",
        ha="right",
        fontsize=7,
        color=T["ink2"],
    )
    ax.set_xticks(range(4), [s[0].replace("\n", " ") for s in scen])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("fusion weight")
    ax.set_title(
        "Quality-weighted fusion: weight = SQI / sum of SQI (illustration of the principle)"
    )
    ax.legend(ncol=3, loc="upper left")
    hgrid(ax, T)
    fig.suptitle(
        f"Evaluation conditions on a real {args.window_s:g} s window (participant {ex['pid']}); "
        f"corruptions are synthetic",
        fontsize=9,
        x=0.01,
        ha="left",
        color=T["ink"],
    )
    save(fig, args.out, "fig4_conditions", args.fmts)


# ------------------------------------------------------------------ figure 5
def eeg_by_emotion(conn, inv, args):
    bands = {
        "theta (4-8 Hz)": (4, 8),
        "alpha (8-13 Hz)": (8, 13),
        "beta (13-30 Hz)": (13, 30),
    }
    per = []
    for pid in sorted(inv["eeg"])[: args.max_participants]:
        e = inv["eeg"][pid]
        segs = q(
            conn,
            "SELECT emotion, start_sample, end_sample FROM eeg_video_segments WHERE "
            "participant_id = %s AND segment_type = 'video' ORDER BY seq",
            (pid,),
        )
        if len(segs) < 5:
            continue
        ch = pick_channels(e["names"])
        row = {}
        for emo, s, t in segs:
            mid, half = (s + t) // 2, int(args.eeg_seg_s * e["fs"] / 2)
            x = fetch_eeg(
                conn, e["file_id"], max(s, mid - half), min(t, mid + half), e["nch"]
            )
            if x is None or len(x) < 4 * e["fs"]:
                continue
            row[emo] = {
                b: float(
                    np.mean(
                        [
                            np.log10(band_power(x[:, k], e["fs"], *lim) + 1e-12)
                            for k in ch
                        ]
                    )
                )
                for b, lim in bands.items()
            }
        if len(row) >= 5:
            per.append(row)
    return bands, per


def fig_eeg_emotion(bands, per, plt, T, args):
    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 2.9), constrained_layout=True, sharex=True
    )
    rng = np.random.default_rng(0)
    for ax, b in zip(axes, bands):
        z = {e: [] for e in EMOTIONS}
        for row in per:
            vals = np.array([row[e][b] for e in row])
            mu, sd = vals.mean(), vals.std() or 1.0
            for e in row:
                z[e].append((row[e][b] - mu) / sd)
        for i, e in enumerate(EMOTIONS):
            v = np.array(z[e])
            if len(v) < 2:
                continue
            ax.scatter(
                i + rng.uniform(-0.18, 0.18, len(v)),
                v,
                s=5,
                color=T["eeg"],
                alpha=0.18,
                lw=0,
            )
            ax.errorbar(
                i,
                v.mean(),
                yerr=1.96 * v.std(ddof=1) / np.sqrt(len(v)),
                color=T["ink"],
                marker="o",
                ms=4.5,
                mfc=T["eeg"],
                mec=T["ink"],
                lw=1.4,
                capsize=2.5,
            )
        ax.axhline(0, color=T["axis"], lw=0.8)
        ax.set_title(b)
        ax.set_xticks(range(6), EMOTIONS, rotation=40, ha="right")
        hgrid(ax, T)
    axes[0].set_ylabel("log power, z within participant")
    fig.suptitle(
        f"Frontal EEG per emotion video: mean and 95% CI (n = {len(per)} participants, "
        f"{args.eeg_seg_s:g} s per video); faint dots = participants",
        fontsize=9,
        x=0.01,
        ha="left",
        color=T["ink"],
    )
    save(fig, args.out, "fig5_eeg_by_emotion", args.fmts)


# ------------------------------------------------------------------ figure 6: clock check
def collect_clock(conn, inv, args):
    """For each participant with all three sensors: heart rate from the ECG R peaks against the
    E4's own 1 Hz heart rate over the first video, scanning a lag of -30..+30 s. If the tables
    share one clock the best lag is near 0 (the E4 averages over ~10 s, so a few seconds of lag are
    normal); a whole-hour or minutes-long offset shows up as a low correlation at every lag.
    """
    res, lags = [], np.arange(-30, 31)
    pad = 40
    for pid in sorted(inv["eeg"]):
        if len(res) >= args.max_participants:
            break
        if pid not in inv["ecg"] or pid not in inv["e4"]:
            continue
        e = inv["eeg"][pid]
        seg = q(
            conn,
            "SELECT start_sample, end_sample FROM eeg_video_segments WHERE participant_id = %s "
            "AND segment_type = 'video' AND emotion IS NOT NULL ORDER BY seq LIMIT 1",
            (pid,),
        )
        if not seg:
            continue
        s0, s1 = seg[0]
        length = min(args.clock_s, (s1 - s0) / e["fs"])
        if length < 90:
            continue
        t_a = e["ts"] + timedelta(seconds=s0 / e["fs"])
        tg, ecg = fetch_window(
            conn, "ecg_experiment", ["ecg"], pid, t_a, t_a + timedelta(seconds=length)
        )
        th, hr = fetch_window(
            conn,
            "e4_hr",
            ["hr"],
            pid,
            t_a - timedelta(seconds=pad),
            t_a + timedelta(seconds=length + pad),
        )
        if tg is None or th is None or len(th) < 30 or len(tg) < length * 100:
            continue
        pk = ecg_peaks(ecg[:, 0], rate(tg))
        if len(pk) < 30:
            continue
        bt = tg[pk]
        inst = 60.0 / np.diff(bt)
        ok = (inst > 35) & (inst < 200)
        mid = ((bt[1:] + bt[:-1]) / 2)[ok]
        if ok.sum() < 20:
            continue
        grid = np.arange(0, int(length))
        ecg_hr = np.convolve(np.interp(grid, mid, inst[ok]), np.ones(10) / 10, "same")
        e4t = th - pad  # seconds relative to t_a
        r = []
        for lag in lags:
            e4v = np.interp(grid + lag, e4t, hr[:, 0])
            a, b = ecg_hr[10:-10], e4v[10:-10]
            r.append(np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan)
        r = np.array(r)
        if not np.isfinite(r).any():
            continue
        k = int(np.nanargmax(r))
        res.append(
            dict(
                pid=pid, lag=int(lags[k]), r_best=float(r[k]), r0=float(r[lags == 0][0])
            )
        )
    return res


def fig_clock(res, plt, T, args):
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.2),
        constrained_layout=True,
        gridspec_kw=dict(width_ratios=[1, 1.3]),
    )
    lag = np.array([r["lag"] for r in res])
    a.hist(lag, bins=np.arange(-31.5, 32, 3), color=T["muted"])
    a.axvline(0, color=T["ink2"], lw=0.8, ls=(0, (4, 3)))
    a.set_xlabel("lag of best match, E4 HR minus ECG HR (s)")
    a.set_ylabel("participants")
    a.set_title("Best lag between ECG and E4 heart rate")
    hgrid(a, T)
    order = np.argsort([r["r_best"] for r in res])
    x = np.arange(len(res))
    b.scatter(x, [res[i]["r0"] for i in order], s=10, color=T["ecg"], label="lag 0")
    b.scatter(
        x, [res[i]["r_best"] for i in order], s=10, color=T["ppg"], label="best lag"
    )
    b.set_xticks(x, [res[i]["pid"] for i in order], rotation=90, fontsize=5)
    b.set_ylabel("Pearson r (ECG HR vs E4 HR)")
    b.set_title("Agreement per participant")
    b.legend(loc="lower right")
    hgrid(b, T)
    save(fig, args.out, "fig6_clock_check", args.fmts)
    return [
        f"clock check ({len(res)} participants, first video, {args.clock_s:g} s): median best lag "
        f"{np.median(lag):g} s, within +-10 s for {np.mean(np.abs(lag) <= 10):.0%}; median r at lag 0 "
        f"{np.median([r['r0'] for r in res]):.2f}"
    ]


# ------------------------------------------------------------------ cache figures (7-11)
def load_cache(args):
    p = Path(args.cache)
    if not p.exists():
        return None, None
    d = np.load(p, allow_pickle=False)
    meta = {k: d[k] for k in ("y", "pid", "seg", "q_eeg", "q_ecg", "q_ppg")}
    return d, meta


def fig_windows(meta, plt, T, args):
    y = meta["y"]
    qm = {m: meta[f"q_{m}"] > 0 for m in MODS}
    e, c, p = qm["eeg"], qm["ecg"], qm["ppg"]
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.1),
        constrained_layout=True,
        gridspec_kw=dict(width_ratios=[1, 1.1]),
    )
    counts = [int((y == k).sum()) for k in EMOTIONS]
    a.bar(range(6), counts, color=T["muted"], width=0.65)
    for i, v in enumerate(counts):
        a.text(i, v, str(v), ha="center", va="bottom", fontsize=7, color=T["ink"])
    a.set_xticks(range(6), EMOTIONS, rotation=40, ha="right")
    a.set_ylabel("windows")
    a.set_title("Windows per emotion class")
    hgrid(a, T)
    combos = [
        ("EEG + ECG + PPG", e & c & p),
        ("EEG + ECG", e & c & ~p),
        ("EEG + PPG", e & ~c & p),
        ("EEG only", e & ~c & ~p),
        ("no EEG", ~e),
    ]
    vals = [int(m.sum()) for _, m in combos]
    b.barh(range(len(combos)), vals[::-1], color=T["muted"], height=0.62)
    b.set_yticks(range(len(combos)), [n for n, _ in combos][::-1])
    for i, v in enumerate(vals[::-1]):
        b.text(
            v, i, f" {v} ({v / len(y):.0%})", va="center", fontsize=7, color=T["ink"]
        )
    b.set_xlim(0, max(vals) * 1.25)
    b.set_xlabel("windows")
    b.set_title("Which sensors have usable signal in a window")
    b.grid(axis="x", color=T["grid"], lw=0.6)
    b.set_axisbelow(True)
    save(fig, args.out, "fig7_windows", args.fmts)
    return [
        f"training windows: {len(y)} from {len(set(meta['pid']))} participants "
        f"({args.window_s:g} s windows); usable signal EEG/ECG/PPG: "
        f"{e.mean():.0%}/{c.mean():.0%}/{p.mean():.0%}; all three: {(e & c & p).mean():.0%}"
    ]


def fig_sqi_weights(meta, plt, T, args):
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.2),
        constrained_layout=True,
        gridspec_kw=dict(width_ratios=[1.2, 1]),
    )
    bins = np.linspace(0, 1, 26)
    miss = {}
    for m in MODS:
        v = meta[f"q_{m}"]
        miss[m] = float(np.mean(v <= 0))
        a.hist(v[v > 0], bins=bins, histtype="stepfilled", color=T[m], alpha=0.35, lw=0)
        a.hist(
            v[v > 0],
            bins=bins,
            histtype="step",
            color=T[m],
            lw=1.3,
            label=f"{MOD[m]} (no signal {miss[m]:.0%})",
        )
    a.set_xlabel("SQI of the window (0 = flat / missing, not shown)")
    a.set_ylabel("windows")
    a.set_title("SQI of the training windows")
    a.legend(loc="upper left")
    hgrid(a, T)
    Q = np.stack([meta[f"q_{m}"] for m in MODS], 1).clip(min=0)
    ok = Q.sum(1) > 0
    W = Q[ok] / Q[ok].sum(1, keepdims=True)
    for i, m in enumerate(MODS):
        b.boxplot(
            W[:, i],
            positions=[i],
            widths=0.5,
            showfliers=False,
            patch_artist=True,
            boxprops=dict(facecolor=T[m], alpha=0.35, edgecolor=T["axis"]),
            medianprops=dict(color=T["ink"], lw=1.4),
            whiskerprops=dict(color=T["axis"]),
            capprops=dict(color=T["axis"]),
        )
    b.axhline(1 / 3, color=T["muted"], lw=0.9, ls=(0, (4, 3)))
    b.set_xticks(range(3), [MOD[m] for m in MODS])
    b.set_ylim(0, 1)
    b.set_ylabel("fusion weight")
    b.set_title("Weights implied by the SQI (gamma = 1)")
    hgrid(b, T)
    save(fig, args.out, "fig8_sqi_weights", args.fmts)
    med = np.median(W, 0)
    return [
        "SQI median of usable training windows: "
        + ", ".join(
            f"{MOD[m]} {np.median(meta[f'q_{m}'][meta[f'q_{m}'] > 0]):.2f}"
            for m in MODS
        )
        + "; median implied weight EEG/ECG/PPG: "
        + "/".join(f"{x:.2f}" for x in med)
    ]


def fig_psd(d, meta, plt, T, args):
    from scipy.signal import welch

    rng = np.random.default_rng(args.seed)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), constrained_layout=True)
    for ax, m in zip(axes, MODS):
        idx = np.flatnonzero(meta[f"q_{m}"] > 0)
        if not len(idx):
            continue
        idx = np.sort(rng.choice(idx, min(2000, len(idx)), replace=False))
        X = d[f"x_{m}"]
        sub = X[idx]
        del X
        fs = FS_MODEL[m]
        f, pw = welch(sub, fs=fs, nperseg=min(sub.shape[-1], fs * 4), axis=-1)
        pw = pw.mean((0, 1))
        k = f > 0
        lo, hi = BANDS_MODEL[m]
        ax.axvspan(lo, hi, color=T[m], alpha=0.12, lw=0)
        ax.loglog(f[k], pw[k], color=T[m], lw=1.3)
        ax.set_title(f"{MOD[m]} ({fs} Hz)")
        ax.set_xlabel("frequency (Hz)")
        hgrid(ax, T)
    axes[0].set_ylabel("mean power (a.u., after per-participant scaling)")
    fig.suptitle(
        "Average spectrum of the model input windows; shaded = band-pass used in preprocessing",
        fontsize=9,
        x=0.01,
        ha="left",
        color=T["ink"],
    )
    save(fig, args.out, "fig9_psd", args.fmts)


def window_rate(fn, x, fs):
    """Rate in bpm of one window from peak intervals, nan if the beats are not regular."""
    pk = fn(x, fs)
    if len(pk) < 5 or beat_regularity(pk, fs) < 0.6:
        return np.nan
    return 60.0 * fs / float(np.median(np.diff(pk)))


def hr_from_cache(d, meta, args, per=24):
    rng = np.random.default_rng(args.seed)
    y, pid = meta["y"], meta["pid"]
    usable = (meta["q_ecg"] > 0) | (meta["q_ppg"] > 0)
    sel = []
    for p in sorted(set(pid)):
        for e in EMOTIONS:
            ix = np.flatnonzero((pid == p) & (y == e) & usable)
            if len(ix):
                sel.append(rng.choice(ix, min(per, len(ix)), replace=False))
    if not sel:
        return None
    sel = np.sort(np.concatenate(sel))
    out = dict(pid=pid[sel], emo=y[sel])
    for m, fn in (("ecg", ecg_peaks), ("ppg", ppg_peaks)):
        X = d[f"x_{m}"]
        xs = X[sel][:, 0]
        del X
        ok = meta[f"q_{m}"][sel] > 0
        out[m] = np.array(
            [
                window_rate(fn, xs[i], FS_MODEL[m]) if ok[i] else np.nan
                for i in range(len(sel))
            ]
        )
    return out


def fig_hr_emotion(h, plt, T, args):
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.0), constrained_layout=True, sharex=True
    )
    rng = np.random.default_rng(0)
    facts = []
    for ax, m in zip(axes, ("ecg", "ppg")):
        rows = []
        for p in sorted(set(h["pid"])):
            row = {}
            for e in EMOTIONS:
                v = h[m][(h["pid"] == p) & (h["emo"] == e)]
                v = v[np.isfinite(v)]
                if len(v) >= 3:
                    row[e] = float(np.mean(v))
            if len(row) >= 5:
                rows.append(row)
        z = {e: [] for e in EMOTIONS}
        for row in rows:
            vals = np.array(list(row.values()))
            mu, sd = vals.mean(), vals.std() or 1.0
            for e in row:
                z[e].append((row[e] - mu) / sd)
        for i, e in enumerate(EMOTIONS):
            v = np.array(z[e])
            if len(v) < 2:
                continue
            ax.scatter(
                i + rng.uniform(-0.18, 0.18, len(v)),
                v,
                s=5,
                color=T[m],
                alpha=0.2,
                lw=0,
            )
            ax.errorbar(
                i,
                v.mean(),
                yerr=1.96 * v.std(ddof=1) / np.sqrt(len(v)),
                color=T["ink"],
                marker="o",
                ms=4.5,
                mfc=T[m],
                mec=T["ink"],
                lw=1.4,
                capsize=2.5,
            )
        ax.axhline(0, color=T["axis"], lw=0.8)
        ax.set_title(f"{MOD[m]} heart rate (n = {len(rows)})")
        ax.set_xticks(range(6), EMOTIONS, rotation=40, ha="right")
        hgrid(ax, T)
        facts.append(f"{MOD[m]} HR per emotion uses {len(rows)} participants")
    axes[0].set_ylabel("heart rate, z within participant")
    fig.suptitle(
        "Heart rate per emotion video: mean and 95% CI over participants; faint dots = participants",
        fontsize=9,
        x=0.01,
        ha="left",
        color=T["ink"],
    )
    save(fig, args.out, "fig10_hr_by_emotion", args.fmts)
    return facts


def fig_hr_agreement(h, plt, T, args):
    ok = np.isfinite(h["ecg"]) & np.isfinite(h["ppg"])
    if ok.sum() < 20:
        print(
            "  fewer than 20 windows with both ECG and PPG heart rate; fig 11 skipped"
        )
        return []
    a_, b_ = h["ecg"][ok], h["ppg"][ok]
    r = float(np.corrcoef(a_, b_)[0, 1])
    diff, mean = b_ - a_, (a_ + b_) / 2
    bias, sd = float(diff.mean()), float(diff.std())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    a.scatter(a_, b_, s=5, color=T["ppg"], alpha=0.3, lw=0)
    lim = [min(a_.min(), b_.min()), max(a_.max(), b_.max())]
    a.plot(lim, lim, color=T["ink2"], lw=0.8, ls=(0, (4, 3)))
    a.set_xlabel("heart rate from ECG (bpm)")
    a.set_ylabel("pulse rate from PPG (bpm)")
    a.set_title(f"Per-window agreement (r = {r:.2f}, n = {ok.sum()})")
    hgrid(a, T)
    b.scatter(mean, diff, s=5, color=T["ppg"], alpha=0.3, lw=0)
    for v, ls in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
        b.axhline(v, color=T["ink2"], lw=0.9, ls=ls)
    b.set_xlabel("mean of the two (bpm)")
    b.set_ylabel("PPG minus ECG (bpm)")
    b.set_title(f"Bland-Altman: bias {bias:.1f}, limits +-{1.96 * sd:.1f} bpm")
    hgrid(b, T)
    save(fig, args.out, "fig11_hr_agreement", args.fmts)
    return [
        f"ECG vs PPG rate: r = {r:.2f}, bias {bias:.1f} bpm, 95% limits +-{1.96 * sd:.1f} bpm (n = {ok.sum()} windows)"
    ]


# ------------------------------------------------------------------ metrics figures (12-14)
def load_metrics(spec):
    paths = []
    for s in spec.split(","):
        paths += sorted(glob.glob(s.strip()))
    out = []
    for p in dict.fromkeys(paths):
        try:
            m = json.load(open(p))
        except (OSError, ValueError):
            continue
        if "val" in m and "scenarios" in m:  # skip --all runs, they have no validation
            out.append(m)
    return out


def group_metrics(ms):
    g = {}
    for m in ms:
        g.setdefault((tuple(m["modalities"]), m["task"]), []).append(m)
    return g


def main_group(g):
    key = max(g, key=lambda k: (len(k[0]), len(g[k])))
    return key, g[key]


def ms_sd(v):
    v = np.array(v, float)
    return float(v.mean()), float(v.std()) if len(v) > 1 else 0.0


def fig_robustness(ms, key, plt, T, args):
    names = list(ms[0]["scenarios"])
    qa = {
        n: ms_sd([m["scenarios"][n]["accuracy"] for m in ms if n in m["scenarios"]])
        for n in names
    }
    ea = {
        n: ms_sd(
            [
                m["scenarios"][n]["equal_weights"]["accuracy"]
                for m in ms
                if n in m["scenarios"]
            ]
        )
        for n in names
    }
    chance = ms[0]["chance"]
    fig, ax = plt.subplots(
        figsize=(7.2, 0.33 * len(names) + 1.4), constrained_layout=True
    )
    y = np.arange(len(names))[::-1]
    h = 0.38
    ax.barh(
        y + h / 2,
        [qa[n][0] for n in names],
        h,
        xerr=[qa[n][1] for n in names],
        color=T["mk_complete"],
        label="quality-weighted",
        error_kw=dict(lw=0.8, ecolor=T["ink2"]),
    )
    ax.barh(
        y - h / 2,
        [ea[n][0] for n in names],
        h,
        xerr=[ea[n][1] for n in names],
        color=T["muted"],
        label="equal weights",
        error_kw=dict(lw=0.8, ecolor=T["ink2"]),
    )
    ax.axvline(chance, color=T["ink2"], lw=0.8, ls=(0, (4, 3)))
    ax.text(chance, y[0] + 0.75, " chance", fontsize=7, color=T["ink2"], va="bottom")
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1)
    ax.set_xlabel("validation accuracy (unseen participants)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", color=T["grid"], lw=0.6)
    ax.set_axisbelow(True)
    n = len(ms)
    ax.set_title(
        f"Robustness to corrupted / missing sensors ({'+'.join(MOD[m] for m in key[0])}, "
        f"{'mean +- SD over ' + str(n) + ' folds' if n > 1 else '1 fold'})"
    )
    save(fig, args.out, "fig12_robustness", args.fmts)
    gain = [(n, qa[n][0] - ea[n][0]) for n in names if n != "normal"]
    best = max(gain, key=lambda t: t[1])
    return [
        f"normal accuracy {qa['normal'][0]:.3f} (equal weights {ea['normal'][0]:.3f}); biggest quality-weighted "
        f"gain: '{best[0]}' +{best[1] * 100:.1f} points"
    ]


def fig_confusion(ms, key, plt, T, args):
    labels = ms[0]["labels"]
    cm = np.sum([np.array(m["confusion_matrix"]) for m in ms], 0).astype(float)
    nrm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4.2), constrained_layout=True)
    ax.imshow(nrm, vmin=0, vmax=1, cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                f"{nrm[i, j]:.0%}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if nrm[i, j] > 0.55 else T["ink"],
            )
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix, row-normalised ({len(ms)} fold(s) summed)")
    save(fig, args.out, "fig13_confusion", args.fmts)
    return [
        f"confusion-matrix accuracy {np.trace(cm) / cm.sum():.3f}; per-class recall "
        + ", ".join(f"{l} {v:.0%}" for l, v in zip(labels, np.diag(nrm)))
    ]


def fig_ablation_quant(groups, key, ms, plt, T, args):
    task = key[1]
    same = sorted(
        ((k, v) for k, v in groups.items() if k[1] == task),
        key=lambda kv: (len(kv[0][0]), kv[0][0]),
    )
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.2),
        constrained_layout=True,
        gridspec_kw=dict(width_ratios=[1.3, 1]),
    )
    x = np.arange(len(same))
    for off, (met, lab, col) in enumerate(
        (
            ("accuracy", "accuracy", T["mk_complete"]),
            ("macro_f1", "macro-F1", T["muted"]),
        )
    ):
        st = [ms_sd([m["val"][met] for m in v]) for _, v in same]
        a.bar(
            x + (off - 0.5) * 0.38,
            [s[0] for s in st],
            0.36,
            yerr=[s[1] for s in st],
            color=col,
            label=lab,
            error_kw=dict(lw=0.8, ecolor=T["ink2"]),
        )
    a.axhline(same[0][1][0]["chance"], color=T["ink2"], lw=0.8, ls=(0, (4, 3)))
    a.set_xticks(
        x, ["+".join(MOD[m] for m in k[0]) + f"\n(n={len(v)})" for k, v in same]
    )
    a.set_ylabel("validation score")
    a.set_title("Modality ablation (dashed = chance)")
    a.legend(loc="upper left")
    hgrid(a, T)
    fl = ms_sd([m["val"]["accuracy"] for m in ms])
    items = [("float32", fl)]
    for bits in ("int16", "int8"):
        vals = [
            m["fixed_point_weights"][bits]["accuracy"]
            for m in ms
            if bits in m.get("fixed_point_weights", {})
        ]
        if vals:
            items.append((f"{bits} weights", ms_sd(vals)))
    b.bar(
        range(len(items)),
        [v[0] for _, v in items],
        0.55,
        yerr=[v[1] for _, v in items],
        color=T["muted"],
        error_kw=dict(lw=0.8, ecolor=T["ink2"]),
    )
    for i, (_, v) in enumerate(items):
        b.text(
            i,
            v[0] + v[1] + 0.005,
            f"{v[0]:.3f}",
            ha="center",
            fontsize=7,
            color=T["ink"],
        )
    b.set_xticks(range(len(items)), [n for n, _ in items])
    lo = min(v[0] for _, v in items)
    b.set_ylim(max(0, lo - 0.1), min(1, max(v[0] for _, v in items) + 0.06))
    b.set_ylabel("validation accuracy")
    b.set_title("Weight quantisation (full model)")
    hgrid(b, T)
    save(fig, args.out, "fig14_ablation_quant", args.fmts)
    return [
        "ablation accuracy: "
        + "; ".join(
            f"{'+'.join(MOD[m] for m in k[0])} {ms_sd([m['val']['accuracy'] for m in v])[0]:.3f}"
            for k, v in same
        )
        + "; quantisation: "
        + ", ".join(f"{n} {v[0]:.3f}" for n, v in items)
    ]


# ------------------------------------------------------------------ main
def main(conn=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    ap.add_argument(
        "--only",
        default=",".join(str(i) for i in range(1, 15)),
        help="figures to make, e.g. 1,3",
    )
    ap.add_argument("--participant")
    ap.add_argument(
        "--n-windows",
        type=int,
        default=12,
        help="random windows per participant and modality",
    )
    ap.add_argument("--max-participants", type=int, default=40)
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument(
        "--eeg-seg-s",
        type=float,
        default=60.0,
        help="seconds of each video used in fig 5",
    )
    ap.add_argument(
        "--clock-s",
        type=float,
        default=180.0,
        help="seconds of the first video used in fig 6",
    )
    ap.add_argument(
        "--cache",
        default="model/cache_10s_5s.npz",
        help="windowed-data cache of train_model.py (figs 7-11)",
    )
    ap.add_argument(
        "--metrics",
        default="model/metrics.json",
        help="comma list / globs of metrics.json files from train_model.py (figs 12-14)",
    )
    ap.add_argument("--theme", choices=THEMES, default="light")
    ap.add_argument("--formats", default="png,pdf")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--legacy-align",
        action="store_true",
        help="fig 2: old EEG->E4 tag matching and whole-hour ECG shift instead of one clock",
    )
    ap.add_argument(
        "--eeg-offset-s",
        type=float,
        help="(legacy) EEG->E4 clock offset; skips the tag matching",
    )
    ap.add_argument(
        "--ecg-shift-s",
        type=float,
        help="(legacy) ECG minus E4 clock difference (default: whole hours)",
    )
    args = ap.parse_args()
    args.fmts = [f.strip() for f in args.formats.split(",") if f.strip()]
    want = {x.strip() for x in args.only.split(",")}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    plt, T = setup(args.theme)
    rng = np.random.default_rng(args.seed)
    facts = []

    if want & DB_FIGS:
        conn = conn or connect()
        print("Reading inventory ...")
        inv = inventory(conn)
        if not (inv["eeg"] or inv["ecg"] or inv["e4"]):
            sys.exit(
                "no data found in eeg_downsample_files / ecg_experiment_files / e4_hr"
            )
        if "1" in want:
            print("Figure 1: dataset overview")
            facts += fig_overview(inv, plt, T, args)
        ex = None
        if want & {"2", "4"}:
            print("Finding an example trial with all three sensors ...")
            ex = get_example(conn, inv, args)
            if ex is None:
                print(
                    "  no participant with EEG + ECG + E4 data in a usable window; figures 2 and 4 skipped"
                )
        if "2" in want and ex:
            print("Figure 2: signal examples")
            fig_examples(ex, plt, T, args)
        if "3" in want:
            print(
                "Figure 3: signal quality (reads many short windows, this takes a while)"
            )
            res = collect_quality(conn, inv, args, rng)
            quart = fig_quality(res, plt, T, args)
            facts.append(
                "SQI quartiles (25/50/75%) of random windows: "
                + "; ".join(f"{MOD[m]} {v}" for m, v in quart.items())
            )
            facts.append(
                "windows used: "
                + ", ".join(f"{MOD[m]} {len(res[m])}" for m in ("eeg", "ecg", "ppg"))
            )
        if "4" in want and ex:
            print("Figure 4: evaluation conditions")
            fig_conditions(ex, plt, T, args)
        if "5" in want:
            print("Figure 5: EEG band power per emotion")
            bands, per = eeg_by_emotion(conn, inv, args)
            if len(per) >= 3:
                fig_eeg_emotion(bands, per, plt, T, args)
                facts.append(
                    f"fig 5 uses {len(per)} participants with >= 5 video segments"
                )
            else:
                print(
                    "  fewer than 3 participants have eeg_video_segments rows; run build_eeg_segments.py first"
                )
        if "6" in want:
            print("Figure 6: clock check ECG vs E4")
            res = collect_clock(conn, inv, args)
            if len(res) >= 3:
                facts += fig_clock(res, plt, T, args)
            else:
                print(
                    "  fewer than 3 participants with usable ECG + E4 heart rate; fig 6 skipped"
                )

    if want & {"7", "8", "9", "10", "11"}:
        d, meta = load_cache(args)
        if d is None:
            print(
                f"cache {args.cache} not found (run train_model.py first or pass --cache); figs 7-11 skipped"
            )
        else:
            if "7" in want:
                print("Figure 7: windows overview")
                facts += fig_windows(meta, plt, T, args)
            if "8" in want:
                print("Figure 8: SQI distribution and weights")
                facts += fig_sqi_weights(meta, plt, T, args)
            if "9" in want:
                print("Figure 9: spectra")
                fig_psd(d, meta, plt, T, args)
            if want & {"10", "11"}:
                print("Heart rate per window from the cache ...")
                h = hr_from_cache(d, meta, args)
                if h is None:
                    print("  no usable ECG / PPG windows; figs 10-11 skipped")
                else:
                    if "10" in want:
                        print("Figure 10: heart rate by emotion")
                        facts += fig_hr_emotion(h, plt, T, args)
                    if "11" in want:
                        print("Figure 11: ECG vs PPG heart rate")
                        facts += fig_hr_agreement(h, plt, T, args)

    if want & {"12", "13", "14"}:
        allm = load_metrics(args.metrics)
        if not allm:
            print(f"no validation metrics found in {args.metrics}; figs 12-14 skipped")
        else:
            groups = group_metrics(allm)
            key, ms = main_group(groups)
            print(
                f"Metrics: {len(allm)} run(s); full model = {'+'.join(key[0])}, task {key[1]}, {len(ms)} fold(s)"
            )
            if "12" in want:
                print("Figure 12: robustness")
                facts += fig_robustness(ms, key, plt, T, args)
            if "13" in want:
                print("Figure 13: confusion matrix")
                facts += fig_confusion(ms, key, plt, T, args)
            if "14" in want:
                print("Figure 14: ablation + quantisation")
                facts += fig_ablation_quant(groups, key, ms, plt, T, args)

    if facts:
        p = Path(args.out) / "dataset_facts.txt"
        p.write_text("\n".join(facts) + "\n")
        print("\nFacts for the text:\n  " + "\n  ".join(facts) + f"\n(saved to {p})")


if __name__ == "__main__":
    main()
