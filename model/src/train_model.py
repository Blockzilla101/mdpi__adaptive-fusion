"""Train the quality-weighted EEG + ECG + PPG fusion model on the data in MariaDB.

Task: which emotion video (neutral, fear, sad, happy, anger, disgust) a participant was watching,
from 10 s windows. Subject-independent: the participants in the validation set are never seen in
training, which is the honest way to report accuracy for the thesis.

    uv run train_model.py                      # 5-fold subject split, fold 0, EEG+ECG+PPG
    uv run train_model.py --fold 3             # another fold (run 0..4 and average them)
    uv run train_model.py --modalities eeg     # EEG only baseline (the ablation for the paper)
    uv run train_model.py --task valence       # negative / neutral / positive (3 classes)
    uv run train_model.py --task binary        # positive vs negative; neutral windows omitted
    uv run train_model.py --all                # train on every participant -> final weights
    uv run train_model.py --dry-run            # load + window the data, print counts, no training
    uv run train_model.py --workers 6 --rebuild  # rebuild the cache with 6 parallel processes
    uv run train_model.py --gpus 2 --batch 256 --lr 3e-3   # two CUDA GPUs (e.g. 2x RTX 3060)

    # --- accuracy / tuning (new) ---
    uv run train_model.py --cv --folds 10      # run every fold, report mean +- std (the number for the thesis)
    uv run train_model.py --tune 12 --tune-folds 2   # random search of hyper-parameters (scored on inner validation)
    uv run train_model.py --window-s 6 --stride-s 2 --rebuild   # more / shorter windows (new cache)
    uv run train_model.py --width 1.5 --drop 0.4 --wd 5e-2 --shift 0.1   # bigger model + stronger regularisation

Model selection: by default the best epoch is picked on a held-out slice of the TRAINING participants
(--inner-val, default 15 %), never on the validation participants, so the reported validation numbers are
unbiased. --select-on-val restores the old behaviour (optimistic, do not report it).

Alignment: each video segment defines an EEG-anchored time interval. EEG sample indices and ECG/PPG
row timestamps are mapped onto a common per-modality sample grid at the model rates before filtering;
all modalities then use identical window start times. Timestamp gaps over the coverage threshold mark
the affected sensor window unavailable instead of silently shifting later windows. This requires
rebuilding caches created by the previous index-only slicing implementation.

Evaluation (matches the abstract): validation accuracy / macro-F1 under normal operation, with each
sensor corrupted (noise / motion artefact), and with each sensor missing, for the quality-weighted
fusion and for fixed equal weights; plus accuracy with the weights rounded to int16 / int8.

Must sit next to visualize_data.py (it reuses its database helpers, signal-quality code and the
EEG <-> E4 clock alignment). Database settings come from .env (DB_HOST, DB_PORT, DB_USER,
DB_PASSWORD, DB_NAME), like the other scripts.

Output (folder --out, default 'model'):
    model.pt        PyTorch state_dict + config   (torch.load it to resume or deploy)
    weights.npz     every tensor as float32 numpy (use this for quantisation / the RTL side)
    config.json     channels, sampling rates, window length, labels, SQI definitions
    metrics.json    validation accuracy / macro-F1 for all sensors and with each sensor removed
    cache_timestamp_grid_v2_*.npz  timestamp-aligned windows; old unversioned caches are rejected

Hardware: this is a ~85 k parameter 1-D CNN. It trains on the CPU (Ryzen 5 5500U, 6 cores) in
minutes and needs well under 2 GB of RAM. The Vega iGPU is not used: PyTorch has no supported
backend for it on Windows or Linux, and a model this small would not run faster there anyway.
On a machine with NVIDIA GPUs, --device cuda uses one card and --gpus N spreads each batch across
cuda:0..N-1 with torch.nn.DataParallel.
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
import math
from datetime import timedelta
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:  # only needed to read the database; training from a cache (e.g. on a GPU server) needs neither
    import visualize_data as viz  # noqa: E402  (database helpers, alignment)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    viz = None

EMOTIONS = ["neutral", "fear", "sad", "happy", "anger", "disgust"]
VALENCE = {
    "neutral": "neutral",
    "happy": "positive",
    "fear": "negative",
    "sad": "negative",
    "anger": "negative",
    "disgust": "negative",
}
VALENCE_LABELS = ["negative", "neutral", "positive"]
BINARY_LABELS = ["negative", "positive"]


def encode_task_labels(raw_labels, task):
    """Encode raw ECSMP emotion labels; binary valence excludes neutral samples."""
    if task == "emotion":
        labels = EMOTIONS
        keep = np.ones(len(raw_labels), dtype=bool)
        mapped = [str(e).strip().lower() for e in raw_labels]
    elif task == "valence":
        labels = VALENCE_LABELS
        keep = np.ones(len(raw_labels), dtype=bool)
        mapped = [VALENCE[str(e).strip().lower()] for e in raw_labels]
    elif task == "binary":
        labels = BINARY_LABELS
        normalized = [str(e).strip().lower() for e in raw_labels]
        keep = np.asarray([e != "neutral" for e in normalized], dtype=bool)
        mapped = [VALENCE[e] for e in normalized]
    else:
        raise ValueError(f"Unknown task: {task}")
    y = np.asarray(
        [labels.index(mapped[i]) for i in np.flatnonzero(keep)], dtype=np.int64
    )
    return labels, keep, y


EEG_PREF = ["FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F8"]
FS = {"eeg": 125, "ecg": 128, "ppg": 64}  # model rates after resampling
SRC_FS = {"eeg": 250, "ecg": 512, "ppg": 64}  # database rates
MODS = ["eeg", "ecg", "ppg"]
ALIGNMENT_VERSION = "timestamp_grid_v2"


# ------------------------------------------------------------------ signal quality + filtering
def band_share(x, fs, lo, hi, lo_all, hi_all):
    """Share of the power in [lo, hi] relative to [lo_all, hi_all]; x is (channels, samples)."""
    f, p = signal.welch(x, fs=fs, nperseg=min(x.shape[-1], int(fs * 4)), axis=-1)
    num = p[:, (f >= lo) & (f <= hi)].sum(-1)
    den = p[:, (f >= lo_all) & (f <= hi_all)].sum(-1) + 1e-12
    return float(np.clip(num / den, 0, 1).mean())


def sqi_window(mod, x):
    """Heuristic quality index in [0, 1]; 0 for flat / non-finite windows."""
    if not np.all(np.isfinite(x)) or np.all(np.std(x, axis=-1) < 1e-9):
        return 0.0
    x = x - x.mean(-1, keepdims=True)
    if mod == "eeg":
        return band_share(x, FS[mod], 1, 40, 0.5, 60)
    if mod == "ecg":
        return band_share(x, FS[mod], 5, 25, 0.5, 60)
    return band_share(x, FS[mod], 0.5, 4, 0.3, 15)


BANDS = {"eeg": (1, 45), "ecg": (0.5, 40), "ppg": (0.5, 8)}


def prep(mod, raw, src_fs):
    """raw (samples, channels) at the database rate src_fs (read from the database, not assumed)
    -> (channels, samples) at the model rate (before filtering = 'raw', used for the SQI) and
    filtered."""
    x = np.nan_to_num(raw.T.astype(np.float64))
    up, down = FS[mod], int(round(src_fs))
    if up != down:
        g = np.gcd(up, down)
        x = signal.resample_poly(x, up // g, down // g, axis=-1)
    lo, hi = BANDS[mod]
    sos = signal.butter(3, [lo, hi], btype="band", fs=FS[mod], output="sos")
    return x, signal.sosfiltfilt(sos, x, axis=-1)


def timestamp_rate(t):
    """Robust approximate rate from unique sorted timestamps (tolerates duplicate DB stamps)."""
    t = np.asarray(t, dtype=np.float64)
    t = np.unique(t[np.isfinite(t)])
    dt = np.diff(t)
    dt = dt[dt > 0]
    return float(1.0 / np.median(dt)) if len(dt) else float("nan")


def resample_timestamped(t, values, duration_s, target_fs, source_fs):
    """Align timestamped rows to an EEG-anchored grid, with anti-aliased rate conversion.

    Timestamp jitter is first interpolated onto a regular source-rate grid anchored at t=0; scipy's
    polyphase resampler then performs source->model-rate conversion. Returns raw-style (samples,
    channels) plus a target coverage mask. Unsupported times and large source gaps are flagged so
    those sensor windows can be suppressed.
    """
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] != len(t):
        raise ValueError("timestamp/value length mismatch")
    if not np.isfinite(source_fs) or source_fs <= 0:
        raise ValueError("source_fs must be a positive finite rate")
    finite_t = np.isfinite(t) & (t >= -1e-9) & (t < duration_s + 1e-9)
    t, values = t[finite_t], values[finite_t]
    n_source = max(0, int(np.ceil(duration_s * source_fs - 1e-10)))
    n_target = max(0, int(np.ceil(duration_s * target_fs - 1e-10)))
    source_grid_t = np.arange(n_source, dtype=np.float64) / source_fs
    target_t = np.arange(n_target, dtype=np.float64) / target_fs
    aligned = np.zeros((values.shape[1], n_target), dtype=np.float64)
    covered = np.zeros(n_target, dtype=bool)
    if len(t) < 2 or n_source == 0 or n_target == 0:
        return aligned.T, covered

    order = np.argsort(t, kind="stable")
    t, values = t[order], values[order]
    unique_t, inverse = np.unique(t, return_inverse=True)
    if len(unique_t) < 2:
        return aligned.T, covered
    unique_v = np.full((len(unique_t), values.shape[1]), np.nan, dtype=np.float64)
    for ch in range(values.shape[1]):
        finite = np.isfinite(values[:, ch])
        sums = np.bincount(
            inverse[finite], weights=values[finite, ch], minlength=len(unique_t)
        )
        counts = np.bincount(inverse[finite], minlength=len(unique_t))
        np.divide(sums, counts, out=unique_v[:, ch], where=counts > 0)

    dt = np.diff(unique_t)
    dt = dt[dt > 0]
    if not len(dt):
        return aligned.T, covered
    max_gap_s = max(0.05, 3.0 * float(np.median(dt)))

    def coverage_at(grid_t):
        right = np.searchsorted(unique_t, grid_t, side="left")
        safe_right = np.minimum(right, len(unique_t) - 1)
        exact = (right < len(unique_t)) & (np.abs(unique_t[safe_right] - grid_t) < 1e-9)
        left_i = np.clip(right - 1, 0, len(unique_t) - 1)
        right_i = np.clip(right, 0, len(unique_t) - 1)
        gap = unique_t[right_i] - unique_t[left_i]
        return (
            (grid_t >= unique_t[0])
            & (grid_t <= unique_t[-1])
            & (exact | (gap <= max_gap_s))
        )

    source_coverage = coverage_at(source_grid_t)
    covered = coverage_at(target_t)
    regular = np.zeros((values.shape[1], n_source), dtype=np.float64)
    for ch in range(values.shape[1]):
        ok = np.isfinite(unique_v[:, ch])
        if ok.sum() >= 2:
            regular[ch] = np.interp(source_grid_t, unique_t[ok], unique_v[ok, ch])
    regular[:, ~source_coverage] = 0.0

    src_rate, dst_rate = int(round(source_fs)), int(round(target_fs))
    if src_rate <= 0 or dst_rate <= 0:
        return aligned.T, np.zeros_like(covered)
    g = int(np.gcd(src_rate, dst_rate))
    converted = signal.resample_poly(regular, dst_rate // g, src_rate // g, axis=-1)
    n_copy = min(n_target, converted.shape[-1])
    aligned[:, :n_copy] = converted[:, :n_copy]
    aligned[:, ~covered] = 0.0
    return aligned.T, covered


def window_starts(duration_s, window_s, stride_s):
    """Common time anchors for every modality in one EEG video segment."""
    if duration_s + 1e-9 < window_s:
        return np.empty(0, dtype=np.float64)
    n = int(np.floor((duration_s - window_s + 1e-9) / stride_s)) + 1
    return np.arange(n, dtype=np.float64) * stride_s


def windows_at_starts(raw, filt, mod, starts_s, w, coverage=None):
    """Cut windows on shared EEG-anchored start times after timestamp resampling."""
    wl = int(round(w * FS[mod]))
    xs, qs = [], []
    for start_s in starts_s:
        s = int(round(float(start_s) * FS[mod]))
        e = s + wl
        if e > filt.shape[-1]:
            raise ValueError(
                f"aligned {mod} signal too short for shared window start {start_s:g}s"
            )
        xs.append(filt[:, s:e])
        q = sqi_window(mod, raw[:, s:e])
        if coverage is not None and float(np.mean(coverage[s:e])) < 0.98:
            q = 0.0
        qs.append(q)
    return xs, qs


# ------------------------------------------------------------------ data loading
def eeg_columns(names):
    """-> (source columns, model slots). Each preferred channel always lands in the same slot
    (its index in EEG_PREF), so recordings with fewer channels can be zero-padded to 7.
    """
    up = [n.strip().upper() for n in names]
    pairs = [(up.index(n), s) for s, n in enumerate(EEG_PREF) if n in up]
    if len(pairs) >= 3:
        return [c for c, _ in pairs], [s for _, s in pairs]
    k = min(len(EEG_PREF), len(names))  # fallback: first columns, in order
    return list(range(k)), list(range(k))


def load_subject(conn, inv, pid, args, stats):
    """-> list of dicts (one per video segment) with windows for each modality, or []."""
    e = inv["eeg"][pid]
    segs = viz.q(
        conn,
        "SELECT emotion, start_sample, end_sample, seq FROM eeg_video_segments WHERE "
        "file_id = %s AND segment_type = 'video' AND emotion IS NOT NULL ORDER BY seq",
        (e["file_id"],),
    )
    if not segs:
        stats["no_segments"].append(pid)
        return []
    cols, slots = eeg_columns(e["names"])
    src = stats["src_fs"]  # sample rates as found in the database
    src["eeg"] = e["fs"]  # eeg_downsample_files.fs
    if pid in inv["ecg"]:
        src["ecg"] = inv["ecg"][pid]["fs"]  # ecg_experiment_files.fs
    out = []
    for emotion, s0, s1, seq in segs:
        item = {"emotion": emotion, "seq": int(seq), "mods": {}, "slots": slots}
        eeg_idx, eeg = viz.fetch_eeg(
            conn, e["file_id"], s0, s1, e["nch"], return_indices=True
        )
        duration_s = (float(s1) - float(s0)) / float(e["fs"])
        starts_s = window_starts(duration_s, args.window_s, args.stride_s)
        if eeg is None or not len(starts_s):
            continue
        # Make an explicit time axis from the database sample indices, anchored to the video's
        # EEG start. This also detects missing sample-index rows instead of silently shifting them.
        eeg_t = (np.asarray(eeg_idx, dtype=np.float64) - float(s0)) / float(e["fs"])
        eeg_grid, eeg_coverage = resample_timestamped(
            eeg_t, eeg[:, cols], duration_s, FS["eeg"], float(e["fs"])
        )
        raw, filt = prep("eeg", eeg_grid, FS["eeg"])
        item["mods"]["eeg"] = windows_at_starts(
            raw, filt, "eeg", starts_s, args.window_s, eeg_coverage
        )
        # The EEG video start is the common anchor. ECG/PPG rows are interpolated by their actual
        # database timestamps onto this exact grid before filtering and window extraction.
        t_a = e["ts"] + timedelta(seconds=float(s0) / float(e["fs"]))
        t_b = e["ts"] + timedelta(seconds=float(s1) / float(e["fs"]))
        if "ppg" in args.modalities and pid in inv["e4"]:
            t, v = viz.fetch_window(conn, "e4_bvp", ["bvp"], pid, t_a, t_b)
            fs = (
                timestamp_rate(t) if t is not None else float("nan")
            )  # diagnostic source rate
            if (
                t is not None
                and v is not None
                and np.isfinite(fs)
                and len(np.unique(t)) >= 3
            ):
                src["ppg"] = round(float(fs))
                aligned, coverage = resample_timestamped(
                    t, v, duration_s, FS["ppg"], fs
                )
                r, f = prep("ppg", aligned, FS["ppg"])
                item["mods"]["ppg"] = windows_at_starts(
                    r, f, "ppg", starts_s, args.window_s, coverage
                )
        if "ecg" in args.modalities and pid in inv["ecg"]:
            t, v = viz.fetch_window(conn, "ecg_experiment", ["ecg"], pid, t_a, t_b)
            fs = float(inv["ecg"][pid]["fs"])
            if (
                t is not None
                and v is not None
                and np.isfinite(fs)
                and len(np.unique(t)) >= 3
            ):
                src["ecg"] = round(fs)
                aligned, coverage = resample_timestamped(
                    t, v, duration_s, FS["ecg"], fs
                )
                r, f = prep("ecg", aligned, FS["ecg"])
                item["mods"]["ecg"] = windows_at_starts(
                    r, f, "ecg", starts_s, args.window_s, coverage
                )
        out.append(item)
    return out


def process_subject(conn, inv, pid, args):
    """Everything for one participant: query, filter, window, SQI, per-subject scaling.
    Returns a plain dict of numpy arrays (cheap to pickle back from a worker process).
    """
    n_eeg = 7
    stats = {"no_segments": [], "src_fs": {}}
    items = load_subject(conn, inv, pid, args, stats)
    sub = {m: [] for m in MODS}
    sub_q = {m: [] for m in MODS}
    rows = []  # (emotion, seq)
    for it in items:
        n = len(it["mods"]["eeg"][0])
        for j in range(n):
            rows.append((it["emotion"], it["seq"]))
            for m in MODS:
                if m in it["mods"] and j < len(it["mods"][m][0]):
                    sub[m].append(it["mods"][m][0][j])
                    sub_q[m].append(it["mods"][m][1][j])
                else:
                    sub[m].append(None)
                    sub_q[m].append(0.0)
    if not rows:
        return dict(pid=pid, empty=True, stats=stats)
    X, Q = {}, {}
    for m in MODS:
        have = [x for x in sub[m] if x is not None]
        shape = (n_eeg if m == "eeg" else 1, int(args.window_s * FS[m]))
        if have:  # per-subject, per-channel robust scaling
            allx = np.concatenate(have, axis=-1)
            med = np.median(allx, axis=-1, keepdims=True)
            iqr = np.subtract(*np.percentile(allx, [75, 25], axis=-1))[:, None] + 1e-9
            shape = have[0].shape
            arr = np.stack(
                [
                    ((x - med) / iqr) if x is not None else np.zeros(shape)
                    for x in sub[m]
                ]
            )
        else:
            arr = np.zeros((len(rows),) + shape)
        arr = np.clip(arr, -20, 20).astype(np.float32)
        if (
            m == "eeg" and arr.shape[1] != n_eeg
        ):  # missing channels -> zeros in their slot
            full = np.zeros((arr.shape[0], n_eeg, arr.shape[2]), np.float32)
            full[:, items[0]["slots"]] = arr
            arr = full
        X[m] = arr
        Q[m] = np.array(sub_q[m], np.float32)
    return dict(
        pid=pid,
        y=[r[0] for r in rows],
        seg=[r[1] for r in rows],
        X=X,
        Q=Q,
        stats=stats,
    )


# One database connection per worker process, opened once in the initializer.
_W = {}


def _worker_init(inv, args):
    _W["conn"] = viz.connect()
    _W["inv"] = inv
    _W["args"] = args


def _worker_run(pid):
    try:
        return process_subject(_W["conn"], _W["inv"], pid, _W["args"])
    except Exception as exc:  # report it, keep the other participants going
        return dict(
            pid=pid, error=f"{type(exc).__name__}: {exc}", tb=traceback.format_exc()
        )


def _results(conn, inv, pids, args):
    """Yield one result dict per participant, in order. Serial when --workers 1."""
    if args.workers <= 1:
        for pid in pids:
            yield process_subject(conn, inv, pid, args)
        return
    # keep every worker to one BLAS/OpenMP thread: the parallelism is across participants
    keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    old = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ[k] = "1"
    ctx = mp.get_context("spawn")  # works the same on Windows and Linux
    pool = ctx.Pool(
        min(args.workers, len(pids)), initializer=_worker_init, initargs=(inv, args)
    )
    for k, v in old.items():  # workers have started with the setting; restore ours
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield from pool.imap(_worker_run, pids, chunksize=1)  # ordered -> deterministic
        pool.close()
    except BaseException:
        pool.terminate()
        raise
    finally:
        pool.join()


def build_dataset(conn, args):
    inv = viz.inventory(conn)
    pids = sorted(inv["eeg"])
    if args.max_participants:
        pids = pids[: args.max_participants]
    stats = {"no_segments": [], "failed": []}
    src_fs = {m: [] for m in MODS}
    X = {m: [] for m in MODS}
    Q = {m: [] for m in MODS}
    Y, P, SEG = [], [], []
    t0 = time.time()
    print(f"{len(pids)} participants, {max(1, args.workers)} worker process(es)")
    for k, r in enumerate(_results(conn, inv, pids, args), 1):
        pid = r["pid"]
        stats["no_segments"] += r.get("stats", {}).get("no_segments", [])
        for m, fs in r.get("stats", {}).get("src_fs", {}).items():
            src_fs[m].append(fs)
        if "error" in r:
            stats["failed"].append(pid)
            print(f"  [{k}/{len(pids)}] {pid}: FAILED {r['error']}\n{r['tb']}")
            continue
        if r.get("empty"):
            print(f"  [{k}/{len(pids)}] {pid}: nothing usable")
            continue
        for m in MODS:
            X[m].append(r["X"][m])
            Q[m].append(r["Q"][m])
        Y += r["y"]
        P += [pid] * len(r["y"])
        SEG += r["seg"]
        mq = {m: f"{np.mean(r['Q'][m] > 0):.0%}" for m in MODS}
        print(
            f"  [{k}/{len(pids)}] {pid}: {len(r['y'])} windows, with data eeg/ecg/ppg = "
            f"{mq['eeg']}/{mq['ecg']}/{mq['ppg']}   ({time.time() - t0:.0f} s)"
        )
    if not Y:
        sys.exit(
            "no windows built: check eeg_video_segments (run build_eeg_segments.py) and the arguments"
        )
    data = dict(
        y=np.array(Y),
        pid=np.array(P),
        seg=np.array(SEG),
        alignment_version=np.asarray(ALIGNMENT_VERSION),
    )
    for m in MODS:
        data[f"x_{m}"] = np.concatenate(X[m])
        data[f"q_{m}"] = np.concatenate(Q[m])
    for m in MODS:
        if src_fs[m] and min(src_fs[m]) != max(src_fs[m]):
            print(
                f"note: {m} source rate differs between participants: {sorted(set(src_fs[m]))}"
            )
    # rates actually found in the database (falls back to the documented ones if a sensor never loaded)
    data["src_fs"] = np.array(
        [float(np.median(src_fs[m])) if src_fs[m] else SRC_FS[m] for m in MODS]
    )
    print(
        "source sample rates from the database (Hz): "
        + ", ".join(f"{m} {v:g}" for m, v in zip(MODS, data["src_fs"]))
    )
    if stats["failed"]:
        print(
            f"FAILED for {len(stats['failed'])} participants (excluded): {', '.join(stats['failed'])}"
        )
    if stats["no_segments"]:
        print(
            f"no video segments for {len(stats['no_segments'])} participants: {', '.join(stats['no_segments'])}"
        )
    return data


# ------------------------------------------------------------------ model and accelerator memory estimate
ACC_LANES = 8
ACC_MAX_MACRO = 8192
ACC_MIN_MACRO = 128


def accelerator_memory_estimate(mods, n_eeg, window_s, width, emb, n_classes):
    """Mirror acc_convert.py's dense memory layout for the unchanged accelerator RTL.

    Reports both used image bytes and allocated SRAM bytes (macro bank depth includes padding).
    This is a shape estimate, not a synthesis/P&R area or power result.
    """
    channels = [max(4, int(round(c * width))) for c in (16, 32, 48, 64)]
    fs = {"eeg": 125, "ecg": 128, "ppg": 64}
    need = {k: 0 for k in ("W", "P", "LUT", "PLUT", "IN", "A", "B")}
    need["PLUT"] = 256
    need["LUT"] = len(mods) * 4 * 256
    for mod in mods:
        cin = n_eeg if mod == "eeg" else 1
        lin = int(window_s * fs[mod])
        need["IN"] += cin * lin
        a_need = b_need = 0
        in_ch = cin
        length = lin
        for blk, (cout, k) in enumerate(zip(channels, (7, 5, 5, 3))):
            lout = (length + 2 * (k // 2) - k) // 2 + 1
            groups = math.ceil(cout / ACC_LANES)
            need["W"] += groups * in_ch * k
            need["P"] += groups * ACC_LANES
            out_size = cout * lout
            if blk in (0, 2):
                a_need = max(a_need, out_size)
            else:
                b_need = max(b_need, out_size)
            in_ch, length = cout, lout
        # Global mean/max pool is written into A; projection reads 2*C4 and writes emb to A.
        a_need = max(a_need, 2 * channels[-1])
        groups = math.ceil(emb / ACC_LANES)
        need["W"] += groups * (2 * channels[-1])
        need["P"] += groups * ACC_LANES
        b_need = max(b_need, emb)
        need["A"] = max(need["A"], a_need)
        need["B"] = max(need["B"], b_need)

    # One classifier head is shared after sensor fusion; it is not repeated per modality.
    groups = math.ceil(n_classes / ACC_LANES)
    need["W"] += groups * emb
    need["P"] += groups * ACC_LANES

    bits = {"W": 64, "P": 64, "LUT": 8, "PLUT": 16, "IN": 8, "A": 8, "B": 8}
    bank_map = {}
    used_bytes = allocated_bytes = 0
    for name, words in need.items():
        nb = max(1, math.ceil(words / ACC_MAX_MACRO))
        depth = math.ceil(words / nb)
        depth = (
            ACC_MIN_MACRO if depth <= ACC_MIN_MACRO else math.ceil(depth / 256) * 256
        )
        depth = min(depth, ACC_MAX_MACRO)
        b_used = math.ceil(words * bits[name] / 8)
        b_alloc = nb * depth * bits[name] // 8
        used_bytes += b_used
        allocated_bytes += b_alloc
        bank_map[name] = dict(
            words=words,
            bits=bits[name],
            banks=nb,
            depth=depth,
            used_bytes=b_used,
            allocated_bytes=b_alloc,
        )
    return dict(
        source="acc_convert.py dense int8 network layout; mirrors frozen generated-memory scheme",
        width=float(width),
        embedding=int(emb),
        channels=channels,
        used_bytes=int(used_bytes),
        allocated_sram_bytes=int(allocated_bytes),
        allocated_sram_kib=round(allocated_bytes / 1024, 3),
        memories=bank_map,
        note="Includes W/P/LUT/PLUT and input/activation SRAM; excludes SRAM compiler overhead and peripheral/register logic.",
    )


def make_model(torch, n_eeg, emb, mods, width=1.0, drop=0.3, sdrop=0.0):
    """width scales the conv channels (16/32/48/64 x width); drop = dropout before the classifier;
    sdrop = channel dropout between conv blocks. Defaults give the original ~85 k parameter network
    (state_dict keys are the same for every width / dropout setting)."""
    nn = torch.nn
    ch = [max(4, int(round(c * width))) for c in (16, 32, 48, 64)]

    class Encoder(nn.Module):
        def __init__(s, cin):
            super().__init__()

            def blk(a, b, k, st):
                return nn.Sequential(
                    nn.Conv1d(a, b, k, st, k // 2, bias=False),
                    nn.BatchNorm1d(b),
                    nn.GELU(),
                    nn.Dropout1d(sdrop) if sdrop > 0 else nn.Identity(),
                )

            s.net = nn.Sequential(
                blk(cin, ch[0], 7, 2),
                blk(ch[0], ch[1], 5, 2),
                blk(ch[1], ch[2], 5, 2),
                blk(ch[2], ch[3], 3, 2),
            )
            s.proj = nn.Linear(2 * ch[3], emb)

        def forward(s, x):
            h = s.net(x)
            return s.proj(torch.cat([h.mean(-1), h.amax(-1)], 1))

    class Fusion(nn.Module):
        """Late fusion of per-sensor embeddings, weighted by the quality index.
        A sensor with quality 0 (missing / flat) gets weight 0; the weights sum to 1."""

        def __init__(s):
            super().__init__()
            s.mods = list(mods)
            s.enc = nn.ModuleDict(
                {m: Encoder(n_eeg if m == "eeg" else 1) for m in mods}
            )
            s.log_gamma = nn.Parameter(
                torch.zeros(())
            )  # learned sharpness of the weighting
            s.drop = nn.Dropout(drop)
            s.head = nn.Linear(emb, N_CLASSES[0])

        def forward(s, xs, qs):
            w = (
                torch.stack([qs[m] for m in s.mods], 1).clamp_min(0)
                ** s.log_gamma.exp()
            )
            w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
            z = sum(w[:, i : i + 1] * s.enc[m](xs[m]) for i, m in enumerate(s.mods))
            return s.head(s.drop(z)), w

    return Fusion()


N_CLASSES = [6]


# ------------------------------------------------------------------ training
def macro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def video_level(pids, segs, y, probs):
    """Average the window probabilities of each (participant, video) and take the argmax.
    -> (accuracy, predictions per video, true label per video). Every video has one label.
    """
    keys = np.array([f"{a}|{b}" for a, b in zip(pids, segs)])
    uk, inv = np.unique(keys, return_inverse=True)
    pv = np.zeros((len(uk), probs.shape[1]))
    np.add.at(pv, inv, probs)
    yv = np.zeros(len(uk), int)
    yv[inv] = y  # all windows of a video share one label
    pred = pv.argmax(1)
    return float((pred == yv).mean()), pred, yv


def video_balanced_sample_weights(y, pids, segs, train_idx, n_classes):
    """Give each training video equal weight within its class, independent of window count.

    The class totals are equalized as well. This better matches video-level evaluation when
    videos yield different numbers of overlapping windows. Non-training rows receive weight 0.
    """
    train_idx = np.asarray(train_idx, dtype=int)
    weights = np.zeros(len(y), dtype=np.float32)
    if not len(train_idx):
        return weights
    keys = np.asarray([f"{pids[i]}|{segs[i]}" for i in train_idx])
    _, inv = np.unique(keys, return_inverse=True)
    n_videos = int(inv.max()) + 1
    first = np.full(n_videos, len(train_idx), dtype=int)
    np.minimum.at(first, inv, np.arange(len(train_idx)))
    y_train = np.asarray(y)[train_idx]
    video_labels = y_train[first]
    if np.any(y_train != video_labels[inv]):
        raise ValueError("Windows grouped into one video have inconsistent labels")
    if np.any((video_labels < 0) | (video_labels >= n_classes)):
        raise ValueError("Training split contains an invalid class label")
    per_video_counts = np.bincount(inv, minlength=n_videos)
    videos_per_class = np.bincount(video_labels, minlength=n_classes)
    per_window = 1.0 / (per_video_counts[inv] * videos_per_class[video_labels[inv]])
    per_window *= len(train_idx) / per_window.sum()  # mean training-window weight = 1
    weights[train_idx] = per_window.astype(np.float32)
    return weights


def video_prediction_records(pids, segs, y, probs, labels):
    """Build JSON-safe, per-video predictions using the same grouping as video_level()."""
    keys = np.array([f"{a}|{b}" for a, b in zip(pids, segs)])
    uk, inv = np.unique(keys, return_inverse=True)
    sums = np.zeros((len(uk), probs.shape[1]), dtype=float)
    np.add.at(sums, inv, probs)
    counts = np.bincount(inv, minlength=len(uk))
    mean_probs = sums / counts[:, None]
    true = np.zeros(len(uk), dtype=int)
    true[inv] = y  # all windows of a video share one label
    first = np.full(len(uk), len(keys), dtype=int)
    np.minimum.at(first, inv, np.arange(len(keys)))
    pred = mean_probs.argmax(axis=1)
    records = []
    for i, ix in enumerate(first):
        records.append(
            dict(
                participant_id=str(pids[ix]),
                video_id=str(segs[ix]),
                n_windows=int(counts[i]),
                true_label_id=int(true[i]),
                true_label=str(labels[true[i]]),
                predicted_label_id=int(pred[i]),
                predicted_label=str(labels[pred[i]]),
                mean_probabilities={
                    str(label): float(mean_probs[i, c])
                    for c, label in enumerate(labels)
                },
            )
        )
    return records


def _strip_argv(argv, with_value=(), flags=()):
    """Remove options (and their values) from an argv list, so a run can be repeated with others."""
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        key = a.split("=", 1)[0]
        if key in flags:
            continue
        if key in with_value:
            skip = "=" not in a
            continue
        out.append(a)
    return out


def _mean_std(vals):
    v = np.array(vals, float)
    return float(v.mean()), float(v.std())


def run_cv(args, argv, cache, out, conn):
    """Train every fold (subject-independent), then report mean +- std over the folds."""
    if args.all:
        sys.exit("--cv and --all do not go together")
    base = _strip_argv(
        argv,
        ("--fold", "--out", "--cache", "--tune", "--tune-folds"),
        ("--cv", "--rebuild"),
    )
    runs = []
    for f in range(args.folds):
        extra = ["--rebuild"] if (f == 0 and args.rebuild) else []
        sub = (
            base
            + ["--fold", str(f), "--out", str(out / f"fold{f}"), "--cache", str(cache)]
            + extra
        )
        print(f"\n{'=' * 30} fold {f + 1}/{args.folds} {'=' * 30}")
        main(conn, sub)
        runs.append(json.loads((out / f"fold{f}" / "metrics.json").read_text()))
    summ = {"folds": args.folds, "per_fold": []}
    for r in runs:
        summ["per_fold"].append(
            dict(fold=r["fold"], n_val_participants=r["n_val_participants"], **r["val"])
        )
    for k in ("accuracy", "macro_f1", "video_accuracy"):
        vals = [r["val"][k] for r in runs if k in r["val"]]
        if vals:
            summ[k] = dict(zip(("mean", "std"), _mean_std(vals)))
    scen = {}
    for name in runs[0]["scenarios"]:
        a = [r["scenarios"][name]["accuracy"] for r in runs]
        e = [r["scenarios"][name]["equal_weights"]["accuracy"] for r in runs]
        scen[name] = dict(
            quality_weighted=dict(zip(("mean", "std"), _mean_std(a))),
            equal_weights=dict(zip(("mean", "std"), _mean_std(e))),
        )
    summ["scenarios_accuracy"] = scen
    (out / "cv_metrics.json").write_text(json.dumps(summ, indent=2))
    print(
        f"\n{'=' * 24} {args.folds}-fold cross-validation (mean +- std over folds) {'=' * 24}"
    )
    for k, lab in (
        ("accuracy", "window accuracy"),
        ("macro_f1", "window macro-F1"),
        ("video_accuracy", "video-level accuracy"),
    ):
        if k in summ:
            print(
                f"  {lab:<22} {summ[k]['mean']:.3f} +- {summ[k]['std']:.3f}   (chance {runs[0]['chance']:.2f})"
            )
    print(f"  {'condition':<24} {'quality-weighted':>18}   {'equal weights':>18}")
    for name, v in scen.items():
        q, e = v["quality_weighted"], v["equal_weights"]
        print(
            f"  {name:<24} {q['mean']:8.3f} +- {q['std']:.3f}   {e['mean']:8.3f} +- {e['std']:.3f}"
        )
    print(f"wrote {out}/cv_metrics.json and {out}/fold*/ (one model per fold)")


TUNE_SPACE = {
    "--lr": [5e-4, 1e-3, 2e-3, 3e-3, 5e-3],
    "--wd": [1e-2, 5e-2, 1e-1, 2e-1],
    "--width": [1.0, 1.5, 2.0, 2.25],
    "--drop": [0.3, 0.5, 0.6],
    "--sdrop": [0.0, 0.1, 0.15],
    "--smooth": [0.0, 0.02, 0.05, 0.1, 0.2],
    "--mod-dropout": [0.15, 0.25, 0.4, 0.5],
    "--shift": [0.0, 0.1, 0.2, 0.25],
    "--ch-drop": [0.0, 0.05, 0.1, 0.2],
    "--batch": [128, 256, 512, 1024, 2048],
    "--emb": [32, 64, 96, 128],
}


def run_tune(args, argv, cache, out, conn):
    """Random search scored on the selected metric for INNER participants only.
    Outer validation metrics are recorded for information and do not rank configurations.
    """
    if args.all:
        sys.exit("--tune and --all do not go together")
    base = _strip_argv(
        argv,
        ("--fold", "--out", "--cache", "--tune", "--tune-folds"),
        ("--cv", "--rebuild"),
    )
    rng = np.random.default_rng(args.seed)
    trials = [
        {}
    ]  # trial 0 = the settings given on the command line / defaults, as a baseline
    while len(trials) < args.tune + 1:
        trials.append({k: v[rng.integers(len(v))] for k, v in TUNE_SPACE.items()})
    nf = max(1, min(args.tune_folds, args.folds))
    res = []
    for i, tr_cfg in enumerate(trials):
        over = [x for k, v in tr_cfg.items() for x in (k, str(v))]
        sc, f1_sc, vf1_sc, vacc = [], [], [], []
        for f in range(nf):
            extra = ["--rebuild"] if (i == 0 and f == 0 and args.rebuild) else []
            sub = (
                base
                + over
                + [
                    "--fold",
                    str(f),
                    "--out",
                    str(out / f"t{i}_f{f}"),
                    "--cache",
                    str(cache),
                ]
                + extra
            )
            print(
                f"\n{'=' * 20} trial {i}/{args.tune}  fold {f}  {tr_cfg or '(baseline)'} {'=' * 20}"
            )
            main(conn, sub)
            m = json.loads((out / f"t{i}_f{f}" / "metrics.json").read_text())
            sel = m.get("selection", {})
            if sel.get("on") != "inner":
                print(
                    "  warning: no inner validation (too few participants?) -> score is not clean"
                )
            score_key = f"best_{args.selection_metric}"
            sc.append(sel.get(score_key) or 0.0)
            f1_sc.append(sel.get("best_macro_f1") or 0.0)
            vf1_sc.append(sel.get("best_video_macro_f1") or 0.0)
            vacc.append(m["val"].get("video_accuracy", m["val"]["accuracy"]))
        res.append(
            dict(
                trial=i,
                config=tr_cfg,
                selection_metric=args.selection_metric,
                inner_score=float(np.mean(sc)),
                inner_macro_f1=float(np.mean(f1_sc)),
                inner_video_macro_f1=float(np.mean(vf1_sc)),
                val_video_accuracy=float(np.mean(vacc)),
            )
        )
    res.sort(key=lambda r: -r["inner_score"])
    (out / "tune_results.json").write_text(json.dumps(res, indent=2))
    print(
        f"\n{'=' * 20} tuning result (ranked by INNER {args.selection_metric}; outer-fold video accuracy shown for information) {'=' * 20}"
    )
    for r in res:
        print(
            f"  trial {r['trial']:>2}  inner {r['selection_metric']} {r['inner_score']:.3f}   inner video-F1 {r['inner_video_macro_f1']:.3f}   window-F1 {r['inner_macro_f1']:.3f}   outer video acc (info) {r['val_video_accuracy']:.3f}   {r['config'] or '(baseline)'}"
        )
    best = res[0]["config"]
    print("\nbest settings -> run the full cross-validation with:")
    print(
        "  uv run train_model.py --cv --folds "
        + str(args.folds)
        + " "
        + " ".join(f"{k} {v}" for k, v in best.items())
    )


def main(conn=None, argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    ap.add_argument("--out", default="model")
    ap.add_argument(
        "--modalities", default="eeg,ecg,ppg", help="comma list from eeg,ecg,ppg"
    )
    ap.add_argument(
        "--task",
        choices=["emotion", "valence", "binary"],
        default="emotion",
        help="emotion=6 classes; valence=negative/neutral/positive; binary=positive vs negative (neutral windows excluded)",
    )
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument(
        "--all", action="store_true", help="train on every participant (no validation)"
    )
    ap.add_argument(
        "--fixed-epochs",
        action="store_true",
        help="fit all outer-training participants for exactly --epochs, without selecting on the held-out test participants",
    )
    ap.add_argument("--window-s", type=float, default=10)
    ap.add_argument("--stride-s", type=float, default=5)
    ap.add_argument("--max-participants", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--mod-dropout", type=float, default=0.25)
    ap.add_argument(
        "--wd", type=float, default=1e-2, help="AdamW weight decay (try 5e-2)"
    )
    ap.add_argument("--smooth", type=float, default=0.1, help="label smoothing")
    ap.add_argument(
        "--video-balanced-loss",
        action="store_true",
        help="equalize training loss per video within each class (rather than letting videos with more windows dominate)",
    )
    ap.add_argument(
        "--width",
        type=float,
        default=1.0,
        help="conv channel multiplier (1.0 = original ~85 k parameters; 1.5 ~ 2.2x, 2.0 ~ 4x)",
    )
    ap.add_argument(
        "--drop", type=float, default=0.3, help="dropout before the classifier"
    )
    ap.add_argument(
        "--sdrop", type=float, default=0.0, help="channel dropout between conv blocks"
    )
    ap.add_argument(
        "--shift",
        type=float,
        default=0.1,
        help="augmentation: random circular time shift, up to this fraction of the window",
    )
    ap.add_argument(
        "--ch-drop",
        type=float,
        default=0.1,
        help="augmentation: probability of zeroing each EEG channel in a training window",
    )
    ap.add_argument(
        "--inner-val",
        type=float,
        default=0.15,
        help="share of the TRAINING participants held out to pick the best epoch",
    )
    ap.add_argument(
        "--selection-metric",
        choices=[
            "window_accuracy",
            "window_macro_f1",
            "video_accuracy",
            "video_macro_f1",
        ],
        default="window_macro_f1",
        help="inner-participant metric for early stopping and --tune ranking; video metrics average each video's windows",
    )
    ap.add_argument(
        "--select-on-val",
        action="store_true",
        help="pick the best epoch on the validation participants (optimistic; old behaviour)",
    )
    ap.add_argument(
        "--cv", action="store_true", help="run all --folds folds, report mean +- std"
    )
    ap.add_argument(
        "--tune",
        type=int,
        default=0,
        metavar="N",
        help="random search over N hyper-parameter sets (+ the baseline)",
    )
    ap.add_argument(
        "--tune-folds", type=int, default=2, help="folds used per tuning trial"
    )
    ap.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 4))
    ap.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 2),
        help="processes for building the dataset from the database (1 = serial). "
        "Each opens its own DB connection; MariaDB runs on the same CPU, so leave a core or two free.",
    )
    ap.add_argument(
        "--seed", type=int, default=1, help="weight init / batch order / augmentation"
    )
    ap.add_argument(
        "--split-seed",
        type=int,
        default=1,
        help="seed of the subject split; keep it the same for every fold of one cross-validation",
    )
    ap.add_argument(
        "--device",
        default="auto",
        help="auto (GPU if PyTorch sees one, else CPU) | cpu | cuda | cuda:1",
    )
    ap.add_argument(
        "--gpus",
        type=int,
        default=1,
        help="number of CUDA GPUs to train on (e.g. --gpus 2 for two RTX 3060s). "
        "Uses cuda:0..N-1 with DataParallel; each batch is split across the cards, "
        "so consider doubling --batch.",
    )
    ap.add_argument(
        "--quick",
        action="store_true",
        help="laptop smoke test: first 12 participants, 6 epochs, output in model_quick/",
    )
    ap.add_argument(
        "--cache",
        default=None,
        help="windowed-data cache (default: <out>/cache_timestamp_grid_v2_<window>_<stride>[_n<max-participants>].npz). "
        "Always holds all three sensors, so every --modalities choice can use the same file; "
        "copy it to a machine without database access and pass it here.",
    )
    ap.add_argument("--rebuild", action="store_true", help="ignore the cache")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.gpus < 1:
        sys.exit("--gpus must be at least 1")
    if args.folds < 2 or not 0 <= args.fold < args.folds:
        sys.exit("--folds must be >= 2 and 0 <= --fold < --folds")
    if args.quick:
        args.max_participants = args.max_participants or 12
        args.epochs, args.patience = min(args.epochs, 6), 3
        if args.out == "model":
            args.out = "model_quick"
    args.modalities = [m for m in args.modalities.lower().split(",") if m in MODS]
    if "eeg" not in args.modalities:
        sys.exit(
            "EEG is required: it is the only sensor with video labels aligned by sample index"
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_n{args.max_participants}" if args.max_participants else ""
    cache = (
        Path(args.cache)
        if args.cache
        else out
        / f"cache_{ALIGNMENT_VERSION}_{args.window_s:g}s_{args.stride_s:g}s{tag}.npz"
    )

    if args.cv or args.tune:
        if args.dry_run:
            sys.exit("--dry-run does not combine with --cv / --tune")
        if args.tune:
            return run_tune(args, argv, cache, out, conn)
        return run_cv(args, argv, cache, out, conn)

    if cache.exists() and not args.rebuild:
        print(f"loading cached windows from {cache}")
        data = dict(np.load(cache, allow_pickle=False))
        cached_alignment = data.get("alignment_version")
        cached_alignment = (
            str(cached_alignment.item()) if cached_alignment is not None else ""
        )
        if cached_alignment != ALIGNMENT_VERSION:
            sys.exit(
                f"stale cache alignment in {cache}: found {cached_alignment or 'unversioned'}; "
                f"expected {ALIGNMENT_VERSION}. Rebuild this cache or use the new run_all.sh cache-only stage."
            )
    else:
        if viz is None:
            sys.exit(
                f"{cache} does not exist and reading the database needs visualize_data.py, "
                "python-dotenv and pymysql. On a machine without the database, copy the cache file "
                "from the machine that has it and pass --cache <file>."
            )
        conn = conn or viz.connect()
        print("reading windows from the database ...")
        # always build all three sensors: the choice of --modalities is made at training time
        build_args = argparse.Namespace(**{**vars(args), "modalities": list(MODS)})
        data = build_dataset(conn, build_args)
        np.savez_compressed(cache, **data)
        print(f"cached to {cache}")

    labels, keep, y = encode_task_labels(data["y"], args.task)
    if args.task == "binary":
        # Binary positive-vs-negative means neutral observations are not part of the task.
        # Keep every window-aligned array in lockstep; src_fs is dataset metadata, not row data.
        for key in (
            "y",
            "pid",
            "seg",
            *(f"x_{m}" for m in MODS),
            *(f"q_{m}" for m in MODS),
        ):
            data[key] = data[key][keep]
        print(f"binary valence: excluded {int((~keep).sum())} neutral windows")
    pids = data["pid"]
    N_CLASSES[0] = len(labels)
    uniq = sorted(set(pids))
    print(
        f"\n{len(y)} windows from {len(uniq)} participants; classes: "
        + ", ".join(f"{l} {int((y == i).sum())}" for i, l in enumerate(labels))
    )
    for m in MODS:
        print(
            f"  {m.upper()}: windows with usable signal {np.mean(data['q_' + m] > 0):.0%}, "
            f"median SQI {np.median(data['q_' + m][data['q_' + m] > 0]) if (data['q_' + m] > 0).any() else float('nan'):.2f}"
        )
    if args.dry_run:
        return

    import torch
    import torch.nn.functional as Fn

    want = (
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if args.gpus > 1:
        want = "cuda"
    if want.startswith("cuda") and not torch.cuda.is_available():
        sys.exit(
            "--device cuda was requested but PyTorch sees no GPU (CPU-only wheel, or no driver?)"
        )
    if args.gpus > 1 and torch.cuda.device_count() < args.gpus:
        sys.exit(
            f"--gpus {args.gpus} requested but PyTorch sees only {torch.cuda.device_count()} GPU(s)"
        )
    dev = torch.device(want if args.gpus <= 1 else "cuda:0")
    print(
        f"torch {torch.__version__}, device {dev}"
        + (
            f" ({torch.cuda.get_device_name(dev)})"
            if dev.type == "cuda"
            else f", {args.threads} threads"
        )
        + (f", DataParallel on {args.gpus} GPUs" if args.gpus > 1 else "")
    )
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(args.seed)

    perm = np.random.default_rng(args.split_seed).permutation(
        uniq
    )  # subject-independent split
    if args.all:
        val_p = set()
    else:
        val_p = set(perm[args.fold :: args.folds])
    tr = np.array([p not in val_p for p in pids])
    va = ~tr
    # inner validation: a few TRAINING participants are held out to choose the best epoch (and, with
    # --tune, the hyper-parameters), so the validation participants stay untouched until the report
    es_idx = np.array([], int)
    sel_on = "none"
    if args.fixed_epochs and args.all:
        sys.exit(
            "--fixed-epochs requires a held-out fold; do not combine it with --all"
        )
    if args.fixed_epochs and args.select_on_val:
        sys.exit("--fixed-epochs cannot be combined with --select-on-val")
    if not args.all:
        sel_on = "fixed_epochs" if args.fixed_epochs else "val"
        if not args.fixed_epochs and not args.select_on_val and args.inner_val > 0:
            tr_p = sorted(set(pids[tr]))
            k = max(1, int(round(args.inner_val * len(tr_p))))
            if len(tr_p) - k >= 2:
                es_p = set(
                    np.random.default_rng(
                        args.split_seed + 1000 + args.fold
                    ).permutation(tr_p)[:k]
                )
                es_mask = np.array([p in es_p for p in pids]) & tr
                es_idx = np.flatnonzero(es_mask)
                tr = tr & ~es_mask
                sel_on = "inner"
    eval_label = "held-out test" if args.fixed_epochs else "validation"
    print(
        f"train {tr.sum()} windows / {len(set(pids[tr]))} participants; "
        f"{eval_label} {va.sum()} windows / {len(val_p)} participants (never seen in training)"
        + (
            f"; inner validation {len(es_idx)} windows / {len(set(pids[es_idx]))} participants "
            "(early stopping)"
            if len(es_idx)
            else (
                "; training all outer-training participants for fixed --epochs; outer test is untouched"
                if sel_on == "fixed_epochs"
                else (
                    "; early stopping on the validation participants (optimistic)"
                    if sel_on == "val"
                    else ""
                )
            )
        )
    )

    mods = args.modalities
    # the whole windowed dataset (~1 GB) lives on the training device: no data loader needed
    T = {m: torch.from_numpy(data[f"x_{m}"]).to(dev) for m in mods}
    Qt = {m: torch.from_numpy(data[f"q_{m}"]).to(dev) for m in mods}
    Yt = torch.from_numpy(y).long().to(dev)
    n_eeg = T["eeg"].shape[1]
    model = make_model(
        torch, n_eeg, args.emb, mods, args.width, args.drop, args.sdrop
    ).to(dev)
    # `model` stays the plain module (state_dict keys, quantisation and saving use it);
    # `net` is what gets called, and splits each batch across the GPUs when --gpus > 1.
    net = (
        torch.nn.DataParallel(model, device_ids=list(range(args.gpus)))
        if args.gpus > 1
        else model
    )
    n_par = sum(p.numel() for p in model.parameters())
    accel_memory = accelerator_memory_estimate(
        mods, n_eeg, args.window_s, args.width, args.emb, len(labels)
    )
    print(
        f"model: {n_par:,} parameters ({n_par * 4 / 1024:.0f} kB as float32), threads {args.threads}"
    )
    print(
        f"accelerator SRAM estimate: {accel_memory['allocated_sram_kib']:.1f} KiB allocated "
        f"({accel_memory['used_bytes'] / 1024:.1f} KiB used image; dense INT8 layout)"
    )

    tr_idx, va_idx = np.flatnonzero(tr), np.flatnonzero(va)
    if args.video_balanced_loss:
        sample_weights = torch.as_tensor(
            video_balanced_sample_weights(
                y, data["pid"], data["seg"], tr_idx, len(labels)
            ),
            dtype=torch.float32,
            device=dev,
        )
        cw = None
        print(
            "loss weighting: equal total contribution per training video within each class"
        )
    else:
        counts = np.bincount(y[tr], minlength=len(labels)).astype(float)
        cw = torch.tensor(
            counts.sum() / (len(labels) * np.maximum(counts, 1)),
            dtype=torch.float32,
            device=dev,
        )
        sample_weights = None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * max(1, int(np.ceil(len(tr_idx) / args.batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    def batch(idx, train):
        ix = torch.as_tensor(idx, device=dev)
        xs = {m: T[m][ix].clone() for m in mods}
        qs = {m: Qt[m][ix].clone() for m in mods}
        if train:
            B = len(idx)
            for m in mods:  # modality dropout
                d = torch.rand(B, device=dev) < args.mod_dropout
                qs[m][d] = 0
            allz = torch.stack([qs[m] for m in mods], 1).sum(1) == 0
            for m in mods:  # never drop everything
                keep = allz & (Qt[m][ix] > 0)
                qs[m][keep] = Qt[m][ix][keep]
            for m in mods:  # noise augmentation, lowers the SQI too
                nz = torch.rand(B, device=dev) < 0.15
                xs[m][nz] += torch.randn_like(xs[m][nz]) * (
                    0.5 + 2 * torch.rand(int(nz.sum()), 1, 1, device=dev)
                )
                qs[m][nz] *= 0.3
            if (
                args.shift > 0
            ):  # random circular time shift, a different one for every window
                for m in mods:
                    x = xs[m]
                    L = x.shape[-1]
                    sh = (
                        ((torch.rand(B, device=dev) * 2 - 1) * args.shift * L)
                        .round()
                        .long()
                    )
                    ii = (torch.arange(L, device=dev)[None, :] + sh[:, None]) % L
                    xs[m] = x.gather(-1, ii[:, None, :].expand(-1, x.shape[1], -1))
            if args.ch_drop > 0 and "eeg" in xs:  # electrode loss
                keep = torch.rand(B, xs["eeg"].shape[1], 1, device=dev) >= args.ch_drop
                xs["eeg"] = xs["eeg"] * keep.float()
            xs = {
                m: x * (1 + 0.1 * torch.randn(B, 1, 1, device=dev))
                for m, x in xs.items()
            }
        return xs, qs

    def corruption(m, x, g):
        """Noise to add to a (B, C, T) window of sensor m."""
        sd = x.std(dim=-1, keepdim=True)
        n = torch.randn(x.shape, generator=g, device=x.device)
        if m == "ppg":  # wrist-motion artefact: low-frequency noise, 3x the signal
            n = Fn.avg_pool1d(n, 8, 1, 4)[..., : x.shape[-1]]
            return n / (n.std(dim=-1, keepdim=True) + 1e-9) * sd * 3
        return n * sd  # EEG / ECG: broadband noise at 0 dB SNR

    last = {}  # evaluate() leaves the class probabilities of its last call here

    @torch.no_grad()
    def evaluate(idx, only=None, drop=None, corrupt=None, flag=True, equal=False):
        """only / drop: sensors that are missing (zero signal, quality 0).
        corrupt: this sensor gets noise; flag=True also lowers its quality to 0.3x (the quality
        estimate noticed), flag=False leaves it unchanged (the estimate missed it).
        equal=True: conventional fixed fusion, every sensor weighted the same whatever its state.
        """
        model.eval()
        g = torch.Generator(device=dev).manual_seed(123)
        preds, probs = [], []
        for i in range(0, len(idx), 512):
            b = idx[i : i + 512]
            xs, qs = batch(b, False)
            if corrupt in mods:
                xs[corrupt] = xs[corrupt] + corruption(corrupt, xs[corrupt], g)
                if flag:
                    qs[corrupt] = qs[corrupt] * 0.3
            for m in mods:
                if (only and m not in only) or (drop and m in drop):
                    qs[m] = torch.zeros_like(qs[m])
                    xs[m] = torch.zeros_like(xs[m])
            if equal:
                qs = {m: torch.ones_like(q) for m, q in qs.items()}
            lg = net(xs, qs)[0]
            preds.append(lg.argmax(1))
            probs.append(lg.softmax(1))
        last["probs"] = torch.cat(probs).cpu().numpy()
        p = torch.cat(preds).cpu().numpy()
        return float((p == y[idx]).mean()), macro_f1(y[idx], p, len(labels)), p

    best, bad, best_state, best_epoch = -1, 0, None, None
    best_scores = {}
    sel_idx = (
        es_idx
        if len(es_idx)
        else (va_idx if sel_on == "val" else np.array([], dtype=int))
    )
    # With --fixed-epochs the epoch count comes from prior inner-CV selection; the outer test fold
    # is evaluated once at the end and never influences training or epoch choice.
    if len(es_idx):
        print(
            f"\nepoch  loss    train_acc  inner_video_acc  inner_video_F1  outer_acc(info)  seconds"
        )
    else:
        print(f"\nepoch  loss    train_acc  selected_score  seconds")
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(tr_idx)
        tot = hit = 0
        ls = 0.0
        for i in range(0, len(order), args.batch):
            b = order[i : i + args.batch]
            if len(b) < 8:
                continue
            xs, qs = batch(b, True)
            yb = Yt[torch.as_tensor(b, device=dev)]
            logits, _ = net(xs, qs)
            if sample_weights is None:
                loss = Fn.cross_entropy(
                    logits, yb, weight=cw, label_smoothing=args.smooth
                )
            else:
                per_window_loss = Fn.cross_entropy(
                    logits, yb, reduction="none", label_smoothing=args.smooth
                )
                batch_weights = sample_weights[torch.as_tensor(b, device=dev)]
                loss = (
                    per_window_loss * batch_weights
                ).sum() / batch_weights.sum().clamp_min(1e-8)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ls += loss.item() * len(b)
            tot += len(b)
            hit += int((logits.argmax(1) == yb).sum())
        if len(sel_idx):
            s_acc, s_f1, _ = evaluate(sel_idx)
            s_vacc, s_vpred, s_vtrue = video_level(
                pids[sel_idx], data["seg"][sel_idx], y[sel_idx], last["probs"]
            )
            s_vf1 = macro_f1(s_vtrue, s_vpred, len(labels))
            selection_scores = {
                "window_accuracy": s_acc,
                "window_macro_f1": s_f1,
                "video_accuracy": s_vacc,
                "video_macro_f1": s_vf1,
            }
            score = selection_scores[args.selection_metric]
            if len(es_idx):
                outer_acc = evaluate(va_idx)[0] if len(va_idx) else float("nan")
                print(
                    f"{ep:5d}  {ls / max(1, tot):.3f}   {hit / max(1, tot):8.3f}  {s_vacc:15.3f}  {s_vf1:14.3f}  {outer_acc:15.3f}  {time.time() - t0:7.1f}"
                )
            else:
                print(
                    f"{ep:5d}  {ls / max(1, tot):.3f}   {hit / max(1, tot):8.3f}  {score:14.3f}  {time.time() - t0:7.1f}"
                )
            if score > best:
                best, bad, best_epoch = score, 0, ep
                best_scores = selection_scores
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"no improvement for {args.patience} epochs, stopping")
                    break
        else:
            print(f"{ep:5d}  {ls / tot:.3f}   {hit / tot:8.3f}")
    if best_state is not None:
        model.load_state_dict(best_state)

    metrics = dict(
        task=args.task,
        labels=labels,
        modalities=mods,
        alignment_version=ALIGNMENT_VERSION,
        fold=None if args.all else args.fold,
        seed=int(args.seed),
        split_seed=int(args.split_seed),
        n_train_windows=int(tr.sum()),
        n_val_windows=int(va.sum()),
        n_val_participants=len(val_p),
        parameters=n_par,
        accelerator_memory=accel_memory,
        chance=1 / len(labels),
        gpus=args.gpus,
        window_s=args.window_s,
        stride_s=args.stride_s,
        hyper=dict(
            lr=args.lr,
            wd=args.wd,
            width=args.width,
            drop=args.drop,
            sdrop=args.sdrop,
            smooth=args.smooth,
            video_balanced_loss=args.video_balanced_loss,
            emb=args.emb,
            batch=args.batch,
            mod_dropout=args.mod_dropout,
            shift=args.shift,
            ch_drop=args.ch_drop,
            epochs=args.epochs,
        ),
        selection=dict(
            on=sel_on,
            metric=args.selection_metric,
            best_score=float(best) if best >= 0 else None,
            best_epoch=(
                best_epoch
                if best_epoch is not None
                else (args.epochs if args.fixed_epochs else None)
            ),
            best_macro_f1=best_scores.get("window_macro_f1"),
            best_window_accuracy=best_scores.get("window_accuracy"),
            best_window_macro_f1=best_scores.get("window_macro_f1"),
            best_video_accuracy=best_scores.get("video_accuracy"),
            best_video_macro_f1=best_scores.get("video_macro_f1"),
            n_participants=len(set(pids[es_idx])) if len(es_idx) else None,
        ),
    )
    if len(va_idx):
        acc, f1, p = evaluate(va_idx)
        metrics["val"] = dict(accuracy=acc, macro_f1=f1)
        # one decision per video: average the window probabilities of each (participant, video)
        v_acc, v_pred, v_true = video_level(
            pids[va_idx], data["seg"][va_idx], y[va_idx], last["probs"]
        )
        metrics["val"]["video_accuracy"] = v_acc
        metrics["val"]["video_macro_f1"] = macro_f1(v_true, v_pred, len(labels))
        metrics["val"]["n_videos"] = int(len(v_true))
        metrics["video_prediction_aggregation"] = (
            "mean window softmax probabilities per participant/video; predicted class is argmax"
        )
        metrics["video_predictions"] = video_prediction_records(
            pids[va_idx], data["seg"][va_idx], y[va_idx], last["probs"], labels
        )
        video_cm = np.zeros((len(labels),) * 2, int)
        for a, b in zip(v_true, v_pred):
            video_cm[a, b] += 1
        metrics["video_confusion_matrix"] = video_cm.tolist()
        cm = np.zeros((len(labels),) * 2, int)
        for a, b in zip(y[va_idx], p):
            cm[a, b] += 1
        metrics["confusion_matrix"] = cm.tolist()
        # The conditions of the abstract: normal / corrupted / missing sensor. Each is run with the
        # quality-weighted fusion and, with the SAME network, with fixed equal weights (conventional
        # fusion without a quality estimate) for comparison.
        scen = {"normal": dict()}
        for m in mods:
            scen[f"{m.upper()} corrupted (noticed)"] = dict(corrupt=m, flag=True)
            scen[f"{m.upper()} corrupted (missed)"] = dict(corrupt=m, flag=False)
        for m in mods:
            if len(mods) > 1:
                scen[f"{m.upper()} missing"] = dict(drop=[m])
                scen[f"only {m.upper()}"] = dict(only=[m])
        metrics["scenarios"] = {}
        print(
            f"\n{eval_label} participants, fixed epoch {args.epochs if args.fixed_epochs else best_epoch}: window accuracy {acc:.3f}, macro-F1 {f1:.3f}; "
            f"video-level accuracy {v_acc:.3f} over {len(v_true)} videos (windows of one video averaged)"
        )
        print(f"\n{eval_label}, chance = {1 / len(labels):.2f}:")
        print(f"  {'condition':<24} {'quality-weighted':>22}   {'equal weights':>22}")
        print(f"  {'':<24} {'accuracy   macro-F1':>22}   {'accuracy   macro-F1':>22}")
        for name, kw in scen.items():
            a, f, _ = evaluate(va_idx, **kw)
            ae, fe, _ = evaluate(va_idx, equal=True, **kw)
            metrics["scenarios"][name] = dict(
                accuracy=a, macro_f1=f, equal_weights=dict(accuracy=ae, macro_f1=fe)
            )
            print(f"  {name:<24} {a:11.3f} {f:10.3f}   {ae:11.3f} {fe:10.3f}")
        print(
            "  'noticed' = the sensor's quality drops to 0.3x as in training; 'missed' = the quality "
            "estimate does not react.\n  Real behaviour lies between the two and is set by the quality "
            "estimator, measured separately."
        )

        # Fixed-point: round every float parameter to a signed integer grid (per tensor, symmetric).
        # Weights only: activations are not quantised and BatchNorm is not folded here.
        def quantised(bits):
            backup = {k: v.clone() for k, v in model.state_dict().items()}
            qmax = 2 ** (bits - 1) - 1
            q = {}
            for k, v in backup.items():
                if v.is_floating_point() and v.numel() > 1:
                    s = v.abs().max().clamp_min(1e-12) / qmax
                    q[k] = (v / s).round().clamp(-qmax, qmax) * s
                else:
                    q[k] = v
            model.load_state_dict(q)
            res = evaluate(va_idx)
            model.load_state_dict(backup)
            return res[0], res[1]

        metrics["fixed_point_weights"] = {}
        for bits in (16, 8):
            a, f = quantised(bits)
            metrics["fixed_point_weights"][f"int{bits}"] = dict(accuracy=a, macro_f1=f)
            print(
                f"  weights as int{bits:<2}: accuracy {a:.3f}   macro-F1 {f:.3f}   (float: {acc:.3f} / {f1:.3f})"
            )
        print("confusion matrix (rows = true, columns = predicted):")
        print("  " + " ".join(f"{l[:5]:>6}" for l in labels))
        for l, r in zip(labels, cm):
            print(f"{l[:5]:>5} " + " ".join(f"{v:6d}" for v in r))
        if args.fixed_epochs:
            metrics["test"] = dict(metrics["val"])

    metrics["evaluation_split"] = (
        "held-out test participants"
        if args.fixed_epochs
        else (
            "none (all participants used for training)"
            if args.all
            else "outer validation participants"
        )
    )
    task_definitions = {
        "emotion": "six labels: neutral, fear, sad, happy, anger, disgust",
        "valence": "three labels: negative, neutral, positive",
        "binary": "positive versus negative; neutral windows excluded",
    }
    cfg = dict(
        task=args.task,
        task_definition=task_definitions[args.task],
        labels=labels,
        modalities=mods,
        alignment_version=ALIGNMENT_VERSION,
        alignment="per-sample timestamp interpolation to EEG-anchored video time grid; shared window starts across modalities",
        fs=FS,
        window_s=args.window_s,
        emb=args.emb,
        width=args.width,
        accelerator_memory=accel_memory,
        eeg_channels=n_eeg,
        eeg_channel_names=EEG_PREF,
        source_fs=(
            dict(zip(MODS, data["src_fs"].tolist())) if "src_fs" in data else SRC_FS
        ),
        bands_hz=BANDS,
        normalisation="per participant, per channel: (x - median) / IQR, clipped to +-20",
        sqi={
            "eeg": "power 1-40 Hz / 0.5-60 Hz",
            "ecg": "power 5-25 Hz / 0.5-60 Hz",
            "ppg": "power 0.5-4 Hz / 0.3-15 Hz",
            "missing_or_flat": 0,
        },
        fusion="weights = sqi^exp(log_gamma), normalised to sum 1",
    )
    model.cpu()  # weights are saved as CPU tensors, whatever device trained them
    torch.save(dict(state_dict=model.state_dict(), config=cfg), out / "model.pt")
    np.savez(
        out / "weights.npz",
        **{
            k: v.cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()
        },
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nwrote {out}/model.pt, weights.npz, config.json, metrics.json")


if __name__ == "__main__":
    main()
