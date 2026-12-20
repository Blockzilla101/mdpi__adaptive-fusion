"""Import the ECSMP EEG_downsample .mat files (+ subject sheet + event marks) into MariaDB.

Layout:   <root>/<YYYYMMDD>_<participant>.mat        e.g. extracted/EEG_downsample/20180413_001.mat
Tables:   eeg_downsample_files, eeg_downsample, eeg_events   (see create_tables.py)
          (the subjects table is filled by import_xlsx.py; here the sheet only supplies start times)

The internal layout of the .mat files is NOT documented, so the script detects it:
  * data     = largest 2-D numeric array (smaller dimension = channels)
  * fs       = scalar named srate / fs / sampling_rate ... (else --fs, default 250)
  * channels = chanlocs / electrode / labels ... (else ch1..chN)
  * events   = EEG.event if scipy can read it, else EEG.urevent (the original EEGLAB event list,
               a cell of {type, latency}; in these files EEG.event is a MATLAB *table*, which
               scipy cannot open), else any stored marks, else the trigger channel
  * length   = the real data array. EEG.pnts / EEG.xmax are stale in these files (they describe
               the uncut recording), so they are only used for a warning
Run with --inspect first to see what is really inside, then --dry-run.

The file name has no time of day. When importing into the database the recording start is taken
from the E4 (the first row of e4_bvp for the participant, already UTC), so the EEG and E4 clocks
start together. If the participant has no E4 data, or with --no-e4-start, it falls back to the
'Date' column of the experiment sheet (hour resolution). Either way the start is approximate
(the devices were not started at the same second); sample_index is exact.

Usage:
    uv run import_eeg_downsampled.py [extracted/EEG_downsample] [options]
      --subjects PATH     experiment subjects.xlsx (default extracted/experiment subjects.xlsx)
      --inspect           print the variable tree of each .mat file and exit
      --dry-run           parse everything, print a summary, no database access
      --replace           re-import files already in the database
      --fs 250            override the sampling rate
      --utc-offset 8      hours to subtract from local times to get UTC (default 0)
      --no-e4-start       take the start from the sheet instead of the E4 (default: E4 when present)
      --e4-table e4_bvp   E4 table whose first timestamp is used as the start
      --latency-base 1    1 = event latencies are MATLAB 1-based sample numbers, 0 = 0-based
Connection settings: .env / env vars DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME.
"""

import argparse
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

load_dotenv()

NAME_RE = re.compile(r"^(\d{8})_(\d+)\.mat$", re.I)

# From event.txt
EVENT_LABELS = {
    17: "end_rest_eyes_closed_3min",
    19: "end_rest_eyes_open_3min",
    101: "start_video_neutral",
    102: "start_video_fear",
    103: "start_video_sad",
    104: "start_video_happy",
    105: "start_video_anger",
    106: "start_video_disgust",
    20: "end_video",
    21: "end_rest_eyes_closed_after_video",
}

FS_KEYS = {
    "srate",
    "fs",
    "sampling_rate",
    "samplingrate",
    "sample_rate",
    "samplerate",
    "rate",
    "freq",
}
CHAN_KEYS = {
    "chanlocs",
    "electrode",
    "electrodes",
    "channels",
    "channel",
    "chan",
    "chanlabels",
    "channel_names",
    "channelnames",
    "labels",
    "chaninfo",
}
EVENT_KEYS = {
    "event",
    "events",
    "mark",
    "marks",
    "marker",
    "markers",
    "trigger",
    "triggers",
    "trig",
    "evt",
}
TYPE_FIELDS = ("type", "code", "value", "label", "mark")
LAT_FIELDS = ("latency", "position", "sample", "pos", "time")


# ---------------------------------------------------------------- .mat reading
def is_struct(v):
    return hasattr(v, "_fieldnames")


def load_mat(path: Path) -> dict:
    try:
        from scipy.io import loadmat

        m = loadmat(str(path), squeeze_me=True, struct_as_record=False)
        return {k: v for k, v in m.items() if not k.startswith("__")}
    except NotImplementedError:  # MATLAB v7.3 = HDF5
        import h5py

        out = {}

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "fiu":
                out[name.replace("/", ".")] = np.array(obj).T.squeeze()

        with h5py.File(path, "r") as f:
            f.visititems(visit)
        return out


def flatten(name, v, out, depth=0):
    if is_struct(v) and depth < 3:
        for f in v._fieldnames:
            flatten(f"{name}.{f}", getattr(v, f), out, depth + 1)
    else:
        out[name] = v


def describe(name, v, indent=0, depth=0):
    pad = "  " * indent
    if is_struct(v):
        print(f"{pad}{name}: struct fields={list(v._fieldnames)}")
        if depth < 3:
            for f in v._fieldnames:
                describe(f, getattr(v, f), indent + 1, depth + 1)
    elif isinstance(v, np.ndarray):
        print(f"{pad}{name}: ndarray shape={v.shape} dtype={v.dtype}")
        if v.dtype == object and v.size and is_struct(v.ravel()[0]) and depth < 3:
            first = v.ravel()[0]
            print(
                f"{pad}  (struct array, first element fields={list(first._fieldnames)})"
            )
            for f in first._fieldnames[:12]:
                print(f"{pad}    {f} = {getattr(first, f)!r}"[:150])
    else:
        print(f"{pad}{name}: {type(v).__name__} = {v!r}"[:150])


def last(key):
    return key.split(".")[-1].lower()


def find_data(flat):
    best = None
    for k, v in flat.items():
        if isinstance(v, np.ndarray) and v.ndim == 2 and v.dtype.kind in "fiu":
            if best is None or v.size > best[1].size:
                best = (k, v)
    if best is None:
        raise ValueError("no 2-D numeric array found (use --inspect)")
    k, v = best
    if v.shape[0] < v.shape[1]:  # channels x samples -> samples x channels
        v = v.T
    return k, v.astype(float, copy=False)


def find_fs(flat, override):
    if override:
        return float(override), "--fs"
    for k, v in flat.items():
        if (
            last(k) in FS_KEYS
            and np.ndim(v) == 0
            and isinstance(v, (int, float, np.number))
        ):
            return float(v), k
    return 250.0, "default (paper: downsampled to 250 Hz)"


def names_from(v):
    if isinstance(v, np.ndarray) and (v.dtype == object or v.dtype.kind in "US"):
        items = v.ravel().tolist()
    else:
        items = [v]
    names = []
    for it in items:
        if is_struct(it):
            for f in ("labels", "label", "name"):
                if hasattr(it, f):
                    names.append(str(getattr(it, f)))
                    break
            else:
                return []
        elif isinstance(it, str):
            names.append(it)
        else:
            return []
    return names


def find_channels(flat, n):
    for k, v in flat.items():
        if last(k) in CHAN_KEYS:
            names = names_from(v)
            if len(names) == n:
                return names
    return [f"ch{i + 1}" for i in range(n)]


def parse_code(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        m = re.search(r"\d+", str(x))
        return int(m.group()) if m else None


def parse_events(v, n_samples, base):
    """-> list of (code, sample_index 0-based) or None if v does not look like events."""
    items = (
        v.ravel().tolist() if isinstance(v, np.ndarray) and v.dtype == object else [v]
    )
    if items and all(is_struct(i) for i in items):
        tf = next((f for f in TYPE_FIELDS if hasattr(items[0], f)), None)
        lf = next((f for f in LAT_FIELDS if hasattr(items[0], f)), None)
        if tf and lf:
            out = []
            for i in items:
                code = parse_code(getattr(i, tf))
                out.append((code, int(round(float(getattr(i, lf)))) - base))
            return out
    if isinstance(v, np.ndarray) and v.dtype.kind in "fiu":
        if v.ndim == 1 and v.shape[0] == n_samples:  # trigger channel
            a = v.astype(float)
            idx = np.flatnonzero((a != 0) & (np.diff(a, prepend=0) != 0))
            return [(int(a[i]), int(i)) for i in idx]
        if v.ndim == 2 and 2 in v.shape:
            a = v.astype(float)
            a = a if a.shape[1] == 2 else a.T
            for ci in (0, 1):
                if np.isin(a[:, ci], list(EVENT_LABELS)).mean() >= 0.5:
                    return [
                        (int(c), int(round(l)) - base)
                        for c, l in zip(a[:, ci], a[:, 1 - ci])
                    ]
    return None


def find_events(flat, n_samples, base):
    for k, v in flat.items():
        if last(k) in EVENT_KEYS:
            ev = parse_events(v, n_samples, base)
            if ev is not None:
                return k, ev
    return None, []


def urevent_events(flat, base):
    """EEG.urevent: cell of {type, latency}. EEGLAB keeps the original event list there even when
    EEG.event is an unreadable MATLAB table. Latencies are sample numbers of the 250 Hz data
    (fractional, a leftover of the resampling). -> (key, [(code, 0-based sample)])."""
    for k, v in flat.items():
        if last(k) != "urevent":
            continue
        items = (
            v.ravel().tolist()
            if isinstance(v, np.ndarray) and v.dtype == object
            else [v] if is_struct(v) else []
        )
        items = [
            i
            for i in items
            if is_struct(i) and hasattr(i, "type") and hasattr(i, "latency")
        ]
        out = []
        for i in items:
            try:
                out.append((parse_code(i.type), int(round(float(i.latency))) - base))
            except (TypeError, ValueError):
                continue
        if out:
            return k, sorted(out, key=lambda e: e[1])
    return None, []


def _codeish(vals, frac=0.7):
    """True if most of vals parse to one of the documented event codes."""
    n = ok = 0
    for x in vals:
        n += 1
        try:
            c = parse_code(x)
        except Exception:
            c = None
        ok += c in EVENT_LABELS
    return n >= 8 and ok / n >= frac


def _lat_samples(lat, n_samples, fs, base):
    """Latency vector -> 0-based sample indices; values that fit inside the recording's duration
    in seconds are taken as seconds, anything larger as sample numbers."""
    lat = np.asarray(lat, dtype=float)
    if lat.max() <= n_samples / fs * 1.02:  # sample numbers would be ~fs times larger
        return [int(round(x * fs)) for x in lat]
    return [int(round(x)) - base for x in lat]


def scan_event_marks(flat, n_samples, fs, base):
    """Look for the documented event codes in ANY variable of the .mat file (the loader's
    name-based search misses unusual names). Returns (where, [(code, sample)]) or (None, []).
    """

    def monotone_numeric(v, n):
        return (
            isinstance(v, np.ndarray)
            and v.ndim == 1
            and v.shape[0] == n
            and v.dtype.kind in "fiu"
            and np.all(np.diff(v.astype(float)) >= 0)
        )

    for k, v in flat.items():
        if not isinstance(v, np.ndarray) or v.size > 5000 or v.size < 8:
            continue
        # (a) struct array: one field holds the codes, another the latencies
        if (
            v.dtype == object
            and v.ndim >= 1
            and all(is_struct(i) for i in v.ravel().tolist())
        ):
            items = v.ravel().tolist()
            fields = list(items[0]._fieldnames)
            col = {f: [getattr(i, f) for i in items] for f in fields}
            cf = next((f for f in fields if _codeish(col[f])), None)
            lf = next(
                (
                    f
                    for f in fields
                    if f != cf
                    and all(isinstance(x, (int, float, np.number)) for x in col[f])
                    and np.all(np.diff(np.array(col[f], dtype=float)) >= 0)
                ),
                None,
            )
            if cf and lf:
                lat = _lat_samples(col[lf], n_samples, fs, base)
                return f"{k}.{cf}/{lf}", [
                    (parse_code(c), s) for c, s in zip(col[cf], lat)
                ]
        # (b) N x 2 numeric array: a code column and a latency column
        if (
            v.dtype.kind in "fiu"
            and v.ndim == 2
            and 2 in v.shape
            and max(v.shape) <= 400
        ):
            a = v.astype(float) if v.shape[1] == 2 else v.astype(float).T
            for ci in (0, 1):
                if _codeish(a[:, ci]) and np.all(np.diff(a[:, 1 - ci]) >= 0):
                    lat = _lat_samples(a[:, 1 - ci], n_samples, fs, base)
                    return f"{k}[:, {ci}]", [
                        (parse_code(c), s) for c, s in zip(a[:, ci], lat)
                    ]
        # (c) 1-D code vector (numeric or text) next to a 1-D latency vector, same length
        if (
            v.ndim == 1
            and (v.dtype.kind in "fiuUS" or v.dtype == object)
            and _codeish(v.tolist())
        ):
            prefix = k.rpartition(".")[0]
            sibs = [
                (k2, v2)
                for k2, v2 in flat.items()
                if k2 != k and monotone_numeric(v2, v.shape[0])
            ]
            sibs.sort(
                key=lambda kv: kv[0].rpartition(".")[0] != prefix
            )  # same struct first
            if sibs:
                k2, lat = sibs[0]
                return f"{k}/{k2}", [
                    (parse_code(c), s)
                    for c, s in zip(v.tolist(), _lat_samples(lat, n_samples, fs, base))
                ]
    return None, []


VIDEO_CODE = {
    "neutral": 101,
    "fear": 102,
    "sad": 103,
    "happy": 104,
    "anger": 105,
    "disgust": 106,
}


def snap_code(raw):
    """Round to an integer code. A value that is not a known code but is within +-1 of exactly
    one known code (e.g. 100 -> 101, a plateau that is slightly low) snaps to it; ambiguous
    values (e.g. 18, between 17 and 19) are kept as they are and stay unlabelled."""
    c = int(round(raw))
    if c in EVENT_LABELS:
        return c
    near = [k for k in EVENT_LABELS if abs(k - c) <= 1]
    return near[0] if len(near) == 1 else c


def label_starts_from_sheet(events, sub, pid, fs):
    """The downsampled trigger channel of many sessions keeps only the six video-START pulses
    (the 17/19/20/21 pulses are gone and the start pulses' heights are random), sometimes with a
    few stray pulses (e.g. a start-up transient). Pick the run of six consecutive pulses whose
    gaps are all 200-800 s (one video + recovery block) and give them the video codes in the
    order of the subjects sheet; stray pulses are dropped. A trigger channel that does carry the
    full code set (>= 14 pulses, >= 90% known codes) is returned unchanged."""
    if len(events) >= 14 and sum(c in EVENT_LABELS for c, _, _ in events) >= 0.9 * len(
        events
    ):
        return events
    ev = sorted(events, key=lambda e: e[1])
    if not (sub and all(sub["videos"]) and all(v in VIDEO_CODE for v in sub["videos"])):
        print(
            "  WARNING trigger: no video order in the sheet for this participant; not labelled"
        )
        return ev
    # The first video cannot start before the two 3-minute rests are over (earliest seen: 375 s),
    # so anything in the first 300 s is a start-up transient, not a video start. Pulse heights
    # are random for the spikes, so they are NOT used to choose between candidates.
    ok = lambda a, b: 200 <= (b[1] - a[1]) / fs <= 800
    wins = [
        i
        for i in range(len(ev) - 5)
        if ev[i][1] / fs >= 300 and all(ok(ev[j], ev[j + 1]) for j in range(i, i + 5))
    ]
    if not wins:
        print(
            f"  WARNING trigger: {len(ev)} pulses, no run of 6 (first start after 300 s, gaps "
            f"200-800 s); not labelled"
        )
        return ev
    best = wins[0]  # earliest run: the videos precede any trailing stray pulse
    if len(wins) > 1:
        print(
            f"  WARNING trigger: {len(wins)} candidate runs of 6 pulses; took the earliest "
            f"(start sample {ev[best][1]}) - check this session"
        )
    dropped = ev[:best] + ev[best + 6 :]
    print(
        f"  trigger: 6 video starts labelled in sheet order {sub['videos']}"
        + (
            f"; dropped {len(dropped)} stray pulse(s) at samples {[e[1] for e in dropped][:6]}"
            if dropped
            else ""
        )
    )
    return [
        (VIDEO_CODE[v], s, raw)
        for v, (_, s, raw) in zip(sub["videos"], ev[best : best + 6])
    ]


def decode_trigger(col, thr=12.0, gap=4):
    """Trigger channel -> ([(code, sample_index, raw_value)], baseline).

    The channel idles at a baseline (your files: 65280 = 0xFF00) and an event with code N is
    baseline + N. The data were downsampled with filtering, so pulses are smeared and have
    ringing: deviations below `thr` are ignored, active samples closer than `gap` samples are
    merged into one pulse, and the median of its plateau (samples >= 80% of the peak) is its
    code (raw_value)."""
    from scipy.ndimage import median_filter

    a = np.nan_to_num(np.asarray(col, dtype=float))
    vals, counts = np.unique(np.rint(a), return_counts=True)
    base = float(vals[counts.argmax()])  # global mode, reported only
    # The idle level of this channel steps (e.g. 65281 -> 65291 -> 65302 within one session), so
    # each pulse is measured against the level just BEFORE it: a causal median of the previous
    # ~56 samples (pulses shorter than that do not move it).
    dev = a - median_filter(a, size=57, origin=28, mode="nearest")
    idx = np.flatnonzero(dev >= thr)
    if idx.size == 0:
        return [], base
    events = []
    for seg in np.split(idx, np.flatnonzero(np.diff(idx) > gap) + 1):
        v = dev[seg]
        raw = float(
            np.median(v[v >= 0.8 * v.max()])
        )  # plateau only: drop the smeared edges
        events.append((snap_code(raw), int(seg[0]), raw))
    return events, base


# ---------------------------------------------------------------- subjects sheet
def parse_dt(x):
    if isinstance(x, datetime):
        return x
    if isinstance(x, str):
        for fmt in (
            "%Y/%m/%d %H:%M",
            "%Y/%m/%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d %H:%M:%S",
        ):
            try:
                return datetime.strptime(x.strip(), fmt)
            except ValueError:
                pass
    return None


def clean(x):
    return None if x is None else str(x).strip().strip("'") or None


def load_subjects(path: Path):
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    subs = {}
    for row in wb["experiment"].iter_rows(min_row=2, values_only=True):
        row = tuple(row) + (None,) * (15 - len(row))
        if row[0] is None or not re.fullmatch(r"\d+", str(row[0]).strip()):
            continue  # skips the trailing 'mean' / 'std' summary rows
        pid = str(row[0]).strip().zfill(3)
        subs[pid] = dict(
            start=parse_dt(row[6]),
            sex=clean(row[1]),
            age=row[2],
            eeg=clean(row[3]),
            e4=clean(row[4]),
            ecg=clean(row[5]),
            videos=[clean(x) for x in row[7:13]],
            order=row[13] if isinstance(row[13], (int, float)) else None,
            remarks=clean(row[14]),
        )
    return subs


# ---------------------------------------------------------------- per-file processing
def process(path, subjects, args):
    m = NAME_RE.match(path.name)
    if not m:
        raise ValueError(f"unexpected file name (want YYYYMMDD_<id>.mat): {path.name}")
    file_date = datetime.strptime(m[1], "%Y%m%d")
    pid = m[2].zfill(3)

    flat = {}
    for k, v in load_mat(path).items():
        flatten(k, v, flat)
    dkey, data = find_data(flat)
    fs, fs_src = find_fs(flat, args.fs)
    names = find_channels(flat, data.shape[1])
    ekey, events = find_events(flat, data.shape[0], args.latency_base)
    pnts = next(
        (v for k, v in flat.items() if last(k) == "pnts" and np.ndim(v) == 0), None
    )
    if pnts is not None and int(pnts) != data.shape[0]:
        print(
            f"  note: EEG.pnts says {int(pnts)} samples but the data has {data.shape[0]}; "
            f"using the data (the file was cut after EEGLAB wrote pnts)"
        )
    if (
        not events
    ):  # EEG.event is an unreadable MATLAB table: use the original event list
        uk, uev = urevent_events(flat, args.latency_base)
        inside = [(c, s) for c, s in uev if c is not None and 0 <= s < data.shape[0]]
        if sum(c in EVENT_LABELS for c, _ in inside) >= 6:
            events, ekey = inside, f"{uk} (original EEGLAB event list)"
            if len(uev) - len(inside):
                print(
                    f"  note: {len(uev) - len(inside)} urevent entries lie outside the recording "
                    f"(cut off) and were dropped"
                )
    if not events:  # the codes may be stored under any variable name: scan everything
        ekey, events = scan_event_marks(flat, data.shape[0], fs, args.latency_base)
        if events:
            ekey = f"stored marks {ekey}"
    events = [(c, i, None) for c, i in events]  # (code, sample_index, raw_value)
    if not events:  # last resort: the trigger channel among the EEG channels
        for i, nm in enumerate(names):
            if re.fullmatch(
                r"(trigger|trig|stim|status|event|events|marker)", nm.strip(), re.I
            ):
                for thr in (
                    args.trigger_threshold,
                    25,
                    40,
                    60,
                    80,
                ):  # noisy channel: raise it
                    events, base = decode_trigger(data[:, i], thr)
                    if len(events) <= 40:
                        break
                if thr != args.trigger_threshold:
                    print(
                        f"  trigger channel is noisy: threshold raised to {thr} "
                        f"({len(events)} pulses)"
                    )
                ekey = f"trigger channel '{nm}' (local baseline, start markers only)"
                events = label_starts_from_sheet(events, subjects.get(pid), pid, fs)
                break

    sub = subjects.get(pid)
    if sub and sub["start"]:
        start, src = sub["start"], "xlsx"
        if start.date() != file_date.date():
            print(
                f"  WARNING: xlsx date {start.date()} != file name date {file_date.date()}"
            )
    else:
        start, src = file_date, "filename_date"
        why = "has no usable Date in the sheet" if sub else "is not in the sheet"
        print(
            f"  WARNING: participant {pid} {why}; using file-name date 00:00 as start"
        )
    start -= timedelta(hours=args.utc_offset)

    skipped = sum(1 for c, _, _ in events if c is None)
    events = [e for e in events if e[0] is not None]
    print(
        f"[{pid}] {path.name}: data '{dkey}' {data.shape[0]} samples x {data.shape[1]} ch, "
        f"fs={fs:g} Hz from {fs_src} ({data.shape[0] / fs / 60:.1f} min)"
    )
    print(f"  channels={names}")
    print(
        f"  events: {len(events)} from {ekey!r}"
        + (f" ({skipped} without numeric code skipped)" if skipped else "")
        + f"; start {start} (source: {src})"
    )
    if events:
        counts = {}
        for c, _, _ in events:
            counts[c] = counts.get(c, 0) + 1
        labelled = sum(n for c, n in counts.items() if c in EVENT_LABELS)
        print(f"  event codes: {dict(sorted(counts.items()))}")
        print(
            f"  {labelled} labelled events (a complete session has 20: 17, 19 and "
            f"6 x [101-106, 20, 21]); {len(events) - labelled} unlabelled"
        )
        if sub and all(sub["videos"]):
            want = [VIDEO_CODE.get(v) for v in sub["videos"]]
            got = [c for c, _, _ in events if 101 <= c <= 106]
            print(
                "  video order "
                + (
                    "matches the sheet"
                    if got == want
                    else f"DIFFERS from the sheet: sheet {want}, data {got}"
                )
            )
    else:
        print("  WARNING: no events found (use --inspect)")
    if data.shape[0] and abs(len(data) / fs) < 1:
        print("  WARNING: recording shorter than 1 s; check orientation / --fs")
    status, notes = classify(events, sub)
    print(f"  STATUS {status}" + (": " + "; ".join(notes) if notes else ""))
    return dict(
        pid=pid,
        name=path.name,
        data=data,
        fs=fs,
        names=names,
        events=events,
        start=start,
        src=src,
        status=status,
        notes=notes,
    )


def classify(events, sub):
    """-> (status, notes). complete = 17, 19 once each, 6 video starts in the sheet's order,
    6 video ends (20) and 6 recovery ends (21)."""
    codes = [c for c, _, _ in events]
    n = codes.count
    starts = [c for c in codes if c in VIDEO_CODE.values()]
    unl = sum(1 for c in codes if c not in EVENT_LABELS)
    if not codes:
        return "no_events", ["no events found"]
    notes = []
    want = (
        [VIDEO_CODE.get(v) for v in sub["videos"]]
        if sub and all(sub["videos"])
        else None
    )
    order_ok = want is None or starts == want
    if (n(17), n(19), len(starts), n(20), n(21)) == (1, 1, 6, 6, 6) and order_ok:
        status = "complete"
    elif len(starts) == 6 and not (n(17) or n(19) or n(20) or n(21)):
        status = "starts_only"
        notes.append(
            "only the 6 video starts are in the trigger (no rest / end markers)"
        )
    else:
        status = "partial"
        notes.append(
            f"rest ends {n(17) + n(19)}/2, video starts {len(starts)}/6, "
            f"video ends {n(20)}/6, recovery ends {n(21)}/6"
        )
    if not order_ok:
        notes.append("video order differs from the sheet")
    if unl:
        notes.append(f"{unl} unlabelled pulse(s) (ignored by build_eeg_segments.py)")
    return status, notes


def print_summary(results, subjects):
    groups = {}
    for pid, status, notes in results:
        groups.setdefault(status, []).append((pid, notes))
    print("\n" + "=" * 70 + "\nEEG COMPLETENESS SUMMARY")
    desc = {
        "complete": "all 20 markers, order matches the sheet",
        "starts_only": "only the 6 video starts (video ends / rests unknown)",
        "partial": "some markers missing",
        "no_events": "no markers found",
        "failed": "could not be processed",
    }
    for st in ("complete", "starts_only", "partial", "no_events", "failed"):
        g = groups.get(st, [])
        print(f"\n{st.upper()} ({len(g)}): {desc[st]}")
        if st == "complete":
            print("  " + (", ".join(p for p, _ in g) or "-"))
        else:
            for pid, notes in g:
                print(f"  {pid}: {'; '.join(notes) if notes else ''}")
    have = {p for p, _, _ in results}
    if subjects:
        fin = lambda s: str(s.get("eeg") or "").lower().startswith("finish")
        missing = sorted(p for p, s in subjects.items() if fin(s) and p not in have)
        unfin = sorted(p for p in have if p in subjects and not fin(subjects[p]))
        notin = sorted(p for p in have if p not in subjects)
        print(
            f"\nSheet says EEG 'Finished' but no .mat file ({len(missing)}): "
            f"{', '.join(missing) or '-'}"
        )
        if unfin:
            print(
                f"Have a .mat file but the sheet does not say 'Finished' ({len(unfin)}): "
                f"{', '.join(unfin)}"
            )
        if notin:
            print(f"Not in the sheet at all ({len(notin)}): {', '.join(notin)}")
    print(
        f"\n{len(groups.get('complete', []))} of {len(results)} sessions have complete markers"
    )


def ts_list(start, fs, i0, i1):
    step = 1_000_000 / fs
    return [start + timedelta(microseconds=round(i * step)) for i in range(i0, i1)]


def db_import(conn, info, args, ncols):
    pid, data, fs, start = info["pid"], info["data"], info["fs"], info["start"]
    n, nch = data.shape
    if nch > ncols:
        raise ValueError(
            f"file has {nch} channels but eeg_downsample only has {ncols} ch columns; "
            f"raise range(1, 9) in the create_tables snippet and recreate the table"
        )
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM eeg_downsample_files WHERE participant_id=%s AND file_name=%s",
            (pid, info["name"]),
        )
        old = cur.fetchone()
        if old:
            if not args.replace:
                print("  skipped (already imported; use --replace)")
                return
            for t in ("eeg_downsample", "eeg_events"):
                cur.execute(f"DELETE FROM {t} WHERE file_id=%s", (old[0],))
            cur.execute("DELETE FROM eeg_downsample_files WHERE id=%s", (old[0],))
        cur.execute(
            "INSERT INTO eeg_downsample_files (`timestamp`, participant_id, file_name, fs, "
            "n_samples, n_channels, channel_names, start_source) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
            (
                start,
                pid,
                info["name"],
                fs,
                n,
                nch,
                json.dumps(info["names"]),
                info["src"],
            ),
        )
        fid = cur.lastrowid

        cols = ", ".join(f"ch{i}" for i in range(1, ncols + 1))
        sql = (
            f"INSERT INTO eeg_downsample (`timestamp`, participant_id, file_id, sample_index, "
            f"{cols}) VALUES (%s,%s,%s,%s,{','.join(['%s'] * ncols)})"
        )
        pad = [None] * (ncols - nch)
        for s in range(0, n, args.batch):
            e = min(s + args.batch, n)
            chunk = data[s:e]
            obj = chunk.astype(object)
            obj[np.isnan(chunk)] = None
            tss = ts_list(start, fs, s, e)
            rows = [
                (tss[j], pid, fid, s + j, *r, *pad) for j, r in enumerate(obj.tolist())
            ]
            cur.executemany(sql, rows)
            conn.commit()  # commit per batch: RocksDB holds an open transaction in RAM

        insert_events(cur, info, fid, start)
    conn.commit()
    print(f"  imported {n} samples, {len(info['events'])} events")


def e4_start(conn, pid, table):
    """First timestamp of the participant's E4 recording (UTC), or None."""
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT MIN(`timestamp`) FROM `{table}` WHERE participant_id = %s", (pid,)
        )
        row = cur.fetchone()
    return row[0] if row and row[0] else None


def insert_events(cur, info, fid, start):
    if info["events"]:
        cur.executemany(
            "INSERT INTO eeg_events (`timestamp`, participant_id, file_id, sample_index, code, "
            "label, raw_value) VALUES (%s,%s,%s,%s,%s,%s,%s)",
            [
                (
                    start + timedelta(microseconds=round(i * 1_000_000 / info["fs"])),
                    info["pid"],
                    fid,
                    i,
                    c,
                    EVENT_LABELS.get(c) or f"unknown_code_{c}",
                    raw,
                )
                for c, i, raw in info["events"]
            ],
        )


def db_events_only(conn, info):
    """Rebuild eeg_events for a file that is already imported (samples are left untouched)."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, `timestamp` FROM eeg_downsample_files "
            "WHERE participant_id=%s AND file_name=%s",
            (info["pid"], info["name"]),
        )
        row = cur.fetchone()
        if not row:
            print("  skipped (file not imported yet)")
            return
        cur.execute("DELETE FROM eeg_events WHERE file_id=%s", (row[0],))
        insert_events(cur, info, row[0], row[1])
    conn.commit()
    print(f"  events rebuilt: {len(info['events'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="extracted/EEG_downsample")
    ap.add_argument("--subjects", default="extracted/experiment subjects.xlsx")
    ap.add_argument("--no-subjects", action="store_true", help="run without the xlsx")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--fs", type=float)
    ap.add_argument("--utc-offset", type=float, default=0.0)
    ap.add_argument("--no-e4-start", action="store_true")
    ap.add_argument("--e4-table", default="e4_bvp")
    ap.add_argument("--latency-base", type=int, default=1, choices=(0, 1))
    ap.add_argument("--batch", type=int, default=10000)
    ap.add_argument(
        "--trigger-threshold",
        type=float,
        default=12.0,
        help="ignore trigger deviations below this (default 12; smallest code is 17)",
    )
    ap.add_argument(
        "--events-only",
        action="store_true",
        help="only rebuild eeg_events for files that are already imported",
    )
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.e4_table):
        raise SystemExit("--e4-table must be a plain table name")

    files = sorted(Path(args.root).glob("*.mat"))
    if not files:
        raise SystemExit(f"no .mat files in {args.root}")

    if args.inspect:
        for p in files[:3]:
            print(f"=== {p.name}")
            for k, v in load_mat(p).items():
                describe(k, v, 1)
        return

    subjects = {}
    sp = Path(args.subjects)
    if sp.exists():
        subjects = load_subjects(sp)
    elif not args.no_subjects:
        raise SystemExit(
            f"{sp} not found. Pass --subjects <path to experiment subjects.xlsx>, "
            f"or --no-subjects to use the file-name date (00:00) as start time."
        )

    conn, ncols = None, 0
    if not args.dry_run:
        import pymysql

        conn = pymysql.connect(
            host=os.getenv("DB_HOST", "127.0.0.1"),
            port=int(os.getenv("DB_PORT", "3306")),
            user=os.getenv("DB_USER", "root"),
            password=os.getenv("DB_PASSWORD", ""),
            database=os.getenv("DB_NAME", "e4"),
            charset="utf8mb4",
        )
        with conn.cursor() as cur:
            cur.execute("SHOW COLUMNS FROM eeg_downsample")
            ncols = sum(1 for r in cur.fetchall() if re.fullmatch(r"ch\d+", r[0]))

    results = []  # (participant, status, notes)
    for p in files:
        try:
            info = process(p, subjects, args)
            results.append((info["pid"], info["status"], info["notes"]))
            if conn and not args.no_e4_start and not args.events_only:
                t0 = e4_start(conn, info["pid"], args.e4_table)
                if t0:
                    print(
                        f"  start {info['start']} ({info['src']}) -> {t0} (first {args.e4_table} row)"
                    )
                    info["start"], info["src"] = t0, args.e4_table
                else:
                    print(
                        f"  no {args.e4_table} rows for {info['pid']}; keeping the {info['src']} start"
                    )
            if conn:
                if args.events_only:
                    db_events_only(conn, info)
                else:
                    db_import(conn, info, args, ncols)
        except Exception as e:  # keep going on a bad file
            if conn:
                conn.rollback()
            print(f"{p.name}: FAILED ({e})")
            m = NAME_RE.match(p.name)
            results = [r for r in results if not (m and r[0] == m[2].zfill(3))]
            results.append((m[2].zfill(3) if m else p.name, "failed", [str(e)]))
    if conn:
        conn.close()
    print_summary(results, subjects)


if __name__ == "__main__":
    main()
