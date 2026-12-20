"""Import the ECSMP spreadsheets into MariaDB.

Reads (default root ./extracted):
    experiment subjects.xlsx  sheet 'experiment'     -> subjects
    scale.xlsx                sheets ERQ, SDS, POMS, PSQI, CESAF
                                                     -> scale_erq, scale_sds, scale_poms,
                                                        scale_psqi, scale_cesaf
    sleep quality.xlsx        sheet 'sleep quality'  -> sleep_quality
(The 'sleep' sheet of experiment subjects.xlsx is a subset of sleep quality.xlsx, so it is skipped.)

Every table has timestamp + participant_id first (see create_tables.py). timestamp is the sheet's
Date (session / questionnaire time); for sleep_quality it is the fall-asleep time.
Rows without a usable timestamp (e.g. unfinished sleep recordings) are skipped and listed.
The trailing 'mean' / 'std' rows are ignored.

Usage:
    uv run import_xlsx.py [extracted] [--dry-run] [--replace] [--utc-offset 8]
Connection settings: .env / env vars DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME.
"""

import argparse
import os
import re
from datetime import datetime, time, timedelta
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


# ------------------------------------------------------------------ converters
def txt(x):
    s = None if x is None else str(x).strip()
    return s or None


def vid(x):  # "'neutral'" -> neutral
    s = txt(x)
    return s.strip("'").strip() or None if s else None


def num(x):
    if x is None or (isinstance(x, str) and not x.strip()):
        return None
    v = float(x)
    return int(v) if v.is_integer() else v


def ival(x):
    v = num(x)
    if isinstance(v, float):
        raise ValueError("not an integer")
    return v


def dbl(x):
    v = num(x)
    return None if v is None else float(v)


def dt(x):
    if isinstance(x, datetime):
        return x
    if isinstance(x, str):
        for fmt in (
            "%Y/%m/%d %H:%M:%S",
            "%Y/%m/%d %H:%M",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
        ):
            try:
                return datetime.strptime(x.strip(), fmt)
            except ValueError:
                pass
        raise ValueError("unrecognised date")
    if x is None:
        return None
    raise ValueError("unrecognised date")


def tm(x):
    if x is None or x == "":
        return None
    if isinstance(x, datetime):
        return x.time()
    if isinstance(x, time):
        return x
    if isinstance(x, str):
        return datetime.strptime(x.strip(), "%H:%M").time()
    raise ValueError("unrecognised time")


def hours(x):  # 07:00 (time) or 7 / 7.5 -> hours as float
    if isinstance(x, time):
        return x.hour + x.minute / 60 + x.second / 3600
    if isinstance(x, datetime):
        return x.hour + x.minute / 60
    v = num(x)
    return None if v is None else float(v)


# ------------------------------------------------------------------ table specs
def at(start, pairs):
    return [(n, start + i, c) for i, (n, c) in enumerate(pairs)]


def items(prefix, n, conv=ival):
    return [(f"{prefix}{i}", conv) for i in range(1, n + 1)]


EMOTIONS = ("neutral", "fear", "sad", "happy", "anger", "disgust")
COMPLETE = [("complete", 3, txt)]

SPECS = [
    dict(
        table="subjects",
        file="experiment subjects.xlsx",
        sheet="experiment",
        first=2,
        ts=6,
        cols=[
            ("sex", 1, txt),
            ("age", 2, ival),
            ("eeg_complete", 3, txt),
            ("e4_complete", 4, txt),
            ("ecg_complete", 5, txt),
        ]
        + at(7, [(f"video_{i}", vid) for i in range(1, 7)])
        + [("experiment_order", 13, ival), ("remarks", 14, txt)],
    ),
    dict(
        table="scale_erq",
        file="scale.xlsx",
        sheet="ERQ",
        first=2,
        ts=4,
        cols=COMPLETE
        + at(5, items("q", 10) + [("es_score", ival), ("cr_score", ival)]),
    ),
    dict(
        table="scale_sds",
        file="scale.xlsx",
        sheet="SDS",
        first=2,
        ts=4,
        cols=COMPLETE + at(5, items("q", 20) + [("sds_score", dbl)]),
    ),
    dict(
        table="scale_poms",
        file="scale.xlsx",
        sheet="POMS",
        first=2,
        ts=4,
        cols=COMPLETE
        + at(
            5,
            items("q", 40)
            + [
                (n, ival)
                for n in (
                    "tension",
                    "anger",
                    "fatigue",
                    "depression",
                    "vigor",
                    "confusion",
                    "esteem",
                    "tmd",
                )
            ],
        ),
    ),
    dict(
        table="scale_psqi",
        file="scale.xlsx",
        sheet="PSQI",
        first=2,
        ts=4,
        cols=COMPLETE
        + at(
            5,
            [
                ("q1_bedtime", tm),
                ("q2_latency_min", ival),
                ("q3_waketime", tm),
                ("q4_sleep_hours", hours),
            ]
            + [(f"q5{c}", ival) for c in "abcdefghij"]
            + [("q5j_reason", txt)]
            + [(f"q{i}", ival) for i in (6, 7, 8, 9)]
            + [
                ("a_sleep_quality", ival),
                ("b_sleep_latency", ival),
                ("c_sleep_duration", ival),
                ("d_sleep_efficiency", ival),
                ("e_sleep_disorders", ival),
                ("f_hypnotic", ival),
                ("g_daytime_dysfunction", ival),
                ("psqi", ival),
            ],
        ),
    ),
    # two header rows; video k = k-th video watched, emotion = the rating scale
    dict(
        table="scale_cesaf",
        file="scale.xlsx",
        sheet="CESAF",
        first=3,
        ts=4,
        cols=COMPLETE
        + at(
            5,
            [(f"v{k}_{e}", ival) for k in range(1, 7) for e in EMOTIONS]
            + [("fatigue", ival)]
            + [(f"order_{i}", txt) for i in range(1, 7)],
        ),
    ),
    dict(
        table="sleep_quality",
        file="sleep quality.xlsx",
        sheet="sleep quality",
        first=2,
        ts=4,
        cols=[
            ("ecg_complete", 3, txt),
            ("wake_time", 5, dt),
            ("signal_quality", 6, txt),
            ("data_collection_h", 7, dbl),
            ("time_in_bed_h", 8, dbl),
            ("sleep_duration_h", 9, dbl),
            ("deep_sleep_h", 10, dbl),
            ("light_sleep_h", 11, dbl),
            ("rem_h", 12, dbl),
            ("wake_h", 13, dbl),
            ("deep_sleep_onset_min", 14, dbl),
            ("sleep_efficiency", 15, dbl),
            ("apnea_index", 16, dbl),
            ("apnea_type", 17, txt),
            ("remarks", 18, txt),
        ],
    ),
]


# ------------------------------------------------------------------ parsing
def read_spec(wb, spec, offset):
    """-> (rows, skipped_ids, warnings); rows = [(timestamp, pid, *values)]"""
    ws = wb[spec["sheet"]]
    need = max(spec["ts"], *(c[1] for c in spec["cols"])) + 1
    first = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
    if len(first) < need:
        raise ValueError(
            f"sheet '{spec['sheet']}' has {len(first)} columns, expected at least {need}"
        )
    shift = timedelta(hours=offset)
    rows, skipped, warns = [], [], []
    for r in ws.iter_rows(min_row=spec["first"], values_only=True):
        r = tuple(r) + (None,) * (need - len(r))
        if r[0] is None or not re.fullmatch(r"\d+", str(r[0]).strip()):
            continue  # blank rows and the 'mean' / 'std' summary rows
        pid = str(r[0]).strip().zfill(3)
        try:
            ts = dt(r[spec["ts"]])
        except ValueError:
            ts = None
        if ts is None:
            skipped.append(pid)
            continue
        vals = []
        for name, idx, conv in spec["cols"]:
            try:
                v = conv(r[idx])
            except (ValueError, TypeError) as e:
                warns.append(f"{pid}.{name}: cannot convert {r[idx]!r} ({e}) -> NULL")
                v = None
            if conv is dt and v is not None:
                v -= shift
            vals.append(v)
        rows.append((ts - shift, pid, *vals))
    return rows, skipped, warns


def import_table(conn, spec, rows, replace):
    table = spec["table"]
    names = [c[0] for c in spec["cols"]]
    sql = (
        f"INSERT INTO {table} (`timestamp`, participant_id, {', '.join(names)}) "
        f"VALUES (%s, %s, {', '.join(['%s'] * len(names))})"
    )
    with conn.cursor() as cur:
        cur.execute(f"SELECT participant_id FROM {table}")
        have = {r[0] for r in cur.fetchall()}
        todo = []
        for row in rows:
            if row[1] in have:
                if not replace:
                    continue
                cur.execute(f"DELETE FROM {table} WHERE participant_id = %s", (row[1],))
            todo.append(row)
        if todo:
            cur.executemany(sql, todo)
    conn.commit()
    return len(todo), len(rows) - len(todo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="extracted")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--utc-offset", type=float, default=0.0)
    args = ap.parse_args()

    import openpyxl

    root = Path(args.root)
    conn = None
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

    books = {}
    for spec in SPECS:
        f = root / spec["file"]
        if not f.exists():
            print(f"[{spec['table']}] skip: {f} not found")
            continue
        try:
            if f not in books:
                books[f] = openpyxl.load_workbook(f, data_only=True, read_only=True)
            rows, skipped, warns = read_spec(books[f], spec, args.utc_offset)
            msg = f"[{spec['table']}] {spec['file']}:{spec['sheet']} -> {len(rows)} usable rows"
            if skipped:
                msg += (
                    f", {len(skipped)} skipped without a timestamp ({', '.join(skipped[:8])}"
                    + (", ..." if len(skipped) > 8 else "")
                    + ")"
                )
            print(msg)
            for w in warns[:15]:
                print(f"  WARNING {w}")
            if len(warns) > 15:
                print(f"  ... {len(warns) - 15} more warnings")
            if args.dry_run:
                if rows:
                    print(
                        "  first row:",
                        dict(
                            zip(
                                ["timestamp", "participant_id"]
                                + [c[0] for c in spec["cols"]],
                                rows[0],
                            )
                        ),
                    )
            else:
                done, kept = import_table(conn, spec, rows, args.replace)
                print(
                    f"  inserted {done}"
                    + (f", left {kept} existing (use --replace)" if kept else "")
                )
        except Exception as e:
            if conn:
                conn.rollback()
            print(f"[{spec['table']}] FAILED ({e})")
    if conn:
        conn.close()


if __name__ == "__main__":
    main()
