"""Import Empatica E4 CSV exports into MariaDB.

Layout expected: <root>/<participant>/{ACC,BVP,EDA,TEMP,HR,IBI,tags}.csv

Usage:
    uv run import_e4.py [extracted/E4] [--replace] [--batch 20000]

Run create_tables.py first. --replace deletes a participant's existing rows
in each table before inserting, so re-runs don't duplicate data.
Connection settings: DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME.
"""

import argparse
import csv
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pymysql
from dotenv import load_dotenv

load_dotenv()

EPOCH = datetime(1970, 1, 1)  # naive, treated as UTC


def to_dt(us: int) -> datetime:
    return EPOCH + timedelta(microseconds=us)


def read_rows(path: Path):
    with path.open(newline="") as f:
        return [r for r in csv.reader(f) if r and any(c.strip() for c in r)]


def start_us(row) -> int:
    return round(float(row[0]) * 1_000_000)


def fixed_rate(path, ncols):
    """Yield tuples (datetime, *values) for header+rate style files."""
    rows = read_rows(path)
    if len(rows) < 3:
        return
    t0 = start_us(rows[0])
    rate = float(rows[1][0])
    for i, r in enumerate(rows[2:]):
        ts = to_dt(t0 + round(i * 1_000_000 / rate))
        yield (ts, *[float(v) for v in r[:ncols]])


def acc_rows(path):
    # Columns are x, y, z in 1/64 g, stored as integers
    for ts, x, y, z in fixed_rate(path, 3):
        yield ts, int(x), int(y), int(z)


def ibi_rows(path):
    rows = read_rows(path)
    if not rows:
        return
    t0 = start_us(rows[0])  # first row: start time, "IBI"
    for r in rows[1:]:
        yield to_dt(t0 + round(float(r[0]) * 1_000_000)), float(r[1])


def tag_rows(path):
    for r in read_rows(path):
        yield (to_dt(round(float(r[0]) * 1_000_000)), None)


# file name -> (table, insert columns, row generator)
SPECS = {
    "ACC.csv": ("e4_acc", ["acc_x", "acc_y", "acc_z"], acc_rows),
    "BVP.csv": ("e4_bvp", ["bvp"], lambda p: fixed_rate(p, 1)),
    "EDA.csv": ("e4_eda", ["eda"], lambda p: fixed_rate(p, 1)),
    "TEMP.csv": ("e4_temp", ["temp"], lambda p: fixed_rate(p, 1)),
    "HR.csv": ("e4_hr", ["hr"], lambda p: fixed_rate(p, 1)),
    "IBI.csv": ("e4_ibi", ["ibi"], ibi_rows),
    "tags.csv": ("e4_tags", ["note"], tag_rows),
}


def flush(conn, cur, sql, buf):
    if buf:
        cur.executemany(sql, buf)
        conn.commit()
        buf.clear()


def import_file(conn, participant, path, spec, batch, replace):
    table, cols, gen = spec
    sql = (
        f"INSERT INTO {table} (`timestamp`, participant_id, {', '.join(cols)}) "
        f"VALUES (%s, %s, {', '.join(['%s'] * len(cols))})"
    )
    n = 0
    buf = []
    with conn.cursor() as cur:
        if replace:
            cur.execute(
                f"DELETE FROM {table} WHERE participant_id = %s", (participant,)
            )
        for row in gen(path):
            buf.append((row[0], participant, *row[1:]))
            if len(buf) >= batch:
                n += len(buf)
                flush(conn, cur, sql, buf)
        n += len(buf)
        flush(conn, cur, sql, buf)
    conn.commit()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="extracted/E4")
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--batch", type=int, default=20000)
    args = ap.parse_args()

    conn = pymysql.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "e4"),
        charset="utf8mb4",
    )
    root = Path(args.root)
    for pdir in sorted(p for p in root.iterdir() if p.is_dir()):
        participant = pdir.name
        for fname, spec in SPECS.items():
            path = pdir / fname
            if not path.exists():
                print(f"[{participant}] skip {fname} (missing)")
                continue
            try:
                n = import_file(conn, participant, path, spec, args.batch, args.replace)
                print(f"[{participant}] {fname}: {n} rows -> {spec[0]}")
            except Exception as e:  # keep going on a bad file
                conn.rollback()
                print(f"[{participant}] {fname}: FAILED ({e})")
    conn.close()


if __name__ == "__main__":
    main()
