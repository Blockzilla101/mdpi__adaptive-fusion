"""Export every table of the database to zstd-compressed CSV files, in parallel.

Usage:
    uv run export_tables.py [--out export] [--workers 8] [--chunk-ids 5000000] [--level 6]
                            [--only e4_eda,subjects] [--overwrite]

Output: <out>/<table>.csv.zst   (header row = column names, rows ordered by id, UTF-8)

How it is parallelised
    Every table has an AUTO_INCREMENT primary key `id`. Each table is split into id ranges of
    --chunk-ids ids; a pool of --workers processes (own DB connection each; processes, not
    threads, because CSV formatting is CPU-bound and Python threads would share one core)
    exports and compresses the ranges independently, so one huge table uses all workers.
    The compressed pieces are then joined in id order into one file. Concatenated zstd frames
    are a valid zstd stream: `zstd -dc` and pandas read the result as one file. With the
    Python `zstandard` module use zstandard.open(...) or stream_reader(read_across_frames=True).

Resuming
    Finished pieces are kept in <out>/.parts/<table>/ until the table is assembled, so after a
    crash or Ctrl-C a re-run only redoes the missing pieces (keep --chunk-ids the same).
    --overwrite discards pieces and finished files and starts that table again.

Assumes nothing writes to the tables during the export (each worker reads its own snapshot).
CSV conventions: NULL = empty field, datetimes 'YYYY-MM-DD HH:MM:SS[.ffffff]', BLOBs as hex.
Connection settings: .env / env vars DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME.
"""

import argparse
import csv
import io
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import zstandard
from dotenv import load_dotenv

load_dotenv()

# Every table created by create_tables.py. Add new ones here.
TABLES = [
    # Empatica E4
    "e4_acc",
    "e4_bvp",
    "e4_eda",
    "e4_temp",
    "e4_hr",
    "e4_ibi",
    "e4_tags",
    # ECG
    "ecg_experiment_files",
    "ecg_experiment",
    "ecg_sleep_files",
    "ecg_sleep",
    # EEG
    "eeg_downsample_files",
    "eeg_downsample",
    "eeg_events",
    "eeg_video_segments",
    # Spreadsheets
    "subjects",
    "scale_erq",
    "scale_sds",
    "scale_poms",
    "scale_psqi",
    "scale_cesaf",
    "sleep_quality",
]


# ------------------------------------------------------------------ connections
def connect_mysql():
    """One streaming (unbuffered) connection; used by the main process and by every worker."""
    import pymysql

    return pymysql.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "e4"),
        charset="utf8mb4",
        cursorclass=pymysql.cursors.SSCursor,
        init_command="SET SESSION net_write_timeout=600",
    )


_FACTORY = None
_CONN = None


def _init_worker(factory):
    global _FACTORY, _CONN
    _FACTORY, _CONN = factory, None


def _conn():
    global _CONN
    if _CONN is None:
        _CONN = _FACTORY()
    return _CONN


def query(conn, sql):
    cur = conn.cursor()
    try:
        cur.execute(sql)
        return cur.fetchall(), [d[0] for d in cur.description]
    finally:
        cur.close()


# ------------------------------------------------------------------ one id range
def cell(v):
    if v is None:
        return ""
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v).hex()
    return v  # csv str()s numbers, datetimes and timedeltas (TIME columns)


def piece_name(lo, hi, rows=None):
    return f"{lo:020d}-{hi:020d}" + (f".{rows}.zst" if rows is not None else "")


def find_piece(partdir, lo, hi):
    found = list(partdir.glob(piece_name(lo, hi) + ".*.zst"))
    return found[0] if found else None


def export_range(job):
    """Worker: rows with lo <= id < hi -> a zstd frame (no header). Returns a result tuple."""
    table, idx, lo, hi, partdir, level, batch = job
    partdir = Path(partdir)
    tmp = partdir / (piece_name(lo, hi) + ".tmp")
    try:
        cur = _conn().cursor()
        cur.execute(
            f"SELECT * FROM `{table}` WHERE id >= {lo} AND id < {hi} ORDER BY id"
        )
        n = 0
        with open(tmp, "wb") as raw:
            with zstandard.ZstdCompressor(level=level).stream_writer(
                raw, closefd=False
            ) as zw:
                text = io.TextIOWrapper(zw, encoding="utf-8", newline="")
                w = csv.writer(text, lineterminator="\n")
                while True:
                    rows = cur.fetchmany(batch)
                    if not rows:
                        break
                    w.writerows([[cell(v) for v in r] for r in rows])
                    n += len(rows)
                text.flush()
                text.detach()
        cur.close()
        final = partdir / piece_name(lo, hi, n)
        tmp.replace(final)
        return table, idx, str(final), n, None
    except Exception as e:  # reported by the main process
        tmp.unlink(missing_ok=True)
        return table, idx, None, 0, repr(e)


# ------------------------------------------------------------------ whole export
def plan(conn, table, chunk):
    rows, _ = query(conn, f"SELECT MIN(id), MAX(id) FROM `{table}`")
    lo, hi = rows[0]
    if lo is None:
        return []  # empty table
    return [(a, min(a + chunk, hi + 1)) for a in range(lo, hi + 1, chunk)]


def assemble(conn, table, ranges, pieces, out, level):
    _, cols = query(conn, f"SELECT * FROM `{table}` LIMIT 0")
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\n").writerow(cols)
    final = out / f"{table}.csv.zst"
    tmp = final.with_name(final.name + ".part")
    with open(tmp, "wb") as f:
        f.write(zstandard.ZstdCompressor(level=level).compress(buf.getvalue().encode()))
        for i in range(len(ranges)):
            with open(pieces[i], "rb") as p:
                shutil.copyfileobj(p, f, 1 << 20)
    tmp.replace(final)
    return final


def run(factory, tables, out, level, batch, workers, chunk, overwrite):
    """Export `tables`; returns the number of failed tables."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    conn = factory()
    state, jobs, failed = {}, [], 0

    for t in tables:
        final = out / f"{t}.csv.zst"
        partdir = out / ".parts" / t
        if overwrite:
            final.unlink(missing_ok=True)
            shutil.rmtree(partdir, ignore_errors=True)
        elif final.exists():
            print(f"[{t}] skip: {final} exists (use --overwrite)")
            continue
        try:
            ranges = plan(conn, t, chunk)
        except Exception as e:
            print(f"[{t}] FAILED while planning ({e})")
            failed += 1
            continue
        partdir.mkdir(parents=True, exist_ok=True)
        for p in partdir.glob("*.tmp"):
            p.unlink()
        st = dict(ranges=ranges, pieces={}, rows=0, done=0, err=None, partdir=partdir)
        state[t] = st
        reused = 0
        for i, (lo, hi) in enumerate(ranges):
            old = find_piece(partdir, lo, hi)
            if old:
                st["pieces"][i] = str(old)
                st["rows"] += int(old.name.split(".")[-2])
                st["done"] += 1
                reused += 1
            else:
                jobs.append(
                    (
                        t,
                        i,
                        lo,
                        hi,
                        str(partdir),
                        level,
                        batch,
                        ranges[-1][1] - ranges[0][0],
                    )
                )
        print(
            f"[{t}] {len(ranges)} piece(s)"
            + (f", {reused} reused from an earlier run" if reused else "")
        )

    # biggest tables first so the long ones start early
    jobs.sort(key=lambda j: -j[7])
    jobs = [j[:7] for j in jobs]

    def finish(t):
        nonlocal failed
        st = state[t]
        if st["err"]:
            failed += 1
            print(
                f"[{t}] FAILED ({st['err']}); finished pieces kept in {st['partdir']} for a re-run"
            )
            return
        final = assemble(conn, t, st["ranges"], st["pieces"], out, level)
        shutil.rmtree(st["partdir"], ignore_errors=True)
        print(
            f"[{t}] {st['rows']:,} rows -> {final} ({final.stat().st_size / 1e6:.1f} MB)"
        )

    for t, st in state.items():  # tables fully reused or empty
        if st["done"] == len(st["ranges"]):
            finish(t)

    if jobs:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(factory,)
        ) as pool:
            futs = [pool.submit(export_range, j) for j in jobs]
            for fut in as_completed(futs):
                t, i, path, n, err = fut.result()
                st = state[t]
                if err:
                    st["err"] = st["err"] or err
                else:
                    st["pieces"][i] = path
                    st["rows"] += n
                st["done"] += 1
                if not err:
                    print(
                        f"[{t}] piece {st['done']}/{len(st['ranges'])} done ({n:,} rows)"
                    )
                if st["done"] == len(st["ranges"]):
                    finish(t)
    conn.close()
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", default="export", help="output directory (default: export)"
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 4, 8),
        help="parallel processes / DB connections (default: CPUs, max 8)",
    )
    ap.add_argument(
        "--chunk-ids",
        type=int,
        default=5_000_000,
        help="id range per piece (default 5,000,000)",
    )
    ap.add_argument("--level", type=int, default=8, help="zstd level 1-22 (default 6)")
    ap.add_argument("--only", help="comma-separated subset of the TABLES list")
    ap.add_argument(
        "--overwrite", action="store_true", help="redo tables that already exist"
    )
    ap.add_argument("--batch", type=int, default=50000, help="rows per fetch")
    args = ap.parse_args()

    tables = TABLES
    if args.only:
        tables = [t.strip() for t in args.only.split(",") if t.strip()]
        unknown = [t for t in tables if t not in TABLES]
        if unknown:
            sys.exit(f"not in the TABLES list: {', '.join(unknown)}")

    conn = connect_mysql()
    rows, _ = query(conn, "SHOW TABLES")
    existing = {r[0] for r in rows}
    conn.close()
    db = os.getenv("DB_NAME", "e4")
    extra = sorted(existing - set(TABLES))
    if extra and not args.only:
        print(
            f"NOTE: tables in '{db}' that are not in TABLES and will NOT be exported: "
            f"{', '.join(extra)}"
        )
    for t in tables:
        if t not in existing:
            print(f"[{t}] skip: table does not exist in '{db}'")
    tables = [t for t in tables if t in existing]

    failed = run(
        connect_mysql,
        tables,
        args.out,
        args.level,
        args.batch,
        args.workers,
        args.chunk_ids,
        args.overwrite,
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
