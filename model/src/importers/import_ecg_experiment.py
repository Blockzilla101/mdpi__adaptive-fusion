"""Import AECG-100A ECG_experiment .bin recordings into MariaDB.

File layout (reverse-engineered from readbindata.m):
    528-byte header | uint16 little-endian samples | 208-byte trailer
File name:  <start YYYYMMDDHHMMSS>-<stop YYYYMMDDHHMMSS[mmm]>.bin

Usage:
    uv run import_ecg_experiment.py [extracted/ECG_experiment] [options]

    --dry-run        parse and print a summary, no database access
    --replace        re-import files that are already in the database
    --fs 512         nominal sampling rate (Hz)
    --utc-offset 8   hours to subtract from the file-name times to get UTC. The recorder
                     writes local time (UTC+8), so the default is 8: timestamps are stored
                     in UTC, like the E4 tables. Use --utc-offset 0 to keep file-name times.
    --participant X  force one participant_id (default: first sub-folder
                     under the root, or "unknown" for files directly in it)

Run create_tables.py first. Connection settings come from .env / env vars:
DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME.
"""

import argparse
import os
import re
import struct
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

HEADER_BYTES = 528
TRAILER_BYTES = 208
NAME_RE = re.compile(r"^(\d{14})(\d{1,3})?-(\d{14})(\d{1,3})?$")


def parse_name(stem: str, utc_offset_h: float):
    m = NAME_RE.match(stem)
    if not m:
        raise ValueError(
            f"unexpected file name '{stem}' (want <14 digits>-<14-17 digits (ms part 1-3 digits)>)"
        )

    def mk(base, ms):
        dt = datetime.strptime(base, "%Y%m%d%H%M%S")
        if ms:
            dt += timedelta(milliseconds=int(ms))
        return dt - timedelta(hours=utc_offset_h)

    return mk(m[1], m[2]), mk(m[3], m[4])


def read_bin(path: Path):
    raw = path.read_bytes()
    if len(raw) < HEADER_BYTES + TRAILER_BYTES:
        raise ValueError("file smaller than header + trailer")
    payload = raw[HEADER_BYTES : len(raw) - TRAILER_BYTES]
    n = len(payload) // 2  # a dangling odd byte is ignored, as in the MATLAB code
    samples = struct.unpack(f"<{n}H", payload[: 2 * n])
    return raw[:HEADER_BYTES], raw[-TRAILER_BYTES:], samples


def sample_rows(start, fs, participant, file_id, samples):
    for i, v in enumerate(samples):
        yield (
            start + timedelta(microseconds=round(i * 1_000_000 / fs)),
            participant,
            file_id,
            v,
        )


def participant_of(path: Path, root: Path, override):
    if override:
        return override
    parts = path.relative_to(root).parts
    return parts[0] if len(parts) > 1 else "unknown"


def summarize(path, participant, start, stop, samples, fs):
    n = len(samples)
    dur = (stop - start).total_seconds()
    est = n / dur if dur > 0 else float("nan")
    print(
        f"[{participant}] {path.name}: {n} samples, {start} -> {stop}, "
        f"effective rate {est:.1f} Hz"
    )
    if not dur > 0 or abs(est - fs) / fs > 0.02:
        print(
            f"  WARNING: effective rate differs from nominal {fs} Hz "
            f"(or duration <= 0); check --fs / file name times"
        )
    if n and max(samples) > 4095:
        print(f"  WARNING: max value {max(samples)} exceeds 12-bit range")
    return est


def import_file(conn, path, participant, args):
    start, stop = parse_name(path.stem, args.utc_offset)
    header, trailer, samples = read_bin(path)
    summarize(path, participant, start, stop, samples, args.fs)

    with conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM ecg_experiment_files "
            "WHERE participant_id = %s AND file_name = %s",
            (participant, path.name),
        )
        existing = cur.fetchone()
        if existing:
            if not args.replace:
                print("  skipped (already imported; use --replace)")
                return
            cur.execute("DELETE FROM ecg_experiment WHERE file_id = %s", (existing[0],))
            cur.execute(
                "DELETE FROM ecg_experiment_files WHERE id = %s", (existing[0],)
            )

        cur.execute(
            "INSERT INTO ecg_experiment_files "
            "(`timestamp`, participant_id, file_name, stop_time, fs, n_samples, header, trailer) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            (
                start,
                participant,
                path.name,
                stop,
                args.fs,
                len(samples),
                header,
                trailer,
            ),
        )
        file_id = cur.lastrowid

        sql = (
            "INSERT INTO ecg_experiment (`timestamp`, participant_id, file_id, ecg) "
            "VALUES (%s, %s, %s, %s)"
        )
        buf = []
        for row in sample_rows(start, args.fs, participant, file_id, samples):
            buf.append(row)
            if len(buf) >= args.batch:
                cur.executemany(sql, buf)
                conn.commit()  # commit per batch: RocksDB holds an open transaction in RAM
                buf.clear()
        if buf:
            cur.executemany(sql, buf)
            conn.commit()  # commit per batch: RocksDB holds an open transaction in RAM
    conn.commit()
    print(f"  imported {len(samples)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="extracted/ECG_experiment")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--fs", type=float, default=512)
    ap.add_argument(
        "--utc-offset",
        type=float,
        default=8.0,
        help="hours subtracted from the file-name times to get UTC (default 8)",
    )
    ap.add_argument("--participant")
    ap.add_argument("--batch", type=int, default=20000)
    args = ap.parse_args()

    root = Path(args.root)
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".bin"
    )
    if not files:
        raise SystemExit(f"no .bin files under {root}")

    conn = None
    if not args.dry_run:
        import pymysql  # imported here so --dry-run works without a DB driver

        conn = pymysql.connect(
            host=os.getenv("DB_HOST", "127.0.0.1"),
            port=int(os.getenv("DB_PORT", "3306")),
            user=os.getenv("DB_USER", "root"),
            password=os.getenv("DB_PASSWORD", ""),
            database=os.getenv("DB_NAME", "e4"),
            charset="utf8mb4",
        )

    for path in files:
        participant = participant_of(path, root, args.participant)
        try:
            if args.dry_run:
                start, stop = parse_name(path.stem, args.utc_offset)
                _, _, samples = read_bin(path)
                summarize(path, participant, start, stop, samples, args.fs)
                if samples:
                    print(
                        f"  min={min(samples)} max={max(samples)} first={list(samples[:5])}"
                    )
            else:
                import_file(conn, path, participant, args)
        except Exception as e:  # keep going on a bad file
            if conn:
                conn.rollback()
            print(f"[{participant}] {path.name}: FAILED ({e})")

    if conn:
        conn.close()


if __name__ == "__main__":
    main()
