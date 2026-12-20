"""Build eeg_video_segments: the time range of every video / rest block in each EEG session.

Reads    eeg_events (decoded marks), eeg_downsample_files (fs, length), subjects (video order)
Writes   eeg_video_segments   (create it with the create_tables.py snippet first)

Event codes (event.txt):
    17  end of the 3 min eyes-closed rest      19  end of the 3 min eyes-open rest
    101..106  start of the neutral / fear / sad / happy / anger / disgust video
    20  end of each video                      21  end of the eyes-closed rest after each video

Segments produced per session (segment_type):
    rest_eyes_closed, rest_eyes_open   start = end marker - 180 s (derived: only the END is marked)
    video                              start marker 10x -> next 20
    recovery                           the rest after a video: end of video (20) -> next 21;
                                       carries the emotion of the video it followed
Ranges are half-open [start_sample, end_sample) in EEG sample indices of that file.

Missing end markers (many sessions only keep the video STARTS): each clip has a fixed length and
each recovery rest a fixed timer, so the script first measures them in the sessions that have
real markers (median per emotion) and then fills in the missing video / recovery ends of the
other sessions. Imputed ranges carry a note ('end imputed ...') and end_code NULL; filter them
out with  WHERE note IS NULL  if you only want measured marks. Nothing is imputed for emotions
whose clip length is not consistent across sessions (spread > --max-spread seconds).
Rest blocks are never imputed.

Usage:
    uv run build_eeg_segments.py [--dry-run] [--only 001,002] [--no-impute] [--max-spread 5]
Re-running rebuilds the rows of every processed file, so it is safe to repeat.
"""

import argparse
import os
from datetime import timedelta
from statistics import median

from dotenv import load_dotenv

load_dotenv()

EMOTION = {
    101: "neutral",
    102: "fear",
    103: "sad",
    104: "happy",
    105: "anger",
    106: "disgust",
}
REST_SECONDS = 180
COLS = [
    "timestamp",
    "participant_id",
    "file_id",
    "segment_type",
    "seq",
    "emotion",
    "start_sample",
    "end_sample",
    "n_samples",
    "end_time",
    "duration_s",
    "start_code",
    "end_code",
    "note",
]


def build_segments(events, fs, rest_seconds=REST_SECONDS, impute=None, n_total=None):
    """events: [(sample_index, code, timestamp)] sorted by sample.
    impute: None or {"video": {emotion: (seconds, n_sessions)}, "recovery": (seconds, n)}.
    n_total: recording length in samples (limits imputed ranges).
    Returns (segments, warnings); each segment is a dict with the COLS fields except
    participant_id / file_id."""
    segs, warns = [], []
    counts = {}
    open_video = None  # (sample, ts, code)
    open_rec = None  # (sample, ts, emotion, video_seq)

    def add(stype, start, end, st, et, emotion, scode, ecode, note=None, seq=None):
        counts[stype] = counts.get(stype, 0) + 1
        segs.append(
            dict(
                timestamp=st,
                segment_type=stype,
                seq=seq if seq is not None else counts[stype],
                emotion=emotion,
                start_sample=start,
                end_sample=end,
                n_samples=end - start,
                end_time=et,
                duration_s=(end - start) / fs,
                start_code=scode,
                end_code=ecode,
                note=note,
            )
        )

    def fill_recovery(rec, limit):
        """Impute a recovery rest [rec.start, rec.start + timer) that has no end marker."""
        s, ts, emotion, vseq = rec
        if impute and impute.get("recovery") and limit is not None:
            sec, n = impute["recovery"]
            e = s + round(sec * fs)
            if e <= limit:
                add(
                    "recovery",
                    s,
                    e,
                    ts,
                    ts + timedelta(seconds=sec),
                    emotion,
                    20,
                    None,
                    f"end imputed from median rest timer ({n} sessions)",
                    seq=vseq,
                )
                return
        warns.append(f"recovery after video {vseq} has no end marker; dropped")

    def fill_video(ov, limit):
        """Impute a video [start, start + clip length) that has no end marker, then its recovery."""
        s, ts, code = ov
        emo = EMOTION[code]
        if impute and emo in impute["video"] and limit is not None:
            sec, n = impute["video"][emo]
            e = s + round(sec * fs)
            if e <= limit:
                add(
                    "video",
                    s,
                    e,
                    ts,
                    ts + timedelta(seconds=sec),
                    emo,
                    code,
                    None,
                    f"end imputed from median {emo} clip length ({n} sessions)",
                )
                fill_recovery(
                    (e, ts + timedelta(seconds=sec), emo, counts["video"]), limit
                )
                return
            warns.append(
                f"video {emo} at sample {s}: imputed end would pass the next marker / "
                f"the end of the recording; dropped"
            )
            return
        warns.append(f"video start {code} at sample {s} has no end marker; dropped")

    for s, code, ts in events:
        if code in (17, 19):
            start, note = (
                s - round(rest_seconds * fs),
                "start derived from end marker - 180 s",
            )
            if start < 0:
                start, note = (
                    0,
                    "recording shorter than 180 s before the marker; start clipped to 0",
                )
            add(
                "rest_eyes_closed" if code == 17 else "rest_eyes_open",
                start,
                s,
                ts - timedelta(seconds=(s - start) / fs),
                ts,
                None,
                None,
                code,
                note,
            )
        elif code in EMOTION:
            if open_video:
                fill_video(open_video, s)
                open_video = None
            if open_rec:
                fill_recovery(open_rec, s)
                open_rec = None
            open_video = (s, ts, code)
        elif code == 20:
            if not open_video:
                warns.append(
                    f"end-of-video marker at sample {s} without a start; ignored"
                )
                continue
            add(
                "video",
                open_video[0],
                s,
                open_video[1],
                ts,
                EMOTION[open_video[2]],
                open_video[2],
                20,
            )
            open_rec = (s, ts, EMOTION[open_video[2]], counts["video"])
            open_video = None
        elif code == 21:
            if not open_rec:
                warns.append(
                    f"end-of-recovery marker at sample {s} without a preceding video; "
                    f"ignored"
                )
                continue
            add(
                "recovery",
                open_rec[0],
                s,
                open_rec[1],
                ts,
                open_rec[2],
                20,
                21,
                seq=open_rec[3],
            )
            open_rec = None
    if open_video:
        fill_video(open_video, n_total)
    if open_rec:
        fill_recovery(open_rec, n_total)
    return segs, warns


def learn_durations(all_segments, max_spread):
    """Median clip length per emotion and recovery timer from MEASURED segments only
    (both markers real). Returns (impute dict, report lines)."""
    vid, rec = {}, []
    for segs in all_segments:
        for s in segs:
            if s["note"] is not None:
                continue
            if s["segment_type"] == "video" and s["end_code"] == 20:
                vid.setdefault(s["emotion"], []).append(s["duration_s"])
            elif s["segment_type"] == "recovery" and s["end_code"] == 21:
                rec.append(s["duration_s"])
    impute, lines = {"video": {}, "recovery": None}, []
    for emo in ("neutral", "fear", "sad", "happy", "anger", "disgust"):
        d = vid.get(emo, [])
        if len(d) < 5:
            lines.append(f"  {emo:8s}: only {len(d)} measured clip(s); not imputed")
            continue
        m, spread = median(d), max(d) - min(d)
        ok = spread <= max_spread
        lines.append(
            f"  {emo:8s}: {len(d):3d} clips, median {m:6.1f} s, min {min(d):6.1f}, "
            f"max {max(d):6.1f}"
            + (
                ""
                if ok
                else f"  -> spread {spread:.1f} s > " f"{max_spread:g} s, NOT imputed"
            )
        )
        if ok:
            impute["video"][emo] = (m, len(d))
    if len(rec) >= 5:
        m, spread = median(rec), max(rec) - min(rec)
        ok = spread <= max_spread
        lines.append(
            f"  recovery: {len(rec):3d} rests, median {m:6.1f} s, min {min(rec):6.1f}, "
            f"max {max(rec):6.1f}"
            + ("" if ok else f"  -> spread {spread:.1f} s, " f"NOT imputed")
        )
        if ok:
            impute["recovery"] = (m, len(rec))
    else:
        lines.append(f"  recovery: only {len(rec)} measured rest(s); not imputed")
    return impute, lines


def check_session(pid, segs, order):
    """Warnings about completeness and agreement with the order in the subjects sheet."""
    w = []
    n = {
        t: sum(1 for s in segs if s["segment_type"] == t)
        for t in ("rest_eyes_closed", "rest_eyes_open", "video", "recovery")
    }
    if n["video"] != 6:
        w.append(f"{n['video']} videos found (expected 6)")
    if n["recovery"] != 6:
        w.append(f"{n['recovery']} recovery rests found (expected 6)")
    if n["rest_eyes_closed"] != 1 or n["rest_eyes_open"] != 1:
        w.append(
            f"rest blocks: {n['rest_eyes_closed']} eyes-closed / {n['rest_eyes_open']} "
            f"eyes-open (expected 1 / 1)"
        )
    got = [s["emotion"] for s in segs if s["segment_type"] == "video"]
    if order and all(order) and got != list(order):
        w.append(
            f"video order differs from subjects sheet: sheet {list(order)}, EEG {got}"
        )
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", help="comma-separated participant ids")
    ap.add_argument(
        "--no-impute", action="store_true", help="never fill in missing ends"
    )
    ap.add_argument(
        "--max-spread",
        type=float,
        default=5.0,
        help="max (max-min) of a measured clip length in seconds to trust it (default 5)",
    )
    args = ap.parse_args()

    import pymysql

    conn = pymysql.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "e4"),
        charset="utf8mb4",
    )
    only = {p.strip().zfill(3) for p in args.only.split(",")} if args.only else None

    with conn.cursor() as cur:
        cur.execute(
            "SELECT f.id, f.participant_id, f.fs, f.n_samples, s.video_1, s.video_2, "
            "s.video_3, s.video_4, s.video_5, s.video_6 FROM eeg_downsample_files f "
            "LEFT JOIN subjects s ON s.participant_id = f.participant_id "
            "ORDER BY f.participant_id, f.id"
        )
        files = cur.fetchall()

    # pass 1: measured segments of ALL sessions (also those not in --only) -> clip lengths
    events_of, measured = {}, []
    for fid, pid, fs, n_total, *order in files:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT sample_index, code, `timestamp` FROM eeg_events "
                "WHERE file_id = %s ORDER BY sample_index",
                (fid,),
            )
            events_of[fid] = [
                e for e in cur.fetchall() if e[1] in (17, 19, 20, 21) or e[1] in EMOTION
            ]
        measured.append(build_segments(events_of[fid], fs)[0])
    impute = None
    if not args.no_impute:
        impute, lines = learn_durations(measured, args.max_spread)
        print("Measured clip lengths (from sessions with real markers):")
        print("\n".join(lines) + "\n")

    # pass 2: final segments
    total, problems, imputed_sessions = 0, 0, 0
    for fid, pid, fs, n_total, *order in files:
        if only and pid not in only:
            continue
        segs, warns = build_segments(events_of[fid], fs, impute=impute, n_total=n_total)
        warns += check_session(pid, segs, order)
        total += len(segs)
        problems += bool(warns)
        n_imp = sum(
            1 for s in segs if s["note"] and s["note"].startswith("end imputed")
        )
        imputed_sessions += bool(n_imp)
        vids = " ".join(
            f"{s['emotion']}[{s['duration_s']:.0f}s{'*' if s['note'] else ''}]"
            for s in segs
            if s["segment_type"] == "video"
        )
        print(f"[{pid}] {len(segs)} segments ({n_imp} imputed); videos: {vids or '-'}")
        for w in warns:
            print(f"  WARNING {w}")
        if args.dry_run:
            continue
        with conn.cursor() as cur:
            cur.execute("DELETE FROM eeg_video_segments WHERE file_id = %s", (fid,))
            if segs:
                cur.executemany(
                    f"INSERT INTO eeg_video_segments ({', '.join('`%s`' % c for c in COLS)}) "
                    f"VALUES ({', '.join(['%s'] * len(COLS))})",
                    [
                        tuple(
                            {**s, "participant_id": pid, "file_id": fid}[c]
                            for c in COLS
                        )
                        for s in segs
                    ],
                )
        conn.commit()
    print(
        f"\n{total} segments; {imputed_sessions} session(s) use imputed ends (marked *); "
        f"{problems} session(s) with warnings"
        + (" (dry run, nothing written)" if args.dry_run else "")
    )
    conn.close()


if __name__ == "__main__":
    main()
