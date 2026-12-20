#!/usr/bin/env python3
"""Estimate EEG-to-E4 tag-clock offsets per EEG recording file; never modifies timestamps.

The database stores EEG trigger sample indices in ``eeg_events`` and trusted E4 tag timestamps in
``e4_tags``. For every row in ``eeg_downsample_files``, this script reconstructs EEG event times as
file_start + sample_index / sample_rate, then searches for the constant shift that best matches the
E4 tag sequence. ECG-file and E4-BVP recording spans are also recorded as session-plausibility checks.

Output correction definition:
    eeg_timestamp_correction_seconds = median(t_e4_tag - t_eeg_downsample_event) over matched events

Positive values mean this correction would be added to the EEG-downsample-derived times. It is a
diagnostic candidate only; the script never applies it.

Run from the project root, next to ``src/visualize_data.py``:
    uv run python src/find_session_offsets.py --out offset.json
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import visualize_data as viz  # noqa: E402


def utc_seconds(value):
    """Convert a database datetime to epoch seconds without host-local timezone dependence."""
    dt = viz.ts_of(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp()


def monotone_matches(eeg_times, e4_times, offset_s, tolerance_s):
    """Greedy nearest one-to-one matching while preserving event order."""
    eeg_times = np.asarray(eeg_times, dtype=float)
    e4_times = np.asarray(e4_times, dtype=float)
    i = j = 0
    pairs = []
    while i < len(eeg_times) and j < len(e4_times):
        target = eeg_times[i] + offset_s
        lo = max(j, int(np.searchsorted(e4_times, target - tolerance_s, side="left")))
        hi = int(np.searchsorted(e4_times, target + tolerance_s, side="right"))
        if lo >= hi:
            if j < len(e4_times) and e4_times[j] < target - tolerance_s:
                j = max(j + 1, lo)
            else:
                i += 1
            continue
        options = np.arange(lo, hi)
        k = int(options[np.argmin(np.abs(e4_times[options] - target))])
        pairs.append((i, k))
        i += 1
        j = k + 1
    return pairs


def _score(eeg_times, e4_times, offset_s, tolerance_s):
    pairs = monotone_matches(eeg_times, e4_times, offset_s, tolerance_s)
    if not pairs:
        return (0, float("inf"), float("inf")), pairs, np.asarray([])
    residuals = np.asarray(
        [e4_times[j] - eeg_times[i] - offset_s for i, j in pairs], dtype=float
    )
    score = (len(pairs), float(np.median(np.abs(residuals))), float(np.sum(np.abs(residuals))))
    return score, pairs, residuals


def overlap_fraction(start_s, duration_s, span):
    """Fraction of an EEG session interval overlapping a trusted reference recording span."""
    if not span or duration_s <= 0:
        return None
    lo, hi = span
    if hi <= lo:
        return None
    overlap = max(0.0, min(start_s + duration_s, hi) - max(start_s, lo))
    return float(overlap / duration_s)


def estimate_offset(
    eeg_times,
    e4_times,
    tolerance_s=2.0,
    max_abs_offset_s=24 * 3600,
    session_start_s=None,
    duration_s=None,
    reference_spans=None,
):
    """Find the EEG timestamp correction most supported by shared events and trusted spans.

    Candidate offsets are generated from all E4-tag / EEG-event differences. Event sequence
    match count and residuals are primary; overlap with trusted ECG/E4 recording-file spans breaks
    otherwise equivalent candidates. Span overlap alone is not treated as evidence of an offset.
    """
    eeg = np.asarray(eeg_times, dtype=float)
    e4 = np.asarray(e4_times, dtype=float)
    eeg = np.sort(eeg[np.isfinite(eeg)])
    e4 = np.sort(e4[np.isfinite(e4)])
    if not len(eeg) or not len(e4):
        return None

    differences = e4[:, None] - eeg[None, :]
    differences = differences[np.isfinite(differences)]
    differences = differences[np.abs(differences) <= max_abs_offset_s]
    if not len(differences):
        return None
    # Rounding prevents near-identical floating-point hypotheses from being evaluated repeatedly.
    candidates = np.unique(np.round(differences, 3))

    reference_spans = reference_spans or []
    best_offset = None
    best_score = None
    best_pairs = []
    for candidate in candidates:
        score, pairs, _ = _score(eeg, e4, float(candidate), tolerance_s)
        overlap_scores = [
            overlap_fraction(session_start_s + float(candidate), duration_s, span)
            for _, span in reference_spans
        ] if session_start_s is not None and duration_s is not None else []
        overlap_scores = [x for x in overlap_scores if x is not None]
        span_score = max(overlap_scores) if overlap_scores else -1.0
        key = (score[0], -score[1], span_score, -score[2])
        if best_score is None or key > best_score:
            best_offset, best_score, best_pairs = float(candidate), key, pairs
    if not best_pairs:
        return None

    # Re-estimate from the matched event differences, rejecting outliers via the median.
    for _ in range(4):
        refined = float(np.median([e4[j] - eeg[i] for i, j in best_pairs]))
        _, pairs, _ = _score(eeg, e4, refined, tolerance_s)
        if not pairs:
            break
        if abs(refined - best_offset) < 1e-6 and pairs == best_pairs:
            best_offset = refined
            best_pairs = pairs
            break
        best_offset, best_pairs = refined, pairs

    score, best_pairs, residuals = _score(eeg, e4, best_offset, tolerance_s)
    match_records = [
        {
            "eeg_event_index": int(i),
            "e4_tag_index": int(j),
            "eeg_downsample_event_time_utc": datetime.fromtimestamp(float(eeg[i]), timezone.utc).isoformat(),
            "e4_tag_utc": datetime.fromtimestamp(float(e4[j]), timezone.utc).isoformat(),
            "e4_minus_eeg_residual_ms": float((e4[j] - eeg[i] - best_offset) * 1000.0),
        }
        for i, j in best_pairs
    ]
    delta = np.asarray([e4[j] - eeg[i] for i, j in best_pairs], dtype=float)
    reference_overlap = {}
    if session_start_s is not None and duration_s is not None:
        for name, span in reference_spans:
            reference_overlap[name] = {
                "before_correction_fraction": overlap_fraction(session_start_s, duration_s, span),
                "after_candidate_correction_fraction": overlap_fraction(
                    session_start_s + best_offset, duration_s, span
                ),
            }
    drift_ms_per_hour = None
    drift_ppm = None
    if len(best_pairs) >= 3 and np.ptp(eeg[[i for i, _ in best_pairs]]) > 0:
        x = eeg[[i for i, _ in best_pairs]] - eeg[[i for i, _ in best_pairs]][0]
        slope = float(np.polyfit(x, delta, 1)[0])  # seconds of offset drift per second of record
        drift_ms_per_hour = slope * 3_600_000.0
        drift_ppm = slope * 1_000_000.0

    return {
        "eeg_timestamp_correction_seconds": best_offset,
        "eeg_timestamp_correction_milliseconds": best_offset * 1000.0,
        "e4_minus_raw_eeg_time_seconds": best_offset,
        "matched_events": int(len(best_pairs)),
        "eeg_event_count": int(len(eeg)),
        "e4_tag_count": int(len(e4)),
        "match_fraction_of_eeg_events": float(len(best_pairs) / len(eeg)),
        "match_fraction_of_e4_tags": float(len(best_pairs) / len(e4)),
        "median_absolute_residual_ms": float(np.median(np.abs(residuals)) * 1000.0),
        "p95_absolute_residual_ms": float(np.percentile(np.abs(residuals), 95) * 1000.0),
        "estimated_drift_ms_per_hour": drift_ms_per_hour,
        "estimated_drift_ppm": drift_ppm,
        "reference_recording_overlap": reference_overlap,
        "matches": match_records,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="offset.json", help="JSON output path (default: offset.json)")
    ap.add_argument("--tolerance-s", type=float, default=2.0, help="max residual allowed for one event match")
    ap.add_argument("--max-abs-offset-hours", type=float, default=24.0, help="search offsets within this absolute range")
    ap.add_argument("--min-matches", type=int, default=5, help="minimum matches for status 'estimated'")
    ap.add_argument("--limit", type=int, default=0, help="debug only: inspect first N EEG files")
    args = ap.parse_args(argv)
    if args.tolerance_s <= 0 or args.max_abs_offset_hours <= 0 or args.min_matches < 1:
        ap.error("tolerance, max offset and min matches must be positive")

    conn = viz.connect()
    try:
        eeg_files = viz.q(
            conn,
            "SELECT id, participant_id, file_name, `timestamp`, fs, n_samples "
            "FROM eeg_downsample_files ORDER BY participant_id, id",
        )
        if args.limit:
            eeg_files = eeg_files[: args.limit]
        participant_ids = sorted({r[1] for r in eeg_files})
        tags_by_pid = {}
        references_by_pid = {}
        for pid in participant_ids:
            rows = viz.q(
                conn,
                "SELECT `timestamp` FROM e4_tags WHERE participant_id = %s ORDER BY `timestamp`",
                (pid,),
            )
            tags_by_pid[pid] = [utc_seconds(r[0]) for r in rows]

            # These streams/files are treated as timestamp references; only the EEG timeline is
            # considered suspect. Endpoint lookups use the participant/timestamp index.
            first_bvp = viz.q(
                conn,
                "SELECT `timestamp` FROM e4_bvp WHERE participant_id = %s ORDER BY `timestamp` LIMIT 1",
                (pid,),
            )
            last_bvp = viz.q(
                conn,
                "SELECT `timestamp` FROM e4_bvp WHERE participant_id = %s ORDER BY `timestamp` DESC LIMIT 1",
                (pid,),
            )
            e4_span = (
                (utc_seconds(first_bvp[0][0]), utc_seconds(last_bvp[0][0]))
                if first_bvp and last_bvp else None
            )
            ecg_rows = viz.q(
                conn,
                "SELECT file_name, `timestamp`, stop_time, fs, n_samples "
                "FROM ecg_experiment_files WHERE participant_id = %s ORDER BY id",
                (pid,),
            )
            ecg_spans = [
                {
                    "file_name": str(r[0]),
                    "start_s": utc_seconds(r[1]),
                    "end_s": utc_seconds(r[2]),
                    "fs": float(r[3]),
                    "n_samples": int(r[4]),
                }
                for r in ecg_rows
            ]
            references_by_pid[pid] = {"e4_bvp": e4_span, "ecg_files": ecg_spans}

        sessions = []
        codes = ", ".join(str(int(c)) for c in viz.MARK_CODES)
        for file_id, pid, file_name, start, fs, n_samples in eeg_files:
            event_rows = viz.q(
                conn,
                f"SELECT `timestamp`, sample_index, code FROM eeg_events "
                f"WHERE file_id = %s AND code IN ({codes}) ORDER BY sample_index",
                (file_id,),
            )
            session_start_s = utc_seconds(start)
            duration_s = float(n_samples) / float(fs) if fs else 0.0
            # Reconstruct the questionable EEG-downsample timeline from its file timestamp and
            # sample indices. E4 tag and ECG/BVP recording timestamps remain unmodified references.
            eeg_times = [session_start_s + int(r[1]) / float(fs) for r in event_rows]
            stored_event_residuals = [
                utc_seconds(r[0]) - eeg_t for r, eeg_t in zip(event_rows, eeg_times)
            ]
            tags = tags_by_pid.get(pid, [])
            refs = references_by_pid.get(pid, {})
            reference_spans = []
            if refs.get("e4_bvp"):
                reference_spans.append(("e4_bvp", refs["e4_bvp"]))
            for i, ecg in enumerate(refs.get("ecg_files", [])):
                reference_spans.append((f"ecg_file_{i}", (ecg["start_s"], ecg["end_s"])))
            estimate = estimate_offset(
                eeg_times,
                tags,
                tolerance_s=args.tolerance_s,
                max_abs_offset_s=args.max_abs_offset_hours * 3600.0,
                session_start_s=session_start_s,
                duration_s=duration_s,
                reference_spans=reference_spans,
            )
            if estimate is None:
                status = "no_candidate"
            elif estimate["matched_events"] < args.min_matches:
                status = "low_match_count"
            elif estimate["match_fraction_of_eeg_events"] < 0.5:
                status = "low_match_fraction"
            else:
                status = "estimated_not_applied"
            session = {
                "participant_id": str(pid),
                "eeg_file_id": int(file_id),
                "eeg_file_name": str(file_name),
                "eeg_start_utc": utc_seconds(start),
                "eeg_start_iso_utc": datetime.fromtimestamp(utc_seconds(start), timezone.utc).isoformat(),
                "eeg_sample_rate_hz": float(fs),
                "eeg_sample_count": int(n_samples),
                "duration_seconds": float(n_samples) / float(fs) if fs else None,
                "event_codes_searched": [int(c) for c in viz.MARK_CODES],
                "eeg_event_count": len(event_rows),
                "e4_tag_count_for_participant": len(tags),
                "eeg_event_row_timestamp_internal_residual_median_ms": (
                    float(np.median(np.abs(stored_event_residuals)) * 1000.0)
                    if stored_event_residuals else None
                ),
                "trusted_reference_recordings": {
                    "e4_bvp_span_s": list(refs["e4_bvp"]) if refs.get("e4_bvp") else None,
                    "ecg_files": refs.get("ecg_files", []),
                },
                "status": status,
                "offset_applied": False,
                "estimate": estimate,
            }
            sessions.append(session)
            if estimate is None:
                print(f"{pid} file={file_id}: no offset candidate (EEG marks={len(event_rows)}, E4 tags={len(tags)})")
            else:
                print(
                    f"{pid} file={file_id}: {status}; EEG correction={estimate['eeg_timestamp_correction_seconds']:+.6f}s, "
                    f"matches={estimate['matched_events']}/{len(event_rows)}, "
                    f"median residual={estimate['median_absolute_residual_ms']:.2f}ms"
                )

        report = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "method": "best constant correction from order-preserving EEG sample-index event / E4 tag matches; median refinement; trusted E4-BVP and ECG-file time spans break otherwise equivalent candidates",
            "offset_definition": "eeg_timestamp_correction_seconds = median(t_e4_tag - (eeg_downsample_file_start + sample_index / fs)); positive means add that amount to EEG-downsample-derived times",
            "reference_policy": "E4 tag/BVP and ECG recording-file timestamps are treated as golden references; only the EEG-downsample timeline is considered suspect",
            "offset_applied": False,
            "note": "Diagnostic only. No signal timestamps, caches, database rows, or model inputs were modified. ECG/PPG offsets are not estimated or changed.",
            "settings": {
                "tolerance_s": args.tolerance_s,
                "max_abs_offset_hours": args.max_abs_offset_hours,
                "min_matches_for_estimated_status": args.min_matches,
            },
            "session_count": len(sessions),
            "sessions": sessions,
        }
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(out.suffix + ".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(out)
        print(f"Wrote {len(sessions)} session estimates to {out} (offsets were not applied)")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
