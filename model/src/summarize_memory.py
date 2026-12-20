#!/usr/bin/env python3
"""Summarize PLAN=memory runs into an accuracy-versus-accelerator-SRAM shortlist.

Candidate selection is based only on inner-participant video macro-F1. Outer-fold scores are
reported as descriptive confirmation and do not choose the winner.
"""

import argparse
import csv
import glob
import json
import statistics
from pathlib import Path


def mean(values):
    values = [float(v) for v in values if v is not None]
    return statistics.mean(values) if values else None


def fmt(x, digits=4):
    return "NA" if x is None else f"{x:.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--tag", required=True)
    ap.add_argument(
        "--max-drop",
        type=float,
        default=0.01,
        help="allowed absolute reduction in inner video macro-F1 vs baseline",
    )
    ap.add_argument(
        "--baseline",
        action="append",
        default=[],
        help="task=width:embedding; repeat once per task",
    )
    args = ap.parse_args()
    root = Path(args.root)
    out = root / f"memory_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    baselines = {"emotion": (1.5, 128), "valence": (2.0, 32), "binary": (2.0, 32)}
    for item in args.baseline:
        task, shape = item.split("=", 1)
        w, e = shape.split(":", 1)
        baselines[task] = (float(w), int(e))

    rows = []
    for task in ("emotion", "valence", "binary"):
        pattern = str(root / f"memory_{task}_{args.tag}_w*_e*_f*_s*" / "metrics.json")
        grouped = {}
        for path in sorted(glob.glob(pattern)):
            record = json.loads(Path(path).read_text())
            hyper = record.get("hyper", {})
            width, emb = float(hyper["width"]), int(hyper["emb"])
            key = (width, emb)
            memory = record.get("accelerator_memory", {})
            selection = record.get("selection", {})
            val = record.get("val", {})
            grouped.setdefault(
                key,
                {
                    "inner": [],
                    "outer_f1": [],
                    "outer_acc": [],
                    "allocated": [],
                    "used": [],
                    "parameters": [],
                    "runs": [],
                },
            )
            g = grouped[key]
            g["inner"].append(selection.get("best_video_macro_f1"))
            g["outer_f1"].append(val.get("video_macro_f1"))
            g["outer_acc"].append(val.get("video_accuracy"))
            g["allocated"].append(memory.get("allocated_sram_bytes"))
            g["used"].append(memory.get("used_bytes"))
            g["parameters"].append(record.get("parameters"))
            g["runs"].append(path)
        if not grouped:
            continue
        baseline_shape = baselines[task]
        baseline_row = None
        for (width, emb), g in grouped.items():
            row = {
                "task": task,
                "width": width,
                "embedding": emb,
                "fold_seed_runs": len(g["runs"]),
                "inner_video_macro_f1": mean(g["inner"]),
                "outer_video_macro_f1_info": mean(g["outer_f1"]),
                "outer_video_accuracy_info": mean(g["outer_acc"]),
                "allocated_sram_bytes": (
                    int(mean(g["allocated"]))
                    if mean(g["allocated"]) is not None
                    else None
                ),
                "used_image_bytes": (
                    int(mean(g["used"])) if mean(g["used"]) is not None else None
                ),
                "parameters": (
                    int(mean(g["parameters"]))
                    if mean(g["parameters"]) is not None
                    else None
                ),
                "baseline": (width, emb) == baseline_shape,
                "selected": False,
            }
            rows.append(row)
            if row["baseline"]:
                baseline_row = row
        if baseline_row is None:
            print(
                f"WARNING: {task} baseline {baseline_shape[0]}:{baseline_shape[1]} absent from candidate runs; no tolerance-based pick."
            )
            continue
        base_score = baseline_row["inner_video_macro_f1"]
        if base_score is None:
            print(
                f"WARNING: {task} baseline has no inner video macro-F1 score; no pick."
            )
            continue
        eligible = [
            r
            for r in rows
            if r["task"] == task
            and r["inner_video_macro_f1"] is not None
            and r["allocated_sram_bytes"] is not None
            and r["inner_video_macro_f1"] >= base_score - args.max_drop
        ]
        if eligible:
            # Prefer lowest physical SRAM allocation, then higher inner score, then fewer parameters.
            chosen = min(
                eligible,
                key=lambda r: (
                    r["allocated_sram_bytes"],
                    -r["inner_video_macro_f1"],
                    r["parameters"] or 0,
                ),
            )
            chosen["selected"] = True
        for r in (x for x in rows if x["task"] == task):
            r["inner_macro_f1_drop_vs_baseline"] = (
                base_score - r["inner_video_macro_f1"]
                if r["inner_video_macro_f1"] is not None
                else None
            )
            r["sram_reduction_vs_baseline_pct"] = (
                100
                * (baseline_row["allocated_sram_bytes"] - r["allocated_sram_bytes"])
                / baseline_row["allocated_sram_bytes"]
                if baseline_row["allocated_sram_bytes"]
                and r["allocated_sram_bytes"] is not None
                else None
            )

    rows.sort(
        key=lambda r: (
            r["task"],
            r["allocated_sram_bytes"] or 0,
            r["width"],
            r["embedding"],
        )
    )
    if not rows:
        raise SystemExit(
            f"No memory run metrics found for tag={args.tag}; expected {root}/memory_<task>_{args.tag}_.../metrics.json"
        )

    fields = sorted({key for row in rows for key in row})
    with (out / "frontier.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out / "frontier.json").write_text(
        json.dumps(
            {
                "tag": args.tag,
                "max_inner_video_macro_f1_drop": args.max_drop,
                "selection_rule": "smallest allocated SRAM among candidates within the allowed inner-participant video macro-F1 drop from baseline; outer-fold results are informational only",
                "results": rows,
            },
            indent=2,
        )
    )
    lines = [
        f"# Accelerator memory sweep: {args.tag}",
        "",
        f"Selection tolerance: at most {args.max_drop:.3f} absolute inner video macro-F1 below the task baseline.",
        "Ranking is based on inner-participant video macro-F1 only. Outer-fold video metrics below are descriptive and were not used to select a shape.",
        "SRAM is estimated from the generated dense INT8 memory layout (including W/P/LUT/PLUT and input/activation banks). This is not a P&R measurement.",
        "",
    ]
    for task in ("emotion", "valence", "binary"):
        task_rows = [r for r in rows if r["task"] == task]
        if not task_rows:
            continue
        lines += [
            f"## {task.title()}",
            "",
            "| Width | Emb. | Runs | Inner video macro-F1 | Outer video macro-F1 (info) | Outer video acc. (info) | Allocated SRAM KiB | SRAM change vs base | Choice |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
        ]
        for r in sorted(
            task_rows,
            key=lambda x: (x["allocated_sram_bytes"] or 0, x["width"], x["embedding"]),
        ):
            lines.append(
                f"| {r['width']:g} | {r['embedding']} | {r['fold_seed_runs']} | {fmt(r['inner_video_macro_f1'])} | {fmt(r['outer_video_macro_f1_info'])} | {fmt(r['outer_video_accuracy_info'])} | {fmt((r['allocated_sram_bytes'] or 0)/1024, 1)} | {fmt(r.get('sram_reduction_vs_baseline_pct'), 1)}% | {'selected' if r['selected'] else ('baseline' if r['baseline'] else '')} |"
            )
        picked = next((r for r in task_rows if r["selected"]), None)
        if picked:
            lines += [
                "",
                f"**Smallest candidate within tolerance:** width {picked['width']:g}, embedding {picked['embedding']}; estimated {picked['allocated_sram_bytes']/1024:.1f} KiB allocated SRAM, {picked['sram_reduction_vs_baseline_pct']:.1f}% below baseline.",
                "",
            ]
        else:
            lines += [
                "",
                "**No candidate met the tolerance against the configured baseline.**",
                "",
            ]
    (out / "frontier.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}/frontier.csv, frontier.json, frontier.md")
    print("Choices (inner video macro-F1 rule; outer scores informational):")
    for task in ("emotion", "valence", "binary"):
        picked = next((r for r in rows if r["task"] == task and r["selected"]), None)
        if picked:
            print(
                f"  {task}: width={picked['width']:g}, emb={picked['embedding']}, SRAM={picked['allocated_sram_bytes']/1024:.1f} KiB, reduction={picked['sram_reduction_vs_baseline_pct']:.1f}%, inner video macro-F1={picked['inner_video_macro_f1']:.4f}"
            )
        else:
            print(f"  {task}: no eligible selected candidate")


if __name__ == "__main__":
    main()
