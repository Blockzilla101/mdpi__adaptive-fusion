#!/usr/bin/env bash
# Reproducible sweep. Keep this script at project root; Python helpers live under src/.
# Examples:
#   ./run_all.sh --dry
#   ./run_all.sh --cache-only            # local DB machine: build all caches for the selected plan, then stop
#   CACHE_WORKERS=6 REBUILD_CACHES=1 ./run_all.sh --cache-only # rebuild caches using 6 DB workers
#   REQUIRE_CACHES=1 ./run_all.sh        # server: fail fast if any cache is missing; never touch the DB
#   PLAN=tune BATCH=1024 ./run_all.sh    # initial random searches for both tasks
#   PLAN=refine ./run_all.sh             # wider follow-up search around the observed winners
#   PLAN=memory ./run_all.sh             # compare smaller width/embedding shapes by participant CV + SRAM estimate
#   PLAN=memoryholdout ./run_all.sh      # fit selected shapes on the 80% participant split for converter/P&R
#   PLAN=validate ./run_all.sh           # 5 participant folds x 3 seeds using chosen configs
#   PLAN=finalize ./run_all.sh           # search the grid, validate, then fit final weights
#   PLAN=finalweights ./run_all.sh       # reuse completed validation and fit all-participant weights
#   PLAN=paperholdout ./run_all.sh       # final 80%-fit / 20%-evaluation (post-selection unless participants are untouched)
#   WINDOW_GRID="5:2 10:5 20:10 30:15 40:20" PLAN=finalize ./run_all.sh
#   ./run_all.sh --plan tune --batch 2048 # batch-size option; same as BATCH=2048
#   PLAN=confirm BW=20 BS=10 ./run_all.sh # repeat promising configs across all 5 subject folds
#   GPUS="0" THREADS=8 ONLY='^base' ./run_all.sh
#   FORCE=1 ./run_all.sh
set -u -o pipefail
cd "$(dirname "$0")"

FOLD="${FOLD:-0}"; PLAN="${PLAN:-screen}"; FORCE="${FORCE:-}"; THREADS="${THREADS:-8}"
BATCH="${BATCH:-1024}"
read -ra GPUS <<< "${GPUS:-0 1}"
ONLY="${ONLY:-}"; PYTHON=(uv run python -u)
CACHE_ONLY="${CACHE_ONLY:-0}"; REQUIRE_CACHES="${REQUIRE_CACHES:-0}"
CACHE_WORKERS="${CACHE_WORKERS:-4}"; REBUILD_CACHES="${REBUILD_CACHES:-0}"
DRY=0
while (($#)); do
  case "$1" in
    --dry) DRY=1 ;;
    --cache-only) CACHE_ONLY=1 ;;
    --require-caches) REQUIRE_CACHES=1 ;;
    --plan) PLAN="$2"; shift ;;
    --batch) BATCH="$2"; shift ;;
    *) echo "unknown option $1 (use --dry, --cache-only, --require-caches, --batch N, or --plan screen|tune|refine|memory|memoryholdout|validate|paperholdout|fulltrain|finalweights|finalize|confirm)"; exit 1 ;;
  esac
  shift
done
if [[ "$REQUIRE_CACHES" == 1 && "$REBUILD_CACHES" == 1 ]]; then
  echo "ERROR: REQUIRE_CACHES=1 and REBUILD_CACHES=1 conflict; rebuild locally, require on server." >&2
  exit 2
fi

# Combined workflow: participant-held-out validation for all three requested tasks, then
# train one final all-participant model per task using the median selected epoch.
if [[ "$PLAN" == "finalize" ]]; then
  tag="${FINAL_TAG:-three_paper}"
  echo "Final workflow tag: $tag"
  if ((DRY)); then
    echo "Dry run: displaying validation jobs only; no validation or full-data training will run."
    PLAN=validate VALIDATE_TAG="$tag" ONLY= CACHE_ONLY=0 bash "$0" --dry
    exit $?
  fi
  echo "Stage 1/2: testing window grid ${WINDOW_GRID:-5:2 10:5 20:10 30:15 40:20} for all three tasks (5 folds x 3 seeds)."
  PLAN=validate VALIDATE_TAG="$tag" ONLY= CACHE_ONLY=0 bash "$0" || exit $?
  if [[ -s runs/.failed ]]; then
    echo "Validation jobs failed; refusing to train final weights. See runs/.failed." >&2
    exit 1
  fi
  final_specs=$("${PYTHON[@]}" - "$tag" "${WINDOW_GRID:-5:2 10:5 20:10 30:15 40:20}" <<'PY'
import glob, json, statistics, sys

tag, grid_text = sys.argv[1:]
grid = [tuple(map(int, item.split(":"))) for item in grid_text.split()]
values = []
for task in ("emotion", "valence", "binary"):
    candidates = []
    for window_s, stride_s in grid:
        pattern = f"runs/validate_{task}_{tag}_w{window_s}s{stride_s}_f*_s*/metrics.json"
        paths = sorted(glob.glob(pattern))
        if len(paths) != 15:
            raise SystemExit(f"Expected 15 validation runs for {task} {window_s}s/{stride_s}s; found {len(paths)} ({pattern})")
        records = [json.load(open(path)) for path in paths]
        scores = [r.get("selection", {}).get("best_score") for r in records]
        if any(score is None for score in scores):
            raise SystemExit(f"Missing inner-selection scores in {task} {window_s}s/{stride_s}s metrics")
        candidates.append((sum(scores) / len(scores), window_s, stride_s, records))
    # Pick windows using inner-participant selection scores only; outer-fold results do not rank windows.
    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    mean_score, window_s, stride_s, records = candidates[0]
    epochs = [r.get("selection", {}).get("best_epoch") for r in records]
    if any(epoch is None for epoch in epochs):
        raise SystemExit(f"Missing selected epoch for winning {task} {window_s}s/{stride_s}s")
    median_epoch = int(statistics.median(map(int, epochs)))
    print(f"selected {task}: {window_s}s/{stride_s}s by mean inner score {mean_score:.4f}; median epoch {median_epoch}", file=sys.stderr)
    values.extend((window_s, stride_s, median_epoch))
print(*values)
PY
  ) || exit $?
  read -r emotion_window emotion_stride emotion_epochs valence_window valence_stride valence_epochs binary_window binary_stride binary_epochs <<< "$final_specs"
  echo "Chosen windows: emotion=${emotion_window}s/${emotion_stride}s, valence=${valence_window}s/${valence_stride}s, binary=${binary_window}s/${binary_stride}s"
  echo "Median selected epochs: emotion=$emotion_epochs, valence=$valence_epochs, binary=$binary_epochs"
  echo "Stage 2/2: fitting all three final models on all participants."
  PLAN=fulltrain FINAL_TAG="$tag" EMOTION_FINAL_EPOCHS="$emotion_epochs" \
    VALENCE_FINAL_EPOCHS="$valence_epochs" BINARY_FINAL_EPOCHS="$binary_epochs" \
    EMOTION_FINAL_WINDOW_S="$emotion_window" EMOTION_FINAL_STRIDE_S="$emotion_stride" \
    VALENCE_FINAL_WINDOW_S="$valence_window" VALENCE_FINAL_STRIDE_S="$valence_stride" \
    BINARY_FINAL_WINDOW_S="$binary_window" BINARY_FINAL_STRIDE_S="$binary_stride" \
    ONLY= CACHE_ONLY=0 bash "$0"
  exit $?
fi

COMMON=(--threads "$THREADS" --batch "$BATCH" --fold "$FOLD" --folds 5 --epochs 100 --patience 15 --split-seed 1729)
BASE=(--modalities eeg,ecg,ppg --lr 1e-3 --drop 0.3 --wd 1e-3 --smooth 0.03 --mod-dropout 0.15 --shift 0.05 --ch-drop 0.05)
JOBS=()
job() {
  local name=$1 w=$2 s=$3; shift 3
  [[ -n "$ONLY" && ! "$name" =~ $ONLY ]] && return
  if [[ "$CACHE_ONLY" != 1 && -z "$FORCE" && ( -f "runs/$name/metrics.json" || -f "runs/$name/tune_results.json" || -f "runs/$name/cv_metrics.json" ) ]]; then
    echo "--- $name: already done"; return
  fi
  JOBS+=("$name|$w|$s|$*")
}

screen() {
  # First screen high-value choices, one fixed outer fold. Always compare video-level scores.
  job base10      10 5
  job base20      20 10
  job base30      30 15
  job w20s5       20 5
  job w30s10      30 10
  job lr3e4       20 10 --lr 3e-4
  job lr2e3       20 10 --lr 2e-3
  job batch128    20 10 --batch 128 --lr 7e-4
  job batch512    20 10 --batch 512 --lr 1e-3
  job batch1024   20 10 --batch 1024 --lr 1e-3
  job batch2048   20 10 --batch 2048 --lr 1e-3
  job reg_light   20 10 --drop 0.15 --wd 1e-4 --smooth 0
  job reg_strong  20 10 --drop 0.5 --wd 1e-2 --smooth 0.08
  job md05        20 10 --mod-dropout 0.05
  job md30        20 10 --mod-dropout 0.30
  job no_aug      20 10 --shift 0 --ch-drop 0
  job emb32       20 10 --emb 32 --width 0.75
  job emb96       20 10 --emb 96 --width 1.25
  # Critical ablations/baselines; these are not candidates for full fusion.
  job eeg_only    20 10 --modalities eeg
  job eeg_ecg     20 10 --modalities eeg,ecg
  job eeg_ppg     20 10 --modalities eeg,ppg
  job valence     20 10 --task valence
  job binary      20 10 --task binary
}

tune() {
  # Rank candidates using inner participants only; outer-fold scores are informational.
  # Set VALENCE_METRIC / EMOTION_METRIC to video_accuracy or video_macro_f1.
  local n="${TUNE_N:-16}" nf="${TUNE_FOLDS:-2}"
  local vm="${VALENCE_METRIC:-video_accuracy}" em="${EMOTION_METRIC:-video_accuracy}" bm="${BINARY_METRIC:-video_accuracy}"
  job tune_valence 20 10 --task valence --tune "$n" --tune-folds "$nf" --selection-metric "$vm" \
    --lr 5e-3 --wd 5e-2 --drop 0.5 --smooth 0.1 --batch "$BATCH" --mod-dropout 0.25 --shift 0.1 --ch-drop 0.1
  job tune_emotion 20 10 --task emotion --tune "$n" --tune-folds "$nf" --selection-metric "$em" \
    --lr 2e-3 --wd 5e-2 --drop 0.5 --smooth 0.1 --batch "$BATCH" --mod-dropout 0.25 --shift 0.1 --ch-drop 0.1
  job tune_binary 20 10 --task binary --tune "$n" --tune-folds "$nf" --selection-metric "$bm" \
    --lr 5e-3 --wd 5e-2 --drop 0.5 --smooth 0.1 --batch "$BATCH" --mod-dropout 0.25 --shift 0.1 --ch-drop 0.1
}

refine() {
  # Stage two: tune hyperparameters around each task's strongest timestamp-aligned window.
  # Tuning ranks configurations on inner participants only; outer-fold scores are informational.
  local n="${TUNE_N:-24}" nf="${TUNE_FOLDS:-3}"
  local vm="${VALENCE_METRIC:-video_macro_f1}" em="${EMOTION_METRIC:-video_macro_f1}" bm="${BINARY_METRIC:-video_macro_f1}"
  local tag="${REFINE_TAG:-}" suffix=""
  local vw="${VALENCE_REFINE_WINDOW_S:-30}" vs="${VALENCE_REFINE_STRIDE_S:-15}"
  local ew="${EMOTION_REFINE_WINDOW_S:-30}" es="${EMOTION_REFINE_STRIDE_S:-15}"
  local bw="${BINARY_REFINE_WINDOW_S:-30}" bs="${BINARY_REFINE_STRIDE_S:-15}"
  local vaw="${VALENCE_REFINE_ALT_WINDOW_S:-}" vas="${VALENCE_REFINE_ALT_STRIDE_S:-}"
  [[ -n "$tag" ]] && suffix="_${tag}"
  # Baselines match the best available timestamp-aligned validation recipe per task.
  job "refine_valence${suffix}" "$vw" "$vs" --task valence --tune "$n" --tune-folds "$nf" --selection-metric "$vm" \
    --lr 2e-3 --wd 5e-2 --width 2.0 --drop 0.5 --sdrop 0.0 --smooth 0.0 --emb 32 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1
  if [[ -n "$vaw" || -n "$vas" ]]; then
    [[ -n "$vaw" && -n "$vas" ]] || { echo "Set both VALENCE_REFINE_ALT_WINDOW_S and VALENCE_REFINE_ALT_STRIDE_S." >&2; exit 2; }
    job "refine_valence_alt${suffix}" "$vaw" "$vas" --task valence --tune "$n" --tune-folds "$nf" --selection-metric "$vm" \
      --lr 2e-3 --wd 5e-2 --width 2.0 --drop 0.5 --sdrop 0.0 --smooth 0.0 --emb 32 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1
  fi
  job "refine_emotion${suffix}" "$ew" "$es" --task emotion --tune "$n" --tune-folds "$nf" --selection-metric "$em" \
    --lr 5e-3 --wd 1e-2 --width 1.5 --drop 0.5 --sdrop 0.0 --smooth 0.2 --emb 128 --batch 512 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1
  job "refine_binary${suffix}" "$bw" "$bs" --task binary --tune "$n" --tune-folds "$nf" --selection-metric "$bm" \
    --lr 2e-3 --wd 5e-2 --width 2.0 --drop 0.5 --sdrop 0.0 --smooth 0.0 --emb 32 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1
}

validate() {
  # Repeated participant-held-out evaluation for all three requested classification tasks.
  local fold seed tag="${VALIDATE_TAG:-}" suffix=""
  [[ -n "$tag" ]] && suffix="_${tag}"
  local em="${EMOTION_METRIC:-video_accuracy}" vm="${VALENCE_METRIC:-video_accuracy}" bm="${BINARY_METRIC:-video_accuracy}"
  local ecfg="${EMOTION_ARGS:---lr 0.005 --wd 0.01 --width 1.5 --drop 0.5 --sdrop 0 --smooth 0.2 --emb 128 --batch 512 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}"
  local vcfg="${VALENCE_ARGS:---lr 0.002 --wd 0.05 --width 2.0 --drop 0.5 --sdrop 0 --smooth 0 --emb 32 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}"
  local bcfg="${BINARY_ARGS:---lr 0.002 --wd 0.05 --width 2.0 --drop 0.5 --sdrop 0 --smooth 0 --emb 32 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}"
  read -ra e_args <<< "$ecfg"; read -ra v_args <<< "$vcfg"; read -ra b_args <<< "$bcfg"
  read -ra window_grid <<< "${WINDOW_GRID:-5:2 10:5 20:10 30:15 40:20}"
  for item in "${window_grid[@]}"; do
    [[ "$item" == *:* ]] || { echo "Bad WINDOW_GRID item '$item'; expected window:stride such as 20:10." >&2; exit 2; }
    local win="${item%%:*}" stride="${item##*:}"
    [[ "$win" =~ ^[0-9]+$ && "$stride" =~ ^[0-9]+$ && "$win" -gt 0 && "$stride" -gt 0 ]] || { echo "Bad WINDOW_GRID item '$item'; values must be positive integers." >&2; exit 2; }
    for fold in 0 1 2 3 4; do
      for seed in 1 2 3; do
        job "validate_emotion${suffix}_w${win}s${stride}_f${fold}_s${seed}" "$win" "$stride" --task emotion --selection-metric "$em" "${e_args[@]}" --fold "$fold" --seed "$seed"
        job "validate_valence${suffix}_w${win}s${stride}_f${fold}_s${seed}" "$win" "$stride" --task valence --selection-metric "$vm" "${v_args[@]}" --fold "$fold" --seed "$seed"
        job "validate_binary${suffix}_w${win}s${stride}_f${fold}_s${seed}" "$win" "$stride" --task binary --selection-metric "$bm" "${b_args[@]}" --fold "$fold" --seed "$seed"
      done
    done
  done
}

memory() {
  # Fixed participant CV for candidate model shapes. Candidate ranking uses the inner-participant
  # video macro-F1 in metrics.json; outer-fold metrics are retained as confirmation/info only.
  # Width/embedding alter the generated network shape; accelerator RTL source is not edited here.
  local tag="${MEMORY_TAG:-memopt_20261127}" task fold seed item width emb safe_width
  local folds="${MEMORY_FOLDS:-0 1 2 3 4}" seeds="${MEMORY_SEEDS:-1 2 3}"
  local tasks="${MEMORY_TASKS:-emotion valence binary}"
  local ecfg="${EMOTION_ARGS:---lr 0.005 --wd 0.01 --width 1.5 --drop 0.5 --sdrop 0 --smooth 0.2 --emb 128 --batch 512 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}"
  local vcfg="${VALENCE_ARGS:---lr 0.002 --wd 0.05 --width 2.0 --drop 0.5 --sdrop 0 --smooth 0 --emb 32 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}"
  local bcfg="${BINARY_ARGS:---lr 0.002 --wd 0.05 --width 2.0 --drop 0.5 --sdrop 0 --smooth 0 --emb 32 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}"
  for task in $tasks; do
    case "$task" in
      emotion)
        local win="${EMOTION_FINAL_WINDOW_S:-30}" stride="${EMOTION_FINAL_STRIDE_S:-15}"
        local cfg="$ecfg" candidates="${EMOTION_MEMORY_CANDIDATES:-1.5:128 1.25:96 1.0:64 0.75:32}"
        ;;
      valence)
        local win="${VALENCE_FINAL_WINDOW_S:-20}" stride="${VALENCE_FINAL_STRIDE_S:-10}"
        local cfg="$vcfg" candidates="${VALENCE_MEMORY_CANDIDATES:-2.0:32 1.5:32 1.25:24 1.0:16}"
        ;;
      binary)
        local win="${BINARY_FINAL_WINDOW_S:-30}" stride="${BINARY_FINAL_STRIDE_S:-15}"
        local cfg="$bcfg" candidates="${BINARY_MEMORY_CANDIDATES:-2.0:32 1.5:32 1.25:24 1.0:16}"
        ;;
      *) echo "Unknown MEMORY_TASKS item '$task' (choose emotion valence binary)." >&2; exit 2 ;;
    esac
    read -ra cfg_args <<< "$cfg"
    for item in $candidates; do
      [[ "$item" == *:* ]] || { echo "Bad memory candidate '$item'; expected width:embedding." >&2; exit 2; }
      width="${item%%:*}"; emb="${item##*:}"
      [[ "$width" =~ ^[0-9]+([.][0-9]+)?$ && "$emb" =~ ^[0-9]+$ && "$emb" -gt 0 ]] || {
        echo "Bad memory candidate '$item'; width must be positive and embedding a positive integer." >&2; exit 2;
      }
      safe_width="${width//./p}"
      for fold in $folds; do
        for seed in $seeds; do
          job "memory_${task}_${tag}_w${safe_width}_e${emb}_f${fold}_s${seed}" "$win" "$stride" \
            --task "$task" --selection-metric video_macro_f1 "${cfg_args[@]}" \
            --width "$width" --emb "$emb" --fold "$fold" --seed "$seed"
        done
      done
    done
  done
  export MEMORY_SUMMARY_TAG="$tag"
}

memoryholdout() {
  # After the CV sweep, fit one 80%-participant checkpoint per task using the selected shapes and
  # the median inner-selected epoch. The 20% fold is evaluated once and is not used to rank shapes.
  local tag="${MEMORY_TAG:-memopt_20261127}" htag="${MEMORY_HOLDOUT_TAG:-${MEMORY_TAG:-memopt_20261127}_f0_seed42}"
  local fold="${TEST_FOLD:-0}" seed="${MEMORY_HOLDOUT_SEED:-42}" split_seed="${SPLIT_SEED:-1729}"
  local shapes
  shapes=$("${PYTHON[@]}" - "$tag" "$fold" <<'PY'
import glob, json, statistics, sys
from pathlib import Path

tag, fold = sys.argv[1], int(sys.argv[2])
summary = Path("runs") / f"memory_{tag}" / "frontier.json"
if not summary.exists():
    raise SystemExit(f"Missing {summary}; complete PLAN=memory first.")
rows = json.loads(summary.read_text())["results"]
values = []
for task in ("emotion", "valence", "binary"):
    chosen = next((r for r in rows if r["task"] == task and r.get("selected")), None)
    if chosen is None:
        raise SystemExit(f"No acceptable selected shape for {task} in {summary}; cannot fit holdout model.")
    w, emb = float(chosen["width"]), int(chosen["embedding"])
    safe = str(w).replace(".", "p")
    pattern = f"runs/memory_{task}_{tag}_w{safe}_e{emb}_f*_s*/metrics.json"
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"No selected-shape metrics found: {pattern}")
    epochs = []
    for path in paths:
        rec = json.loads(Path(path).read_text())
        ep = rec.get("selection", {}).get("best_epoch")
        cap = (rec.get("hyper") or {}).get("epochs")
        if ep is None:
            raise SystemExit(f"Missing selected epoch in {path}")
        if cap is not None and int(ep) >= int(cap):
            raise SystemExit(f"Epoch cap hit in {path} ({ep}/{cap}); increase MEMORY epochs/patience and rerun PLAN=memory first.")
        epochs.append(int(ep))
    ep = int(statistics.median(epochs))
    print(f"selected {task}: width={w:g}, emb={emb}, median epoch={ep} from {len(epochs)} sweep runs", file=sys.stderr)
    values.extend((w, emb, ep))
print(*values)
PY
  ) || exit $?
  read -r ew ee eep vw ve vep bw be bep <<< "$shapes"
  local ew_s="${EMOTION_FINAL_WINDOW_S:-30}" es="${EMOTION_FINAL_STRIDE_S:-15}"
  local vw_s="${VALENCE_FINAL_WINDOW_S:-20}" vs="${VALENCE_FINAL_STRIDE_S:-10}"
  local bw_s="${BINARY_FINAL_WINDOW_S:-30}" bs="${BINARY_FINAL_STRIDE_S:-15}"
  local ecfg="${EMOTION_ARGS:---lr 0.005 --wd 0.01 --drop 0.5 --sdrop 0 --smooth 0.2 --batch 512 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}"
  local vcfg="${VALENCE_ARGS:---lr 0.002 --wd 0.05 --drop 0.5 --sdrop 0 --smooth 0 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}"
  local bcfg="${BINARY_ARGS:---lr 0.002 --wd 0.05 --drop 0.5 --sdrop 0 --smooth 0 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}"
  read -ra e_args <<< "$ecfg"; read -ra v_args <<< "$vcfg"; read -ra b_args <<< "$bcfg"
  job "memoryholdout_emotion_${htag}_f${fold}" "$ew_s" "$es" --task emotion --fold "$fold" --folds 5 --split-seed "$split_seed" --seed "$seed" --selection-metric video_macro_f1 "${e_args[@]}" --width "$ew" --emb "$ee" --fixed-epochs --epochs "$eep"
  job "memoryholdout_valence_${htag}_f${fold}" "$vw_s" "$vs" --task valence --fold "$fold" --folds 5 --split-seed "$split_seed" --seed "$seed" --selection-metric video_macro_f1 "${v_args[@]}" --width "$vw" --emb "$ve" --fixed-epochs --epochs "$vep"
  job "memoryholdout_binary_${htag}_f${fold}" "$bw_s" "$bs" --task binary --fold "$fold" --folds 5 --split-seed "$split_seed" --seed "$seed" --selection-metric video_macro_f1 "${b_args[@]}" --width "$bw" --emb "$be" --fixed-epochs --epochs "$bep"
}

fulltrain() {
  # Fit each fixed configuration on all participants for the median selected epoch.
  local tag="${FINAL_TAG:-final}" suffix="" ee="${EMOTION_FINAL_EPOCHS:-}" ve="${VALENCE_FINAL_EPOCHS:-}" be="${BINARY_FINAL_EPOCHS:-}"
  [[ -n "$tag" ]] && suffix="_${tag}"
  [[ -n "$ve" && -n "$ee" && -n "$be" ]] || { echo "Set EMOTION_FINAL_EPOCHS, VALENCE_FINAL_EPOCHS, and BINARY_FINAL_EPOCHS (normally supplied by PLAN=finalize)." >&2; exit 2; }
  local ecfg="${FINAL_EMOTION_ARGS:-${EMOTION_ARGS:---lr 0.005 --wd 0.01 --width 1.5 --drop 0.5 --sdrop 0 --smooth 0.2 --emb 128 --batch 512 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}}"
  local vcfg="${FINAL_VALENCE_ARGS:-${VALENCE_ARGS:---lr 0.002 --wd 0.05 --width 2.0 --drop 0.5 --sdrop 0 --smooth 0 --emb 32 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}}"
  local bcfg="${FINAL_BINARY_ARGS:-${BINARY_ARGS:---lr 0.002 --wd 0.05 --width 2.0 --drop 0.5 --sdrop 0 --smooth 0 --emb 32 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}}"
  read -ra e_args <<< "$ecfg"; read -ra v_args <<< "$vcfg"; read -ra b_args <<< "$bcfg"
  local ew="${EMOTION_FINAL_WINDOW_S:-20}" es="${EMOTION_FINAL_STRIDE_S:-10}"
  local vw="${VALENCE_FINAL_WINDOW_S:-20}" vs="${VALENCE_FINAL_STRIDE_S:-10}"
  local bw="${BINARY_FINAL_WINDOW_S:-20}" bs="${BINARY_FINAL_STRIDE_S:-10}"
  # Append the median selected epoch last, so a validation cap in *_ARGS cannot replace it.
  job "final_emotion${suffix}" "$ew" "$es" --task emotion --all "${e_args[@]}" --epochs "$ee"
  job "final_valence${suffix}" "$vw" "$vs" --task valence --all "${v_args[@]}" --epochs "$ve"
  job "final_binary${suffix}" "$bw" "$bs" --task binary --all "${b_args[@]}" --epochs "$be"
}

paperholdout() {
  # One participant-level 80/20 split. Use the existing inner-CV epoch selections for the same
  # held-out fold, then fit the full outer-training 80% for that fixed epoch and evaluate the 20% once.
  local tag="${FINAL_TAG:-three_paper}" fold="${TEST_FOLD:-0}" seed="${HOLDOUT_SEED:-1}"
  local etag="${EMOTION_EPOCH_TAG:-$tag}" vtag="${VALENCE_EPOCH_TAG:-$tag}" btag="${BINARY_EPOCH_TAG:-$tag}"
  local split_seed="${SPLIT_SEED:-1729}" metric="${HOLDOUT_METRIC:-video_macro_f1}"
  # Selected from the uploaded timestamp-grid sweep: emotion/binary by video macro-F1;
  # valence uses 20/10 as the more stable near-tie with higher video accuracy.
  local ew="${EMOTION_FINAL_WINDOW_S:-30}" es="${EMOTION_FINAL_STRIDE_S:-15}"
  local vw="${VALENCE_FINAL_WINDOW_S:-20}" vs="${VALENCE_FINAL_STRIDE_S:-10}"
  local bw="${BINARY_FINAL_WINDOW_S:-30}" bs="${BINARY_FINAL_STRIDE_S:-15}"
  [[ "$fold" =~ ^[0-4]$ ]] || { echo "TEST_FOLD must be 0..4 for the 5-fold 80/20 participant split." >&2; exit 2; }
  echo "Participant holdout: fold=$fold/5 (20% test), split_seed=$split_seed; windows E=${ew}/${es}s V=${vw}/${vs}s B=${bw}/${bs}s; metric=$metric"
  echo "WARNING: the uploaded CV summary was used to select windows and includes all five folds; this 20% score is post-selection, not an untouched independent test."
  local epoch_triplet
  epoch_triplet=$("${PYTHON[@]}" - "$fold" "$ew" "$es" "$vw" "$vs" "$bw" "$bs" "$etag" "$vtag" "$btag" <<'PY'
import glob, json, re, statistics, sys
from pathlib import Path

fold = int(sys.argv[1])
raw_specs = list(map(int, sys.argv[2:8]))
tags = dict(zip(("emotion", "valence", "binary"), sys.argv[8:11]))
specs = [tuple(raw_specs[i:i+2]) for i in (0, 2, 4)]

def epoch_from_log(metrics_path, record):
    """Read the selected inner-validation epoch from legacy stdout when old JSON omitted it."""
    log_path = Path(metrics_path).with_name("stdout.log")
    if not log_path.exists():
        return None
    metric = record.get("selection", {}).get("metric", "video_accuracy")
    metric_column = {"video_accuracy": "inner_video_acc", "video_macro_f1": "inner_video_F1"}.get(metric)
    if metric_column is None:
        return None
    header = None
    scores = []
    for raw in log_path.read_text(errors="replace").splitlines():
        text = raw.split("]", 1)[-1].strip() if "]" in raw else raw.strip()
        if "inner_video_acc" in text and "inner_video_F1" in text:
            header = text.split()
            continue
        if not header:
            continue
        cols = text.split()
        try:
            ep_i, score_i = header.index("epoch"), header.index(metric_column)
            epoch, score = int(cols[ep_i]), float(cols[score_i])
        except (ValueError, IndexError):
            continue
        if epoch > 0:
            scores.append((score, epoch))
    # max(..., key=score) keeps the first epoch on ties, matching strict improvement.
    return max(scores, key=lambda item: item[0])[1] if scores else None

values = []
for task, (window_s, stride_s) in zip(("emotion", "valence", "binary"), specs):
    tag = tags[task]
    modern = f"runs/validate_{task}_{tag}_w{window_s}s{stride_s}_f{fold}_s*/metrics.json"
    legacy = f"runs/validate_{task}_{tag}_f{fold}_s*/metrics.json"
    paths = sorted(glob.glob(modern))
    pattern = modern
    # Older long160 runs predate window-qualified directory names; accept those too.
    if len(paths) != 3:
        paths = sorted(glob.glob(legacy))
        pattern = legacy
    if len(paths) != 3:
        raise SystemExit(f"Expected 3 seed metrics for {task} fold {fold} at {window_s}s/{stride_s}s (tag={tag}), found {len(paths)}. Check {modern} or {legacy}")
    records = [json.load(open(path)) for path in paths]
    epochs = []
    for path, record in zip(paths, records):
        if record.get("task") != task or round(float(record.get("window_s", -1))) != window_s or round(float(record.get("stride_s", -1))) != stride_s:
            raise SystemExit(f"Metric metadata mismatch in {pattern}: expected {task} {window_s}s/{stride_s}s")
        epoch = record.get("selection", {}).get("best_epoch")
        if epoch is None:
            epoch = record.get("best_epoch", record.get("selected_epoch"))
        if epoch is None:
            epoch = epoch_from_log(path, record)
        if epoch is None:
            raise SystemExit(f"Could not recover selected epoch for {path}: old metrics.json has no best_epoch and sibling stdout.log has no parseable inner-validation epoch table")
        epoch = int(epoch)
        cap = (record.get("hyper") or {}).get("epochs")
        if cap is not None and epoch >= int(cap):
            raise SystemExit(
                f"Selected epoch for {path} hit the configured cap ({epoch}/{cap}). "
                "Do not finalize a potentially truncated schedule: rerun the inner-selection "
                "validation with a larger --epochs cap and adequate patience, then retry paperholdout."
            )
        epochs.append(epoch)
    epoch = int(statistics.median(epochs))
    print(f"{task} (epoch tag={tag}, seed epochs={epochs}): fixed fit for {epoch} epochs", file=sys.stderr)
    values.append(epoch)
print(*values)
PY
  ) || exit $?
  read -r emotion_epochs valence_epochs binary_epochs <<< "$epoch_triplet"
  local ecfg="${EMOTION_ARGS:---lr 0.005 --wd 0.01 --width 1.5 --drop 0.5 --sdrop 0 --smooth 0.2 --emb 128 --batch 512 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}"
  local vcfg="${VALENCE_ARGS:---lr 0.002 --wd 0.05 --width 2.0 --drop 0.5 --sdrop 0 --smooth 0 --emb 32 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}"
  local bcfg="${BINARY_ARGS:---lr 0.002 --wd 0.05 --width 2.0 --drop 0.5 --sdrop 0 --smooth 0 --emb 32 --batch 256 --mod-dropout 0.4 --shift 0.2 --ch-drop 0.1}"
  read -ra e_args <<< "$ecfg"; read -ra v_args <<< "$vcfg"; read -ra b_args <<< "$bcfg"
  # Put fixed epoch arguments last so VALENCE_ARGS may include the validation cap (160) without
  # accidentally overriding the selected median epoch for the final 80%-fit.
  job "paperholdout_emotion_${tag}_f${fold}" "$ew" "$es" --task emotion --fold "$fold" --folds 5 --split-seed "$split_seed" --seed "$seed" --selection-metric "$metric" "${e_args[@]}" --fixed-epochs --epochs "$emotion_epochs"
  job "paperholdout_valence_${tag}_f${fold}" "$vw" "$vs" --task valence --fold "$fold" --folds 5 --split-seed "$split_seed" --seed "$seed" --selection-metric "$metric" "${v_args[@]}" --fixed-epochs --epochs "$valence_epochs"
  job "paperholdout_binary_${tag}_f${fold}" "$bw" "$bs" --task binary --fold "$fold" --folds 5 --split-seed "$split_seed" --seed "$seed" --selection-metric "$metric" "${b_args[@]}" --fixed-epochs --epochs "$binary_epochs"
}

finalweights() {
  # Use the best windows from the latest three_paper summary (by mean outer-fold video accuracy),
  # then train on ALL participants. Epoch count is the median inner-validation best_epoch over
  # the 15 fold/seed runs for each chosen task/window. Override any *_FINAL_WINDOW_S/STRIDE_S if needed.
  local tag="${FINAL_TAG:-three_paper}"
  local ew="${EMOTION_FINAL_WINDOW_S:-30}" es="${EMOTION_FINAL_STRIDE_S:-15}"
  local vw="${VALENCE_FINAL_WINDOW_S:-20}" vs="${VALENCE_FINAL_STRIDE_S:-10}"
  local bw="${BINARY_FINAL_WINDOW_S:-30}" bs="${BINARY_FINAL_STRIDE_S:-15}"
  echo "Final all-participant windows: emotion=${ew}s/${es}s, valence=${vw}s/${vs}s, binary=${bw}s/${bs}s"
  local epoch_triplet
  epoch_triplet=$("${PYTHON[@]}" - "$tag" "$ew" "$es" "$vw" "$vs" "$bw" "$bs" "$ONLY" <<'PY'
import glob, json, re, statistics, sys

tag, *args = sys.argv[1:]
only = args.pop()
raw_specs = args
specs = [tuple(map(int, raw_specs[i:i+2])) for i in (0, 2, 4)]
values = []
for task, (window_s, stride_s) in zip(("emotion", "valence", "binary"), specs):
    pattern = f"runs/validate_{task}_{tag}_w{window_s}s{stride_s}_f*_s*/metrics.json"
    paths = sorted(glob.glob(pattern))
    if len(paths) != 15:
        raise SystemExit(f"Expected 15 validation metrics for {task} {window_s}s/{stride_s}s, found {len(paths)}. Run PLAN=validate first or set the correct FINAL_TAG/window values.")
    records = [json.load(open(path)) for path in paths]
    epochs = [r.get("selection", {}).get("best_epoch") for r in records]
    if any(epoch is None for epoch in epochs):
        raise SystemExit(f"Missing selection.best_epoch in one or more {task} metrics for {window_s}s/{stride_s}s")
    selected_for_fit = not only or re.search(only, f"final_{task}_{tag}") is not None
    for path, record, epoch in zip(paths, records, epochs):
        cap = (record.get("hyper") or {}).get("epochs")
        if selected_for_fit and cap is not None and int(epoch) >= int(cap):
            raise SystemExit(f"Selected epoch hit configured cap ({epoch}/{cap}) in {path}; rerun inner validation with a larger epoch cap before finalizing.")
    epoch = int(statistics.median(map(int, epochs)))
    print(f"{task}: {window_s}s/{stride_s}s, median selected epoch {epoch}", file=sys.stderr)
    values.append(epoch)
print(*values)
PY
  ) || exit $?
  read -r emotion_epochs valence_epochs binary_epochs <<< "$epoch_triplet"
  local dry_args=()
  ((DRY)) && dry_args+=(--dry)
  PLAN=fulltrain FINAL_TAG="$tag" \
    EMOTION_FINAL_EPOCHS="$emotion_epochs" VALENCE_FINAL_EPOCHS="$valence_epochs" BINARY_FINAL_EPOCHS="$binary_epochs" \
    EMOTION_FINAL_WINDOW_S="$ew" EMOTION_FINAL_STRIDE_S="$es" \
    VALENCE_FINAL_WINDOW_S="$vw" VALENCE_FINAL_STRIDE_S="$vs" \
    BINARY_FINAL_WINDOW_S="$bw" BINARY_FINAL_STRIDE_S="$bs" \
    FORCE=1 ONLY="$ONLY" CACHE_ONLY=0 bash "$0" "${dry_args[@]}"
}

confirm() {
  # Confirmation: the main result is five fixed subject folds x three training seeds.
  # BW/BS should be set to the strongest SCREEN result; default 20s/10s.
  local bw="${BW:-20}" bs="${BS:-10}" fold seed
  for fold in 0 1 2 3 4; do
    for seed in 1 2 3; do
      job "confirm_full_f${fold}_s${seed}" "$bw" "$bs" --fold "$fold" --seed "$seed"
      job "confirm_eeg_f${fold}_s${seed}" "$bw" "$bs" --fold "$fold" --seed "$seed" --modalities eeg
    done
  done
}
case "$PLAN" in screen) screen ;; tune) tune ;; refine) refine ;; memory) memory ;; memoryholdout) memoryholdout ;; validate) validate ;; paperholdout) paperholdout ;; fulltrain) fulltrain ;; finalweights) finalweights ;; confirm) confirm ;; *) echo "unknown plan: $PLAN"; exit 1 ;; esac

cache_of() { printf 'model/cache_timestamp_grid_v2_%ss_%ss.npz' "$1" "$2"; }
mkdir -p runs model
rm -rf runs/.claim
mkdir -p runs/.claim
rm -f runs/.failed
printf '\n%d run(s); GPU(s) %s; threads/run=%s; batch=%s; cache-workers=%s; plan=%s\n' "${#JOBS[@]}" "${GPUS[*]}" "$THREADS" "$BATCH" "$CACHE_WORKERS" "$PLAN"
((${#JOBS[@]})) || exit 0
# Build each window cache once, serially. The cache stores windows for all sensors.
declare -A SEEN
CACHE_FILES=()
for j in "${JOBS[@]}"; do
  IFS='|' read -r name w s extra <<< "$j"; c=$(cache_of "$w" "$s")
  [[ -n "${SEEN[$c]:-}" ]] && continue
  SEEN[$c]=1; CACHE_FILES+=("$c")
  if [[ -f "$c" && "$REBUILD_CACHES" != 1 ]]; then
    echo "[cache] ready $c"; continue
  fi
  if [[ "$REQUIRE_CACHES" == 1 ]]; then
    echo "ERROR: required cache missing: $c (server mode will not connect to the DB)." >&2
    exit 2
  fi
  if ((DRY)); then
    [[ -f "$c" ]] && echo "[cache] would rebuild $c" || echo "[cache] would build $c"
    continue
  fi
  cache_extra=(); cache_action="building"
  if [[ "$REBUILD_CACHES" == 1 ]]; then cache_extra+=(--rebuild); cache_action="rebuilding"; fi
  echo "[cache] $cache_action $c from the local database with $CACHE_WORKERS worker(s)"
  "${PYTHON[@]}" src/train_model.py --window-s "$w" --stride-s "$s" --workers "$CACHE_WORKERS" --cache "$c" --dry-run "${cache_extra[@]}" 2>&1 \
    | sed -u "s/^/[cache ${w}s_${s}s] /" | tee "runs/cache_${w}_${s}.log"
  cache_rc=${PIPESTATUS[0]}
  if ((cache_rc)); then echo "cache failed: $c (see runs/cache_${w}_${s}.log)"; exit 1; fi
done
if [[ "$CACHE_ONLY" == 1 ]]; then
  if ((DRY)); then echo "cache-only dry run: no cache was built and no training will start"; exit 0; fi
  if ((${#CACHE_FILES[@]})); then
    sha256sum "${CACHE_FILES[@]}" > "model/cache_manifest_${PLAN}.sha256"
    echo "\nCaches ready. Checksums: model/cache_manifest_${PLAN}.sha256"
    printf '  %s\n' "${CACHE_FILES[@]}"
  fi
  echo "cache-only mode complete; no training jobs launched"
  exit 0
fi
run_job() {
  local gpu=$1 name=$2 w=$3 s=$4 extra=$5
  local d="runs/$name" c; c=$(cache_of "$w" "$s")
  read -ra extra_args <<< "$extra"
  local cmd=("${PYTHON[@]}" src/train_model.py "${COMMON[@]}" "${BASE[@]}" --device "cuda:$gpu" --window-s "$w" --stride-s "$s" --out "$d" --cache "$c" "${extra_args[@]}")
  if ((DRY)); then printf '[cuda:%s] %s: ' "$gpu" "$name"; printf '%q ' "${cmd[@]}"; echo; return; fi
  mkdir -p "$d"; printf '%q ' "${cmd[@]}" > "$d/cmd.txt"
  echo "[cuda:$gpu] START $name"
  "${cmd[@]}" 2>&1 | sed -u "s/^/[$name cuda:$gpu] /" | tee "$d/stdout.log"
  local rc=${PIPESTATUS[0]}
  echo "# exit code $rc" | tee -a "$d/stdout.log"
  if ((rc)); then rm -f "$d/metrics.json"; echo "$name" >> runs/.failed; echo "[cuda:$gpu] FAILED $name";
  else echo "[cuda:$gpu] DONE $name"; fi
}
worker() {
  local gpu=$1 j name w s extra
  for j in "${JOBS[@]}"; do
    IFS='|' read -r name w s extra <<< "$j"
    mkdir "runs/.claim/$name" 2>/dev/null || continue
    run_job "$gpu" "$name" "$w" "$s" "$extra"
  done
}
if ((DRY)); then
  for j in "${JOBS[@]}"; do IFS='|' read -r n w s x <<< "$j"; run_job "${GPUS[0]}" "$n" "$w" "$s" "$x"; done
  exit 0
fi
for g in "${GPUS[@]}"; do worker "$g" & done
wait
if [[ -s runs/.failed ]]; then echo "Failed runs: $(tr '\n' ' ' < runs/.failed)"; fi
"${PYTHON[@]}" src/summarize.py --by video
if [[ "$PLAN" == memory ]]; then
  if [[ -s runs/.failed ]]; then
    echo "Memory sweep contains failed runs; refusing to rank an incomplete candidate set. Fix failures and rerun PLAN=memory with the same tag." >&2
    exit 1
  fi
  "${PYTHON[@]}" src/summarize_memory.py --root runs --tag "${MEMORY_SUMMARY_TAG:-${MEMORY_TAG:-memopt_20261127}}" \
    --max-drop "${MEMORY_MAX_DROP:-0.01}" \
    --baseline "emotion=${MEMORY_BASELINE_EMOTION:-1.5:128}" \
    --baseline "valence=${MEMORY_BASELINE_VALENCE:-2.0:32}" \
    --baseline "binary=${MEMORY_BASELINE_BINARY:-2.0:32}"
fi
