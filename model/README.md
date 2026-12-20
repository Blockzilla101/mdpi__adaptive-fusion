# Quality-weighted EEG + ECG + PPG fusion model

Data import and training code for the late-fusion network. See the top-level
[README](../README.md) for the whole flow.

```
db/                   MariaDB (MyRocks) container that holds the imported recordings
import_data.sh        creates the tables and imports the ECSMP recordings (once)
src/importers/        one importer per data source (E4, ECG, EEG, questionnaires)
src/visualize_data.py database helpers, signal-quality index, EEG <-> E4 clock alignment
src/train_model.py    windowing, training and evaluation of one model
src/find_session_offsets.py, export_tables.py, summarize*.py   analysis helpers
run_all.sh            the experiment plans used for the paper (search, validation, final fits)
three_paper.sbatch    Slurm example for the final sweep
```

## Quick reference

```sh
uv sync
cp .env.example .env                      # database connection
(cd db && ./rebuild.sh)                   # start MariaDB on port 3305
./import_data.sh                          # ECSMP data from extracted/ into the database

uv run src/train_model.py --task valence --window-s 20 --stride-s 10 --dry-run
uv run src/train_model.py --task valence --cv --folds 5
./run_all.sh --dry                        # list the jobs of a plan without running them
```

`train_model.py --help` lists every option. Each run writes `weights.npz`, `config.json`,
`model.pt` and `metrics.json` to its output folder, and a `cache_timestamp_grid_v2_<w>s_<s>s.npz`
window cache to `model/`. The weights and the cache are the inputs of `../accelerator`.

Tasks: `emotion` (six classes), `valence` (negative / neutral / positive), `binary`
(positive vs negative, neutral clips left out). Evaluation is subject-independent: the
participants of a validation fold are never seen in training.
