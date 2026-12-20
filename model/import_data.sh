#!/usr/bin/bash

mkdir -p temp/

uv run src/importers/create_tables.py

if [ ! -f temp/e4_imported ]; then
    uv run src/importers/import_e4.py
    touch temp/e4_imported
fi

if [ ! -f temp/ecg_imported ]; then
    uv run src/importers/import_ecg_experiment.py
    touch temp/ecg_imported
fi

if [ ! -f temp/eeg_imported ]; then
    uv run src/importers/import_eeg_downsampled.py
    touch temp/eeg_imported
fi

if [ ! -f temp/xlsx_imported ]; then
    uv run src/importers/import_xlsx.py
    touch temp/xlsx_imported
fi

if [ ! -f temp/eeg_segments_built ]; then
    uv run src/importers/build_eeg_segments.py
    touch temp/eeg_segments_built
fi
