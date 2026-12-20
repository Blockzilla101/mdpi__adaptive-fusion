"""Create the Empatica E4 tables in MariaDB.

Same tables, columns and types as the InnoDB version (including the AUTO_INCREMENT `id` and the
(participant_id, timestamp) index). Only the storage changes: the MariaDB RocksDB (MyRocks) engine,
with the data and each index placed in their own column family so they can be tuned separately.

Usage:
    uv run create_tables.py [--drop] [--engine rocksdb|innodb]

Where the space and speed come from (server side, my.cnf [mariadb]; the table definitions cannot
do this by themselves):
    plugin_load_add = ha_rocksdb
    rocksdb_block_cache_size = 8G          # of your 22 GB; leave the rest for Python
    # default CF: LZ4 on upper levels, ZSTD on the bottom level (where ~90 % of the data lives)
    rocksdb_default_cf_options = block_based_table_factory={cache_index_and_filter_blocks=1;filter_policy=bloomfilter:10:false;whole_key_filtering=0;block_size=16384};compression=kLZ4Compression;bottommost_compression=kZSTD;level_compaction_dynamic_level_bytes=true;write_buffer_size=128m;target_file_size_base=128m;optimize_filters_for_hits=true
    # cf_data = the primary keys (the rows): big blocks compress better for sequential scans
    # cf_idx  = the secondary indexes: small blocks, prefix bloom filter for (participant_id, ts) lookups
    rocksdb_override_cf_options = cf_data={block_based_table_factory={block_size=65536};compression=kLZ4Compression;bottommost_compression=kZSTD;bottommost_compression_opts=-14:6:0;write_buffer_size=256m;target_file_size_base=256m};cf_idx={block_based_table_factory={block_size=8192;filter_policy=bloomfilter:10:false;whole_key_filtering=0};prefix_extractor=capped:20;compression=kLZ4Compression;bottommost_compression=kZSTD}
    rocksdb_max_background_jobs = 6
    rocksdb_max_row_locks = 1073741824     # default 1 M aborts big import transactions
    rocksdb_bytes_per_sync = 1048576
    rocksdb_wal_bytes_per_sync = 1048576
If you do not set the override line, the column families are created with the default options,
which still works.

Connection settings come from env vars (defaults in brackets):
    DB_HOST [127.0.0.1]  DB_PORT [3306]  DB_USER [root]
    DB_PASSWORD []       DB_NAME [e4]
"""

import argparse
import os
import re
import pymysql
from dotenv import load_dotenv

load_dotenv()

# Every table: timestamp (UTC, microsecond precision), participant_id, + CSV columns.
# 64 Hz BVP/ACC needs 15.625 ms resolution, hence DATETIME(6).
BASE = """
CREATE TABLE IF NOT EXISTS {name} (
    id             BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    `timestamp`    DATETIME(6)     NOT NULL,
    participant_id VARCHAR(32)     NOT NULL,
{cols}
    PRIMARY KEY (id) COMMENT 'cfname=cf_data',
    KEY idx_participant_ts (participant_id, `timestamp`) COMMENT 'cfname=cf_idx'
) ENGINE={engine} DEFAULT CHARSET=utf8mb4
"""

TABLES = {
    "e4_acc": "    acc_x SMALLINT NOT NULL,  -- 1/64 g\n"
    "    acc_y SMALLINT NOT NULL,\n"
    "    acc_z SMALLINT NOT NULL,",
    "e4_bvp": "    bvp DOUBLE NOT NULL,",
    "e4_eda": "    eda DOUBLE NOT NULL,  -- microsiemens",
    "e4_temp": "    temp DOUBLE NOT NULL,  -- degrees Celsius",
    "e4_hr": "    hr DOUBLE NOT NULL,  -- bpm",
    "e4_ibi": "    ibi DOUBLE NOT NULL,  -- seconds since previous beat",
    # tags.csv only holds event times, so no extra columns
    "e4_tags": "    note VARCHAR(255) NULL,",
    "eeg_video_segments": (
        "    file_id BIGINT UNSIGNED NOT NULL,\n"
        "    segment_type VARCHAR(24) NOT NULL,  -- rest_eyes_closed, rest_eyes_open, video, recovery\n"
        "    seq SMALLINT NOT NULL,  -- 1..6 for video/recovery (watching order)\n"
        "    emotion VARCHAR(16) NULL,\n"
        "    start_sample INT UNSIGNED NOT NULL,  -- half-open [start, end)\n"
        "    end_sample INT UNSIGNED NOT NULL,\n"
        "    n_samples INT UNSIGNED NOT NULL,\n"
        "    end_time DATETIME(6) NOT NULL,\n"
        "    duration_s DOUBLE NOT NULL,\n"
        "    start_code SMALLINT NULL,\n"
        "    end_code SMALLINT NULL,\n"
        "    note VARCHAR(96) NULL,\n"
        "    KEY idx_file (file_id, segment_type, seq) COMMENT 'cfname=cf_idx',"
    ),
    "scale_erq": (
        "    complete VARCHAR(16) NULL,\n"
        + "".join(f"    q{i} SMALLINT NULL,\n" for i in range(1, 11))
        + "    es_score SMALLINT NULL,  -- expressive suppression\n"
        + "    cr_score SMALLINT NULL,  -- cognitive reappraisal"
    ),
    "scale_sds": (
        "    complete VARCHAR(16) NULL,\n"
        + "".join(f"    q{i} SMALLINT NULL,\n" for i in range(1, 21))
        + "    sds_score DOUBLE NULL,"
    ),
    "scale_poms": (
        "    complete VARCHAR(16) NULL,\n"
        + "".join(f"    q{i} SMALLINT NULL,\n" for i in range(1, 41))
        + "    tension SMALLINT NULL,\n    anger SMALLINT NULL,\n"
        + "    fatigue SMALLINT NULL,\n    depression SMALLINT NULL,\n"
        + "    vigor SMALLINT NULL,\n    confusion SMALLINT NULL,\n"
        + "    esteem SMALLINT NULL,\n    tmd SMALLINT NULL,"
    ),
    "scale_psqi": (
        "    complete VARCHAR(16) NULL,\n"
        "    q1_bedtime TIME NULL,\n"
        "    q2_latency_min SMALLINT NULL,\n"
        "    q3_waketime TIME NULL,\n"
        "    q4_sleep_hours DOUBLE NULL,\n"
        + "".join(f"    q5{c} SMALLINT NULL,\n" for c in "abcdefghij")
        + "    q5j_reason TEXT NULL,\n"
        "    q6 SMALLINT NULL,\n    q7 SMALLINT NULL,\n    q8 SMALLINT NULL,\n"
        "    q9 SMALLINT NULL,\n"
        "    a_sleep_quality SMALLINT NULL,\n"
        "    b_sleep_latency SMALLINT NULL,\n"
        "    c_sleep_duration SMALLINT NULL,\n"
        "    d_sleep_efficiency SMALLINT NULL,\n"
        "    e_sleep_disorders SMALLINT NULL,\n"
        "    f_hypnotic SMALLINT NULL,\n"
        "    g_daytime_dysfunction SMALLINT NULL,\n"
        "    psqi SMALLINT NULL,"
    ),
    "scale_cesaf": (
        "    complete VARCHAR(16) NULL,\n"
        + "".join(
            f"    v{k}_{e} SMALLINT NULL,\n"
            for k in range(1, 7)
            for e in ("neutral", "fear", "sad", "happy", "anger", "disgust")
        )
        + "    fatigue SMALLINT NULL,\n"
        + "".join(f"    order_{i} VARCHAR(16) NULL,\n" for i in range(1, 6))
        + "    order_6 VARCHAR(16) NULL,"
    ),
    "sleep_quality": (
        "    ecg_complete VARCHAR(16) NULL,\n"
        "    wake_time DATETIME(6) NULL,\n"
        "    signal_quality VARCHAR(32) NULL,\n"
        "    data_collection_h DOUBLE NULL,\n"
        "    time_in_bed_h DOUBLE NULL,\n"
        "    sleep_duration_h DOUBLE NULL,\n"
        "    deep_sleep_h DOUBLE NULL,\n"
        "    light_sleep_h DOUBLE NULL,\n"
        "    rem_h DOUBLE NULL,\n"
        "    wake_h DOUBLE NULL,\n"
        "    deep_sleep_onset_min DOUBLE NULL,\n"
        "    sleep_efficiency DOUBLE NULL,\n"
        "    apnea_index DOUBLE NULL,\n"
        "    apnea_type VARCHAR(64) NULL,\n"
        "    remarks TEXT NULL,"
    ),
    "subjects": (
        "    sex VARCHAR(16) NULL,\n"
        "    age SMALLINT NULL,\n"
        "    eeg_complete VARCHAR(32) NULL,\n"
        "    e4_complete VARCHAR(32) NULL,\n"
        "    ecg_complete VARCHAR(32) NULL,\n"
        "    video_1 VARCHAR(16) NULL,\n"
        "    video_2 VARCHAR(16) NULL,\n"
        "    video_3 VARCHAR(16) NULL,\n"
        "    video_4 VARCHAR(16) NULL,\n"
        "    video_5 VARCHAR(16) NULL,\n"
        "    video_6 VARCHAR(16) NULL,\n"
        "    experiment_order TINYINT NULL,  -- 1 = cantab then video, 2 = video then cantab\n"
        "    remarks TEXT NULL,"
    ),
    "eeg_downsample_files": (
        "    file_name VARCHAR(255) NOT NULL,\n"
        "    fs DOUBLE NOT NULL,\n"
        "    n_samples INT UNSIGNED NOT NULL,\n"
        "    n_channels SMALLINT UNSIGNED NOT NULL,\n"
        "    channel_names TEXT NULL,\n"
        "    start_source VARCHAR(16) NOT NULL,"
    ),
    "eeg_downsample": (
        "    file_id BIGINT UNSIGNED NOT NULL,\n"
        "    sample_index INT UNSIGNED NOT NULL,\n"
        + "".join(
            f"    ch{i} DOUBLE NULL,\n" for i in range(1, 11)
        )  # 8 channel columns
        + "    KEY idx_file (file_id, sample_index) COMMENT 'cfname=cf_idx',"
    ),
    "eeg_events": (
        "    file_id BIGINT UNSIGNED NOT NULL,\n"
        "    sample_index INT UNSIGNED NOT NULL,\n"
        "    code INT NOT NULL,\n"
        "    label VARCHAR(64) NULL,\n"
        "    raw_value DOUBLE NULL,"
        "    KEY idx_file (file_id) COMMENT 'cfname=cf_idx',"
    ),
    "ecg_sleep_files": (
        "    file_name VARCHAR(255) NOT NULL,\n"
        "    stop_time DATETIME(6) NOT NULL,\n"
        "    fs DOUBLE NOT NULL,\n"
        "    n_samples INT UNSIGNED NOT NULL,\n"
        "    header BLOB NULL,\n"
        "    trailer BLOB NULL,"
    ),
    "ecg_sleep": (
        "    file_id BIGINT UNSIGNED NOT NULL,\n"
        "    ecg SMALLINT UNSIGNED NOT NULL,  -- raw 12-bit ADC counts\n"
        "    KEY idx_file (file_id) COMMENT 'cfname=cf_idx',"
    ),
    "ecg_experiment_files": (
        "    file_name VARCHAR(255) NOT NULL,\n"
        "    stop_time DATETIME(6) NOT NULL,\n"
        "    fs DOUBLE NOT NULL,\n"
        "    n_samples INT UNSIGNED NOT NULL,\n"
        "    header BLOB NULL,\n"
        "    trailer BLOB NULL,"
    ),
    "ecg_experiment": (
        "    file_id BIGINT UNSIGNED NOT NULL,\n"
        "    ecg SMALLINT UNSIGNED NOT NULL,  -- raw 12-bit ADC counts\n"
        "    KEY idx_file (file_id) COMMENT 'cfname=cf_idx',"
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", action="store_true", help="drop tables first")
    ap.add_argument("--engine", default="rocksdb", choices=["rocksdb", "innodb"])
    args = ap.parse_args()

    conn = pymysql.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        charset="utf8mb4",
        autocommit=True,
    )
    db = os.getenv("DB_NAME", "e4")
    with conn.cursor() as cur:
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{db}` CHARACTER SET utf8mb4")
        cur.execute(f"USE `{db}`")
        engine = args.engine.upper()
        cur.execute(
            "SELECT SUPPORT FROM information_schema.ENGINES WHERE ENGINE = %s",
            (engine,),
        )
        row = cur.fetchone()
        if not row or row[0] == "NO":
            raise SystemExit(
                f"engine {engine} is not available. For RocksDB run "
                f"INSTALL SONAME 'ha_rocksdb'; (or add plugin_load_add = ha_rocksdb "
                f"to my.cnf) and restart MariaDB, or use --engine innodb."
            )
        for name, cols in TABLES.items():
            if args.drop:
                cur.execute(f"DROP TABLE IF EXISTS {name}")
            sql = BASE.format(name=name, cols=cols, engine=engine)
            if engine != "ROCKSDB":
                sql = re.sub(r" COMMENT 'cfname=[a-z_]+'", "", sql)
            cur.execute(sql)
            print(f"ok: {name}")
    conn.close()


if __name__ == "__main__":
    main()
