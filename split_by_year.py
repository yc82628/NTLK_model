"""
split_by_year.py — One-time conversion of the 8 GB Kaggle reviews CSV into
small, compressed per-year Parquet files.

    python split_by_year.py

Output (hive-style folders, so a run reads only the folder it needs):

    data/yearly/year=2019/lang=english/part-000.parquet
    data/yearly/year=2019/lang=other/part-000.parquet
    data/yearly/manifest.json            # rows per year / language

WHY
---
Every fresh pipeline run used to stream all ~21.7M rows of the CSV to keep a
50k sample. With the split, a run for one year reads only that year's English
file: a few hundred MB of columnar, compressed data instead of 8 GB of text.
Reviews are bucketed by the year they were WRITTEN (timestamp_created).

MEMORY: the CSV is streamed in blocks and each year/language buffer is flushed
to disk every FLUSH_ROWS rows. Defaults (64 MB blocks, 250k rows) peaked at
4.8 GB; on machines with a RAM budget under 7 GB (see hardware.py) it switches
to 16 MB blocks and 50k rows. Force either with --low-memory / --flush-rows.
Parsing was checked against pandas on the first 400k rows: identical rows,
order and text (multi-line reviews included).
"""

import argparse
import json
import os
import shutil
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

import config
import hardware

OUT_DIR = config.YEARLY_DIR
FLUSH_ROWS = 250_000
BLOCK_MB = 64
LOW_MEMORY_FLUSH_ROWS = 50_000
LOW_MEMORY_BLOCK_MB = 16
DROP_COLS = {"Unnamed: 0", ""}          # the CSV's saved pandas index


def _lang_bucket(lang: str) -> str:
    return "english" if lang == "english" else "other"


def main():
    global FLUSH_ROWS, BLOCK_MB, OUT_DIR
    parser = argparse.ArgumentParser(description="Split the reviews CSV by year")
    parser.add_argument("--low-memory", action="store_true",
                        help="small blocks and buffers (8 GB machines)")
    parser.add_argument("--flush-rows", type=int, help="rows buffered per "
                        "year/language before writing (default 250000)")
    parser.add_argument("--out", default=OUT_DIR, help=argparse.SUPPRESS)
    args = parser.parse_args()
    OUT_DIR = args.out
    budget = hardware.ram_budget(hardware.detect(gpu=False))
    if args.low_memory or (budget < 7 and not args.flush_rows):
        FLUSH_ROWS, BLOCK_MB = LOW_MEMORY_FLUSH_ROWS, LOW_MEMORY_BLOCK_MB
    if args.flush_rows:
        FLUSH_ROWS = args.flush_rows
    print(f"[SPLIT] RAM budget {budget:.1f} GB: {BLOCK_MB} MB blocks, "
          f"flush every {FLUSH_ROWS:,} rows")

    if os.path.exists(OUT_DIR):
        print(f"[SPLIT] Removing old {OUT_DIR}")
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR)

    header = pcsv.open_csv(config.REVIEWS_PATH).schema.names
    keep = [c for c in header if c not in DROP_COLS]

    skipped = []
    reader = pcsv.open_csv(
        config.REVIEWS_PATH,
        read_options=pcsv.ReadOptions(block_size=BLOCK_MB << 20),
        parse_options=pcsv.ParseOptions(
            newlines_in_values=True,      # reviews contain line breaks
            invalid_row_handler=lambda row: (skipped.append(row.number), "skip")[1],
        ),
        convert_options=pcsv.ConvertOptions(
            include_columns=keep,
            column_types={"review": pa.string(), "app_name": pa.string(),
                          "language": pa.string()},
        ),
    )

    writers, buffers, counts = {}, {}, {}
    schema = None

    def flush(key):
        nonlocal schema
        tables = buffers.pop(key, [])
        if not tables:
            return
        table = pa.concat_tables(tables)
        if key not in writers:
            year, lang = key
            folder = os.path.join(OUT_DIR, f"year={year}", f"lang={lang}")
            os.makedirs(folder, exist_ok=True)
            writers[key] = pq.ParquetWriter(
                os.path.join(folder, "part-000.parquet"), table.schema,
                compression="zstd",
            )
        writers[key].write_table(table)

    t0, n_rows, n_no_date = time.time(), 0, 0
    for batch in reader:
        table = pa.Table.from_batches([batch])
        n_rows += table.num_rows
        years = pc.year(pc.cast(table["timestamp_created"], pa.timestamp("s")))
        n_no_date += years.null_count
        table = table.append_column("_year", years)
        buckets = pc.if_else(pc.equal(table["language"], "english"),
                             "english", "other")
        table = table.append_column("_lang", buckets)

        for year in pc.unique(years).to_pylist():
            if year is None:
                continue
            for lang in ("english", "other"):
                mask = pc.and_(pc.equal(table["_year"], year),
                               pc.equal(table["_lang"], lang))
                part = table.filter(mask).drop_columns(["_year", "_lang"])
                if part.num_rows == 0:
                    continue
                key = (year, lang)
                buffers.setdefault(key, []).append(part)
                counts[key] = counts.get(key, 0) + part.num_rows
                if sum(t.num_rows for t in buffers[key]) >= FLUSH_ROWS:
                    flush(key)

        if n_rows % 2_000_000 < batch.num_rows:
            rate = n_rows / (time.time() - t0)
            print(f"[SPLIT] {n_rows:,} rows read ({rate:,.0f} rows/s)", flush=True)

    for key in list(buffers):
        flush(key)
    for w in writers.values():
        w.close()

    manifest = {
        "source": config.REVIEWS_PATH,
        "rows_read": n_rows,
        "rows_skipped_unparseable": len(skipped),
        "rows_without_date": n_no_date,
        "by_year": {
            str(y): {
                lang: counts.get((y, lang), 0) for lang in ("english", "other")
            }
            for y in sorted({y for y, _ in counts})
        },
    }
    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    mins = (time.time() - t0) / 60
    print(f"\n[SPLIT] Done in {mins:.1f} min: {n_rows:,} rows, "
          f"{len(skipped):,} unparseable rows skipped")
    print(f"{'year':>6} {'english':>12} {'other':>12} {'english MB':>11}")
    for y, c in manifest["by_year"].items():
        path = os.path.join(OUT_DIR, f"year={y}", "lang=english", "part-000.parquet")
        mb = os.path.getsize(path) / 2**20 if os.path.exists(path) else 0
        print(f"{y:>6} {c['english']:>12,} {c['other']:>12,} {mb:>11.0f}")


if __name__ == "__main__":
    main()
