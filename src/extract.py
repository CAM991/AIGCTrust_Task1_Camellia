"""Parallel CAS feature extraction over train.json -> out/features.csv."""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import compute_features, FEATURE_ORDER  # noqa: E402

DATA = "/Users/orangebright/Desktop/AIGCTrustDetect/测试/train.json"
OUT = os.path.join(os.path.dirname(HERE), "out", "features.csv")

FIELD_LABEL = [("human_written_text", 0), ("llm_generated_text", 1), ("llm_refined_text", 2)]


def work(record):
    rows = []
    for field, label in FIELD_LABEL:
        feat = compute_features(record[field])
        row = {"group_id": record["group_id"], "label": label}
        for k in FEATURE_ORDER:
            v = feat.get(k, float("nan"))
            row[k] = round(v, 6) if isinstance(v, float) else v
        rows.append(row)
    return rows


def parse_records(path, limit=None):
    with open(path, "rb") as fh:
        data = fh.read().decode("utf-8")
    dec = json.JSONDecoder()
    i = 0
    while data[i] in " \t\r\n[":
        i += 1
    n = 0
    while i < len(data):
        obj, end = dec.raw_decode(data, i)
        yield obj
        n += 1
        if limit and n >= limit:
            return
        i = end
        while i < len(data) and data[i] in " \t\r\n,":
            i += 1
        if i < len(data) and data[i] == "]":
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="max records to process")
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    args = ap.parse_args()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    header = ["group_id", "label"] + FEATURE_ORDER
    t0 = time.time()
    n_rows = 0
    n_rec = 0

    with mp.Pool(args.workers) as pool, open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        for rows in pool.imap_unordered(work, parse_records(DATA, args.limit), chunksize=32):
            w.writerows(rows)
            n_rows += len(rows)
            n_rec += 1
            if n_rec % 200 == 0:
                el = time.time() - t0
                print(f"{n_rec} records / {n_rows} rows in {el:.0f}s "
                      f"({n_rows / el:.1f} rows/s)", flush=True)
    el = time.time() - t0
    print(f"DONE: {n_rec} records, {n_rows} rows in {el:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
