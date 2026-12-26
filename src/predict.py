"""Fit final models on official training features, predict competition test set,
write prediction.json. All statistics (imputation medians, model params) come
from the training set only; test texts are processed one at a time."""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import compute_features, FEATURE_ORDER  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

TRAIN_CSV = os.path.join(os.path.dirname(HERE), "out", "features.csv")
DEFAULT_TEST = "/Users/orangebright/Desktop/AIGCTrustDetect/测试/testp2.json"
OUT_DIR = os.path.join(os.path.dirname(HERE), "out")


def load_train(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    y = np.array([int(r["label"]) for r in rows])
    X = np.array([[float(r[k]) if r[k] not in ("", "nan") else np.nan
                   for k in FEATURE_ORDER] for r in rows], dtype=float)
    medians = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        mask = np.isnan(X[:, j])
        med = float(np.nanmedian(X[~mask, j])) if (~mask).any() else 0.0
        medians[j] = med
        if mask.any():
            X[mask, j] = med
    return X, y, medians


def parse_test(path):
    with open(path, "rb") as fh:
        data = fh.read().decode("utf-8")
    dec = json.JSONDecoder()
    i = 0
    while data[i] in " \t\r\n[":
        i += 1
    while i < len(data):
        obj, end = dec.raw_decode(data, i)
        yield obj
        i = end
        while i < len(data) and data[i] in " \t\r\n,":
            i += 1
        if i < len(data) and data[i] == "]":
            return


def work(record):
    feat = compute_features(record["text"])
    return record["id"], [feat.get(k, np.nan) for k in FEATURE_ORDER]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=DEFAULT_TEST)
    ap.add_argument("--train-csv", default=TRAIN_CSV)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    ap.add_argument("--tag", default="p2", help="output file tag")
    args = ap.parse_args()

    X, y, medians = load_train(args.train_csv)
    print(f"train features: {X.shape}, classes: {np.bincount(y)}")

    gbm = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=False, random_state=42)
    lr = LogisticRegression(max_iter=2000, C=1.0)
    t0 = time.time()
    gbm.fit(X, y)
    lr.fit(X, y)
    print(f"models fitted in {time.time()-t0:.0f}s")

    # ---- extract test features (order-preserving)
    order, feats = [], []
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        for tid, feat in pool.imap_unordered(work, parse_test(args.test), chunksize=16):
            order.append(tid)
            feats.append(feat)
    Xt = np.array(feats, dtype=float)
    for j in range(Xt.shape[1]):
        mask = np.isnan(Xt[:, j])
        if mask.any():
            Xt[mask, j] = medians[j]
    print(f"test features: {Xt.shape} in {time.time()-t0:.0f}s")

    pg = gbm.predict(Xt)
    pl = lr.predict(Xt)
    # majority vote, ties -> HGBT
    pv = np.where(pg == pl, pg, pg)
    agree = float((pg == pl).mean())
    print(f"HGBT vs LogReg agreement: {agree:.3f}")

    # ---- validate ids against test file
    test_ids = [o["id"] for o in parse_test(args.test)]
    assert set(order) == set(test_ids), "id mismatch between extracted and test file"
    assert len(order) == len(test_ids) and len(set(order)) == len(order), "duplicate ids"
    pos = {tid: i for i, tid in enumerate(test_ids)}
    idx = [pos[t] for t in order]

    def write(pred, name):
        out = [{"id": tid, "label": int(pred[idx[k]])} for k, tid in enumerate(order)]
        out.sort(key=lambda d: pos[d["id"]])
        path = os.path.join(OUT_DIR, name)
        with open(path, "w") as fh:
            json.dump(out, fh)
        print(f"wrote {path} ({len(out)} entries)")
        return out

    write(pg, f"prediction_gbm_{args.tag}.json")
    write(pl, f"prediction_lr_{args.tag}.json")
    final = write(pv, f"prediction_{args.tag}.json")

    # final answer must be named prediction.json at project root of submission
    root = os.path.join(os.path.dirname(HERE), "prediction.json")
    with open(root, "w") as fh:
        json.dump(final, fh)
    print(f"wrote {root}")

    with open(os.path.join(OUT_DIR, "test_stats.json"), "w") as fh:
        json.dump({
            "n_test": len(order),
            "gbm_lr_agreement": agree,
            "label_counts": {str(c): int((pv == c).sum()) for c in (0, 1, 2)},
        }, fh, indent=2)


if __name__ == "__main__":
    main()
