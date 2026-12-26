"""Group-aware 3-class classification on CAS features: LightGBM + LogisticRegression."""
import argparse
import csv
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "out")

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

FEAT = ["n_chars", "n_tokens", "mean_word_len", "punct_ratio",
        "sent_len_mean", "sent_len_cv", "sent_len_burst", "words_per_sent",
        "zlib_ratio", "lz_complexity", "H_char", "H_char2", "H_bigram",
        "hurst_char", "H_word", "H_word2", "simpson", "hapax_ratio",
        "zipf_head", "zipf_tail", "heaps_exp", "mattr", "hurst_word",
        "mf_width", "burst_rare", "mem_rare", "H_bigram_word",
        "net_density", "net_clust", "net_assort", "net_deg_exp"]


def load(path=None):
    path = path or os.path.join(OUT, "features.csv")
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    gids = np.array([r["group_id"] for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    X = np.array([[float(r[k]) if r[k] not in ("", "nan") else np.nan for k in FEAT]
                  for r in rows], dtype=float)
    for j in range(X.shape[1]):
        mask = np.isnan(X[:, j])
        if mask.any():
            med = np.nanmedian(X[~mask, j]) if (~mask).any() else 0.0
            X[mask, j] = med
    return gids, y, X


def cv_eval(model_fn, X, y, gids, n_splits=5, seed=42):
    gkf = GroupKFold(n_splits=n_splits)
    pred = np.zeros(len(y), dtype=int)
    for tr, te in gkf.split(X, y, groups=gids):
        m = model_fn()
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    acc = accuracy_score(y, pred)
    macro = f1_score(y, pred, average="macro")
    per = f1_score(y, pred, average=None)
    cm = confusion_matrix(y, pred)
    return acc, macro, per, cm, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=None, help="path to features.csv")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    gids, y, X = load(args.features)
    print(f"X: {X.shape}, labels: {dict(zip(*np.unique(y, return_counts=True)))}")

    def gbm_fn():
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
            l2_regularization=1.0, early_stopping=False, random_state=42)

    acc, macro, per, cm, pred = cv_eval(gbm_fn, X, y, gids, args.folds)
    print(f"\nHistGBDT  GroupKFold({args.folds}): acc={acc:.4f} macro-F1={macro:.4f}")
    print("per-class F1 [HWT, LGT, HLT]:", np.round(per, 4))
    print("confusion (rows=true):\n", cm)
    print("  HLT->LGT confusion:", cm[2, 1], f"({cm[2, 1]/cm[2].sum():.2%}) | "
          "LGT->HLT:", cm[1, 2], f"({cm[1, 2]/cm[1].sum():.2%})")

    def lr_fn():
        return LogisticRegression(max_iter=2000, C=1.0)
    acc2, macro2, per2, cm2, _ = cv_eval(lr_fn, X, y, gids, args.folds)
    print(f"\nLogisticRegression: acc={acc2:.4f} macro-F1={macro2:.4f} per-class={np.round(per2, 4)}")
    print("confusion:\n", cm2)

    # permutation importances from full-data fit (subsample for speed)
    m = gbm_fn()
    m.fit(X, y)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y), min(len(y), 20000), replace=False)
    pi = permutation_importance(m, X[idx], y[idx], n_repeats=5, random_state=42, n_jobs=-1)
    imp = sorted(zip(FEAT, pi.importances_mean), key=lambda t: -t[1])
    print("\ntop-15 permutation importances:")
    for name, v in imp[:15]:
        print(f"  {name:<16}{v:>8.4f}")

    with open(os.path.join(OUT, "cv_results.json"), "w") as fh:
        json.dump({
            "histgbdt": {"acc": acc, "macro_f1": macro, "per_class_f1": per.tolist(),
                         "confusion": cm.tolist()},
            "logreg": {"acc": acc2, "macro_f1": macro2, "per_class_f1": per2.tolist(),
                       "confusion": cm2.tolist()},
            "histgbdt_perm_importances": [[name, float(v)] for name, v in imp],
        }, fh, indent=2)
    print(f"\nwrote out/cv_results.json")


if __name__ == "__main__":
    main()
