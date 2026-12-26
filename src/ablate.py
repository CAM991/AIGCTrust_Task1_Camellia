"""Feature-family ablation: do CAS-specific families add value over simple stylometry?

Runs HistGBDT under the same GroupKFold protocol as train_model.py on feature subsets
and writes out/ablation.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "out")
sys.path.insert(0, HERE)
from train_model import load, cv_eval, FEAT  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402


def gbm():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=False, random_state=42)


def main():
    gids, y, X = load()
    fam = {
        "length_style": ["n_chars", "n_tokens", "mean_word_len", "punct_ratio",
                         "sent_len_mean", "sent_len_cv", "sent_len_burst", "words_per_sent"],
        "compression_entropy": ["zlib_ratio", "lz_complexity", "H_char", "H_char2", "H_bigram"],
        "diversity": ["H_word", "H_word2", "simpson", "hapax_ratio", "mattr", "H_bigram_word"],
        "scaling": ["zipf_head", "zipf_tail", "heaps_exp"],
        "long_range": ["hurst_char", "hurst_word", "mf_width", "burst_rare", "mem_rare"],
        "network": ["net_density", "net_clust", "net_assort", "net_deg_exp"],
    }
    basic = fam["length_style"] + fam["compression_entropy"] + fam["diversity"]
    variants = {
        "length_style_only": fam["length_style"],
        "non_cas_base": basic,
        "cas_only": fam["scaling"] + fam["long_range"] + fam["network"],
        "base_plus_scaling": basic + fam["scaling"],
        "base_plus_long_range": basic + fam["long_range"],
        "base_plus_network": basic + fam["network"],
        "full_battery": FEAT,
    }
    res = {}
    for name, cols in variants.items():
        j = [FEAT.index(n) for n in cols]
        acc, macro, per, cm, _ = cv_eval(gbm, X[:, j], y, gids, 5)
        res[name] = {"n_features": len(cols), "acc": float(acc), "macro_f1": float(macro)}
        print(f"{name:22s} n={len(cols):2d} acc={acc:.4f} macroF1={macro:.4f}", flush=True)
    with open(os.path.join(OUT, "ablation.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print("wrote out/ablation.json")


if __name__ == "__main__":
    main()
