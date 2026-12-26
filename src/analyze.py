"""CAS analysis over out/features.csv:
distribution comparison, effect sizes, JS divergence, PCA, HLT positioning."""
import argparse
import csv
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "out")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

FEAT = ["n_chars", "n_tokens", "mean_word_len", "punct_ratio",
        "sent_len_mean", "sent_len_cv", "sent_len_burst", "words_per_sent",
        "zlib_ratio", "lz_complexity", "H_char", "H_char2", "H_bigram",
        "hurst_char", "H_word", "H_word2", "simpson", "hapax_ratio",
        "zipf_head", "zipf_tail", "heaps_exp", "mattr", "hurst_word",
        "mf_width", "burst_rare", "mem_rare", "H_bigram_word",
        "net_density", "net_clust", "net_assort", "net_deg_exp"]

CLASS_NAMES = {0: "HWT", 1: "LGT", 2: "HLT"}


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
    nan_frac = np.isnan(X).mean(axis=0)
    # impute per-class medians (fall back to global)
    Xc = X.copy()
    for j in range(X.shape[1]):
        mask = np.isnan(Xc[:, j])
        if mask.any():
            for c in (0, 1, 2):
                cm = mask & (y == c)
                if cm.any():
                    med = np.nanmedian(Xc[:, j][y == c]) if np.isfinite(np.nanmedian(Xc[:, j][y == c])) else np.nanmedian(Xc[:, j])
                    Xc[cm, j] = med
            still = np.isnan(Xc[:, j])
            if still.any():
                Xc[still, j] = np.nanmedian(Xc[:, j])
    return gids, y, Xc, X, nan_frac


def js_div(a, b, bins=60):
    lo = min(a.min(), b.min()); hi = max(a.max(), b.max())
    if hi <= lo:
        return 0.0
    ha, _ = np.histogram(a, bins=bins, range=(lo, hi), density=True)
    hb, _ = np.histogram(b, bins=bins, range=(lo, hi), density=True)
    ha += 1e-12; hb += 1e-12
    ha /= ha.sum(); hb /= hb.sum()
    m = (ha + hb) / 2
    return float((stats.entropy(ha, m) + stats.entropy(hb, m)) / 2 / np.log(2))


def cohens_d(a, b):
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    if pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=None, help="path to features.csv")
    ap.add_argument("--subsample", type=int, default=4000,
                    help="per-class subsample for tests/tSNE speed")
    args = ap.parse_args()

    gids, y, Xc, X_raw, nan_frac = load(args.features)
    n = len(y)
    print(f"loaded {n} rows ({np.unique(y, return_counts=True)[1]} per class)")
    rng = np.random.default_rng(42)

    report = []
    print(f"\n{'feature':<16}{'d(H-L)':>9}{'d(H-R)':>9}{'d(L-R)':>9}"
          f"{'JS(H,L)':>9}{'JS(H,R)':>9}{'JS(L,R)':>9}  HLT pos")
    for j, name in enumerate(FEAT):
        if nan_frac[j] > 0.3:
            continue
        H, L, R = Xc[y == 0, j], Xc[y == 1, j], Xc[y == 2, j]
        dHL, dHR, dLR = cohens_d(H, L), cohens_d(H, R), cohens_d(L, R)
        sH = rng.choice(H, min(len(H), args.subsample), replace=False)
        sL = rng.choice(L, min(len(L), args.subsample), replace=False)
        sR = rng.choice(R, min(len(R), args.subsample), replace=False)
        jHL, jHR, jLR = js_div(sH, sL), js_div(sH, sR), js_div(sL, sR)
        pos = abs(dHR) / (abs(dHR) + abs(dLR)) if (abs(dHR) + abs(dLR)) > 0 else np.nan
        report.append((name, dHL, dHR, dLR, jHL, jHR, jLR, pos))
        print(f"{name:<16}{dHL:>9.3f}{dHR:>9.3f}{dLR:>9.3f}"
              f"{jHL:>9.3f}{jHR:>9.3f}{jLR:>9.3f}  {pos:.2f}")

    # ------------------------------------------------------------ PCA
    Xs = StandardScaler().fit_transform(Xc)
    pca = PCA(n_components=2, random_state=42).fit(Xs)
    Z = pca.transform(Xs)
    print(f"\nPCA explained variance: {pca.explained_variance_ratio_}")
    colors = {0: "#1f77b4", 1: "#d62728", 2: "#2ca02c"}
    fig, ax = plt.subplots(figsize=(7, 6))
    sub = rng.choice(n, min(n, 15000), replace=False)
    for c in (0, 1, 2):
        m = (y[sub] == c)
        ax.scatter(Z[sub, 0][m], Z[sub, 1][m], s=2, alpha=0.35,
                   c=colors[c], label=CLASS_NAMES[c], rasterized=True)
    cent = {c: Z[y == c].mean(axis=0) for c in (0, 1, 2)}
    for c in (0, 1, 2):
        ax.scatter(*cent[c], s=220, marker="*", c=colors[c], edgecolor="k", zorder=5)
    dHL = np.linalg.norm(cent[0] - cent[1]); dHR = np.linalg.norm(cent[0] - cent[2]); dLR = np.linalg.norm(cent[1] - cent[2])
    pos = dHR / (dHR + dLR)
    ax.set_title(f"PCA of CAS features (standardised)\n"
                 f"d(H,L)={dHL:.2f} d(H,R)={dHR:.2f} d(L,R)={dLR:.2f} | HLT position ratio={pos:.2f}",
                 fontsize=9)
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pca_scatter.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------ feature boxplots
    sig = sorted(report, key=lambda r: -abs(r[1]))[:12]
    fig, axes = plt.subplots(4, 3, figsize=(15, 13))
    for ax, (name, *_rest) in zip(axes.flat, sig):
        j = FEAT.index(name)
        data = [Xc[y == c, j] for c in (0, 1, 2)]
        bp = ax.boxplot(data, tick_labels=list(CLASS_NAMES.values()), showfliers=False, patch_artist=True)
        for patch, c in zip(bp["boxes"], colors.values()):
            patch.set_facecolor(c); patch.set_alpha(0.45)
        ax.set_title(name, fontsize=9)
        ax.tick_params(labelsize=8)
    fig.suptitle("Top-12 features by HWT-vs-LGT effect size")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "top_features_boxplot.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------ summary file
    with open(os.path.join(OUT, "feature_report.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["feature", "d_HWT_LGT", "d_HWT_HLT", "d_LGT_HLT",
                    "JS_HWT_LGT", "JS_HWT_HLT", "JS_LGT_HLT", "HLT_position_ratio",
                    "nan_frac"])
        for j, name in enumerate(FEAT):
            if nan_frac[j] > 0.3:
                w.writerow([name, "", "", "", "", "", "", "", f"{nan_frac[j]:.3f}"])
            else:
                r = next(x for x in report if x[0] == name)
                w.writerow([name] + [f"{v:.4f}" for v in r[1:]] + [f"{nan_frac[j]:.3f}"])
    print(f"\nwrote out/feature_report.csv and figures/")
    print(f"PCA2 centroid HLT position ratio (0=HWT, 1=LGT): {pos:.3f}")


if __name__ == "__main__":
    main()
