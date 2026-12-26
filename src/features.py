"""CAS feature battery for text: scaling laws, entropy, multifractality,
burstiness, and co-occurrence network topology. Language-agnostic."""
import re
import zlib
import math
import numpy as np

WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SENT_SPLIT_RE = re.compile(r"[.!?؟。！？…\n]+")

MIN_TOKENS = 60
MIN_CHARS = 80

# ---------------------------------------------------------------- tokenize

def tokenize(text: str):
    return WORD_RE.findall(text)

def sentences(text: str):
    return [s for s in SENT_SPLIT_RE.split(text) if s.strip()]

# ---------------------------------------------------------------- helpers

def shannon(p: np.ndarray, norm_base: float) -> float:
    p = p[p > 0]
    if len(p) == 0 or norm_base <= 0:
        return np.nan
    h = -float(np.sum(p * np.log(p)))
    return h / norm_base if norm_base > 0 else np.nan

def fit_slope(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 4 or np.std(x) == 0:
        return np.nan
    return float(np.polyfit(x, y, 1)[0])

def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])

# ---------------------------------------------------------------- scaling

def zipf_exponents(counts: np.ndarray):
    f = np.sort(np.asarray(counts, float))[::-1]
    f = f[f > 0]
    n = len(f)
    if n < 10:
        return np.nan, np.nan
    r = np.arange(1, n + 1, dtype=float)
    head = fit_slope(np.log(r[:min(500, n)]), np.log(f[:min(500, n)]))
    tail = np.nan
    if n >= 200:
        tail = fit_slope(np.log(r[100:min(1200, n)]), np.log(f[100:min(1200, n)]))
    return head, tail

def heaps_exponent(tokens):
    n = len(tokens)
    if n < 100:
        return np.nan
    seen = set()
    xs, ys = [], []
    marks = np.unique(np.logspace(np.log10(50), np.log10(n), 20).astype(int))
    for i, t in enumerate(tokens):
        seen.add(t)
        if marks.size and i + 1 == marks[0]:
            xs.append(math.log(i + 1)); ys.append(math.log(len(seen)))
            marks = marks[1:]
    return fit_slope(np.array(xs), np.array(ys))

# ---------------------------------------------------------------- DFA / MFDFA

def _segments(y: np.ndarray, s: int):
    nseg = len(y) // s
    segs = y[: nseg * s].reshape(nseg, s)
    t = np.arange(s, dtype=float)
    A = np.vstack([t, np.ones(s)]).T
    AtA_inv = np.linalg.inv(A.T @ A)
    coef = AtA_inv @ A.T @ segs.T          # (2, nseg)
    trend = (A @ coef).T                    # (nseg, s)
    resid = segs - trend
    return resid

def dfa(x: np.ndarray, min_s=8, max_s=None, n_scales=14):
    x = np.asarray(x, float)
    n = len(x)
    if n < 4 * min_s:
        return np.nan
    x = x - x.mean()
    y = np.cumsum(x)
    hi = max_s if max_s else n // 4
    scales = np.unique(np.logspace(np.log10(min_s), np.log10(hi), n_scales).astype(int))
    scales = scales[(scales >= min_s) & (scales <= n // 4)]
    if len(scales) < 4:
        return np.nan
    fs = []
    for s in scales:
        resid = _segments(y, int(s))
        fs.append(math.sqrt(np.mean(resid ** 2)))
    return fit_slope(np.log(scales.astype(float)), np.log(np.array(fs)))

def mfdfa_width(x: np.ndarray, q_min=-5, q_max=5, n_q=9, min_s=8, n_scales=10, max_n=1600):
    """Multifractal spectrum width via MF-DFA on a subsampled series."""
    x = np.asarray(x, float)
    if len(x) > max_n:
        step = len(x) / max_n
        x = x[:: int(step) + 1][:max_n]
    n = len(x)
    if n < 4 * min_s:
        return np.nan
    x = x - x.mean()
    y = np.cumsum(x)
    hi = n // 4
    scales = np.unique(np.logspace(np.log10(min_s), np.log10(hi), n_scales).astype(int))
    scales = scales[(scales >= min_s) & (scales <= n // 4)]
    if len(scales) < 4:
        return np.nan
    qs = np.linspace(q_min, q_max, n_q)
    hq = []
    for q in qs:
        fq = []
        for s in scales:
            resid = _segments(y, int(s))
            f2 = np.mean(resid ** 2, axis=1)
            f2 = f2[f2 > 0]
            if len(f2) == 0:
                fq.append(np.nan); continue
            if abs(q) < 1e-9:
                fq.append(math.exp(0.5 * np.mean(np.log(f2))))
            else:
                fq.append((np.mean(f2 ** (q / 2.0))) ** (1.0 / q))
        hq.append(fit_slope(np.log(scales.astype(float)), np.log(np.array(fq))))
    hq = np.array(hq)
    valid = np.isfinite(hq)
    if valid.sum() < 6:
        return np.nan
    qs_v, hq_v = qs[valid], hq[valid]
    alpha = np.gradient(qs_v * hq_v - 1.0, qs_v)          # tau = q*h(q)-1; alpha = dtau/dq
    a_min, a_max = np.nanmin(alpha), np.nanmax(alpha)
    return a_max - a_min

# ---------------------------------------------------------------- diversity

def mattr(tokens, win=100):
    n = len(tokens)
    if n < win:
        return np.nan
    ttrs = []
    for i in range(0, n - win + 1, win):
        ttrs.append(len(set(tokens[i:i + win])) / win)
    return float(np.mean(ttrs))

# ---------------------------------------------------------------- burstiness

def burstiness(intervals):
    tau = np.asarray(intervals, float)
    if len(tau) < 5:
        return np.nan, np.nan
    mu, sd = tau.mean(), tau.std()
    if mu + sd == 0:
        return np.nan, np.nan
    B = (sd - mu) / (sd + mu)
    M = pearson(tau[:-1], tau[1:]) if len(tau) >= 12 else np.nan
    return float(B), float(M)

# ---------------------------------------------------------------- network

def network_stats(tokens, top=200, win=2):
    from collections import Counter
    counts = Counter(tokens)
    vocab = [w for w, _ in counts.most_common(top)]
    if len(vocab) < 20:
        return (np.nan,) * 4
    idx = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    adj = [set() for _ in range(V)]
    deg = np.zeros(V, dtype=int)
    for pos, t in enumerate(tokens):
        if t not in idx:
            continue
        i = idx[t]
        for d in range(1, win + 1):
            for j in (pos - d, pos + d):
                if 0 <= j < len(tokens) and tokens[j] in idx:
                    k = idx[tokens[j]]
                    if k != i and k not in adj[i]:
                        adj[i].add(k)
    deg = np.array([len(a) for a in adj], dtype=float)
    E = int(deg.sum()) // 2
    density = 2.0 * E / (V * (V - 1)) if V > 1 else np.nan
    # clustering
    cs = []
    for i in range(V):
        nb = list(adj[i])
        di = len(nb)
        if di < 2:
            continue
        links = sum(1 for a in range(di) for b in range(a + 1, di) if nb[b] in adj[nb[a]])
        cs.append(2.0 * links / (di * (di - 1)))
    clust = float(np.mean(cs)) if cs else np.nan
    # assortativity: pearson of degrees at edge endpoints
    d1, d2 = [], []
    for i in range(V):
        for k in adj[i]:
            if i < k:
                d1.append(deg[i]); d2.append(deg[k])
    assort = pearson(np.array(d1), np.array(d2)) if len(d1) >= 10 else np.nan
    # degree distribution exponent (power-law fit)
    udeg, uc = np.unique(deg[deg >= 1], return_counts=True)
    deg_exp = fit_slope(np.log(udeg), np.log(uc.astype(float) / uc.sum())) if len(udeg) >= 4 else np.nan
    return float(density), float(clust), float(assort), float(deg_exp)

# ---------------------------------------------------------------- lz complexity

def lz_complexity(s: str) -> float:
    n = len(s)
    if n < 10:
        return np.nan
    i, k, l = 0, 1, 1
    c = 1
    while i + k < n:
        if s[i + k] == s[l + k - 1] if l + k - 1 < i + k else False:
            k += 1
            if i + k >= n:
                c += 1
                break
        else:
            if k > l:
                l = k
            i += 1
            if i == l:
                c += 1
                l += 1
                i = 0
            k = 1
            if i + k >= n:
                c += 1
                break
    return c * math.log(n, 2) / n

# ---------------------------------------------------------------- main battery

def compute_features(text: str):
    f = {}
    text = text.strip()
    f["n_chars"] = len(text)
    tokens = tokenize(text)
    f["n_tokens"] = len(tokens)
    f["mean_word_len"] = float(np.mean([len(t) for t in tokens])) if tokens else np.nan

    sent_list = sentences(text)
    if sent_list:
        sl = np.array([len(s) for s in sent_list], float)
        f["sent_len_mean"] = float(sl.mean())
        f["sent_len_cv"] = float(sl.std() / sl.mean()) if sl.mean() > 0 else np.nan
        f["sent_len_burst"] = burstiness(sl)[0]
        wps = np.array([len(WORD_RE.findall(s)) for s in sent_list], float)
        f["words_per_sent"] = float(wps.mean()) if wps.mean() > 0 else np.nan
    else:
        for k in ("sent_len_mean", "sent_len_cv", "sent_len_burst", "words_per_sent"):
            f[k] = np.nan

    chars = list(text)
    if len(chars) >= MIN_CHARS:
        punct = sum(1 for c in chars if not c.isalnum() and not c.isspace())
        f["punct_ratio"] = punct / len(chars)
        f["zlib_ratio"] = len(zlib.compress(text.encode("utf-8"), 6)) / max(len(text.encode("utf-8")), 1)
        f["lz_complexity"] = lz_complexity(text)
        # char-level entropy
        from collections import Counter
        cc = Counter(chars)
        p = np.array(list(cc.values()), float); p /= p.sum()
        f["H_char"] = shannon(p, math.log(len(cc)))
        f["H_char2"] = shannon(p, 1.0)
        # char bigram entropy
        bigrams = [text[i:i + 2] for i in range(len(text) - 1)]
        bc = Counter(bigrams)
        pb = np.array(list(bc.values()), float); pb /= pb.sum()
        f["H_bigram"] = shannon(pb, math.log(len(bc))) if len(bc) > 1 else np.nan
        # hurst on char ordinals
        step = max(1, len(chars) // 1500)
        series = np.array([ord(c) % 97 for c in chars[::step]], float)
        f["hurst_char"] = dfa(series)
    else:
        for k in ("punct_ratio", "zlib_ratio", "lz_complexity", "H_char",
                  "H_char2", "H_bigram", "hurst_char"):
            f[k] = np.nan

    if len(tokens) >= MIN_TOKENS:
        from collections import Counter
        counts = Counter(tokens)
        V = len(counts)
        p = np.array(list(counts.values()), float); p /= p.sum()
        f["H_word"] = shannon(p, math.log(V))
        f["H_word2"] = shannon(p, 1.0)
        f["simpson"] = 1.0 - float(np.sum(p ** 2))
        f["hapax_ratio"] = sum(1 for v in counts.values() if v == 1) / V
        f["zipf_head"], f["zipf_tail"] = zipf_exponents(np.array(list(counts.values())))
        f["heaps_exp"] = heaps_exponent(tokens)
        f["mattr"] = mattr(tokens)
        # word-rank series for DFA / MFDFA
        ranks = {w: i + 1 for i, (w, _) in enumerate(counts.most_common())}
        series = np.array([ranks[t] for t in tokens], float)
        f["hurst_word"] = dfa(series)
        f["mf_width"] = mfdfa_width(series)
        # rare-word burstiness
        rare = {w for w, v in counts.items() if v <= 2}
        pos = np.array([i for i, t in enumerate(tokens) if t in rare], float)
        if len(pos) >= 6:
            tau = np.diff(pos)
            f["burst_rare"], f["mem_rare"] = burstiness(tau)
        else:
            f["burst_rare"] = f["mem_rare"] = np.nan
        # word bigram entropy
        bigrams = list(zip(tokens[:-1], tokens[1:]))
        bc = Counter(bigrams)
        pb = np.array(list(bc.values()), float); pb /= pb.sum()
        f["H_bigram_word"] = shannon(pb, math.log(len(bc))) if len(bc) > 1 else np.nan
        # network
        f["net_density"], f["net_clust"], f["net_assort"], f["net_deg_exp"] = network_stats(tokens)
    else:
        for k in ("H_word", "H_word2", "simpson", "hapax_ratio", "zipf_head",
                  "zipf_tail", "heaps_exp", "mattr", "hurst_word", "mf_width",
                  "burst_rare", "mem_rare", "H_bigram_word", "net_density",
                  "net_clust", "net_assort", "net_deg_exp"):
            f[k] = np.nan
    return f

FEATURE_ORDER = [
    "n_chars", "n_tokens", "mean_word_len", "punct_ratio",
    "sent_len_mean", "sent_len_cv", "sent_len_burst", "words_per_sent",
    "zlib_ratio", "lz_complexity", "H_char", "H_char2", "H_bigram",
    "hurst_char", "H_word", "H_word2", "simpson", "hapax_ratio",
    "zipf_head", "zipf_tail", "heaps_exp", "mattr", "hurst_word",
    "mf_width", "burst_rare", "mem_rare", "H_bigram_word",
    "net_density", "net_clust", "net_assort", "net_deg_exp",
]
