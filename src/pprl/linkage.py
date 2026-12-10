"""Blocking, comparison and unsupervised classification on encodings.

No step looks at ground truth. Thresholds come from EM, as they would at a real linkage unit
that has no labels. Oracle-tuned results are reported separately and clearly marked as upper
bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .encoding import EncodingConfig, dice, field_slices


# ---------------------------------------------------------------- blocking
@dataclass(frozen=True)
class LSHConfig:
    bands: int = 24
    rows: int = 30        # bits per band. ~25% of bits are set, so two random records agree on a
                          # bit ~62% of the time: 30 rows keeps chance collisions near zero while a
                          # true match (~95% agreement) still hits at least one of 24 bands >99%.
    seed: int = 5


def _band_keys(packed: np.ndarray, cfg: LSHConfig) -> np.ndarray:
    bits = np.unpackbits(packed, axis=1)
    rng = np.random.default_rng(cfg.seed)
    idx = np.stack([rng.choice(bits.shape[1], size=cfg.rows, replace=False) for _ in range(cfg.bands)])
    weights = (np.int64(1) << np.arange(cfg.rows, dtype=np.int64))
    return (bits[:, idx].astype(np.int64) * weights).sum(axis=2)  # (n, bands) integer key per band


def hamming_lsh_pairs(a: np.ndarray, b: np.ndarray, cfg: LSHConfig, max_bucket: int = 200) -> np.ndarray:
    """Candidate (i, j) pairs sharing at least one band key (vectorised bucket join).

    Oversized buckets (e.g. the near-empty key of records with missing fields) are skipped
    rather than exploding into n*m pairs."""
    import pandas as pd

    ka, kb = _band_keys(a, cfg), _band_keys(b, cfg)
    band = np.repeat(np.arange(cfg.bands)[None, :], len(ka), axis=0)
    da = pd.DataFrame({"band": band.ravel(), "key": ka.ravel(), "i": np.repeat(np.arange(len(ka)), cfg.bands)})
    band = np.repeat(np.arange(cfg.bands)[None, :], len(kb), axis=0)
    db = pd.DataFrame({"band": band.ravel(), "key": kb.ravel(), "j": np.repeat(np.arange(len(kb)), cfg.bands)})
    sa = da.groupby(["band", "key"])["i"].transform("size")
    sb = db.groupby(["band", "key"])["j"].transform("size")
    da, db = da[sa <= max_bucket], db[sb <= max_bucket]
    m = da.merge(db, on=["band", "key"])
    if m.empty:
        return np.zeros((0, 2), dtype=np.int64)
    code = np.unique(m["i"].to_numpy(np.int64) * len(kb) + m["j"].to_numpy(np.int64))
    return np.stack([code // len(kb), code % len(kb)], axis=1)


def auto_lsh(a: np.ndarray, b: np.ndarray, budget_factor: float = 3.0, bands: int = 24, seed: int = 5,
             rows_grid=(40, 36, 32, 28, 24, 20, 16)) -> tuple[LSHConfig, np.ndarray]:
    """Label-free blocking calibration: the strictest band size whose candidate set reaches a
    budget of ``budget_factor x min(n_a, n_b)`` pairs. Every encoding gets the same blocking
    *effort* instead of a band size tuned for one scheme's bit density."""
    budget = budget_factor * min(len(a), len(b))
    last = None
    for rows in rows_grid:
        cfg = LSHConfig(bands=bands, rows=rows, seed=seed)
        pairs = hamming_lsh_pairs(a, b, cfg)
        last = (cfg, pairs)
        if len(pairs) >= budget:
            break
    return last


def block_keys_plain(df) -> list[str]:
    """Plaintext blocking baseline: first letter of surname + birth year (or month+day if year missing)."""
    return [f"{(f or '?')[:1].upper()}{(d or '')[:4]}" for f, d in zip(df["family"], df["dob"], strict=True)]


# ---------------------------------------------------------------- comparison
def compare(a: np.ndarray, b: np.ndarray, pairs: np.ndarray, enc: EncodingConfig) -> np.ndarray:
    """Dice per candidate pair. For FBF: one column per field; else a single column."""
    if len(pairs) == 0:
        return np.zeros((0, 1))
    pa, pb = a[pairs[:, 0]], b[pairs[:, 1]]
    if enc.scheme == "fbf":
        return np.stack([dice(pa[:, s], pb[:, s]) for s in field_slices(enc).values()], axis=1)
    if enc.scheme == "exact-hash":
        return (pa == pb).all(axis=1, keepdims=True).astype(float)
    return dice(pa, pb)[:, None]


# ---------------------------------------------------------------- classification
def best_scores(pairs: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Each A-record's best candidate score. Records with a partner score at match level, records
    without one (most of them in a real linkage) at the best non-match level, so this
    distribution separates far better than all candidate pairs do."""
    import pandas as pd

    return pd.DataFrame({"i": pairs[:, 0], "s": scores}).groupby("i")["s"].max().to_numpy()


def em_threshold(scores: np.ndarray, iters: int = 400, eps: float = 0.005, floor: float = 0.1) -> float:
    """Label-free Dice threshold: three-component Gaussian mixture in logit space.

    Error-free records score exactly 1.0 and form a point mass, separate from matches that
    carry typos (~0.9) and from non-matches. With two components, the "match" class collapses
    onto the spike and only perfect records link (F1 0.62 for CLK in our runs). Three
    components (non-match, imperfect match, exact match) avoid that. The threshold is where
    the non-match component's posterior falls below 0.5. Use it on ``best_scores``.
    """
    s = np.clip(scores.astype(float), 0.0, 1.0)
    x = np.log((s + eps) / (1 - s + eps))
    mu = np.quantile(x, [0.2, 0.6, 0.97])
    sd = np.full(3, x.std() / 2 + 1e-3)
    pi = np.full(3, 1 / 3)
    for _ in range(iters):
        dens = pi * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / sd
        resp = dens / np.maximum(dens.sum(axis=1, keepdims=True), 1e-300)
        nk = resp.sum(axis=0) + 1e-9
        pi, mu = nk / len(x), (resp * x[:, None]).sum(axis=0) / nk
        sd = np.maximum(np.sqrt((resp * (x[:, None] - mu) ** 2).sum(axis=0) / nk), floor)
    lo = int(np.argmin(mu))
    grid = np.linspace(mu.min(), x.max(), 4000)
    g = pi * np.exp(-0.5 * ((grid[:, None] - mu) / sd) ** 2) / sd
    below = np.flatnonzero(g[:, lo] / g.sum(axis=1) < 0.5)
    t = grid[below[0]] if len(below) else grid[-1]
    return float((np.exp(t) * (1 + eps) - eps) / (1 + np.exp(t)))


def fellegi_sunter_em(field_scores: np.ndarray, levels=(0.9, 0.7), iters: int = 300,
                      prior: float = 0.05) -> tuple[np.ndarray, dict]:
    """Classic Fellegi-Sunter with EM under conditional independence.

    Each field's Dice is discretised into agreement levels (exact-ish / partial / disagree);
    a field with no bits on either side is "missing" and contributes nothing. Returns match
    posteriors and the learned m/u probabilities.
    """
    n, f = field_scores.shape
    lvl = np.full((n, f), len(levels), dtype=int)
    for li in range(len(levels) - 1, -1, -1):
        lvl[field_scores >= levels[li]] = li
    L = len(levels) + 1
    onehot = np.zeros((n, f, L))
    onehot[np.arange(n)[:, None], np.arange(f)[None, :], lvl] = 1.0
    m = np.tile(np.linspace(0.8, 0.05, L), (f, 1))
    u = np.tile(np.linspace(0.05, 0.8, L), (f, 1))
    m, u = m / m.sum(1, keepdims=True), u / u.sum(1, keepdims=True)
    p = prior
    for _ in range(iters):
        lm = np.log(p) + (onehot * np.log(m)[None]).sum(axis=(1, 2))
        lu = np.log(1 - p) + (onehot * np.log(u)[None]).sum(axis=(1, 2))
        g = 1 / (1 + np.exp(np.clip(lu - lm, -50, 50)))
        p = float(np.clip(g.mean(), 1e-6, 1 - 1e-6))
        m = (g[:, None, None] * onehot).sum(0) + 1e-3
        u = ((1 - g)[:, None, None] * onehot).sum(0) + 1e-3
        m, u = m / m.sum(1, keepdims=True), u / u.sum(1, keepdims=True)
    return g, {"m": m.round(4).tolist(), "u": u.round(4).tolist(), "match_prior": round(p, 5)}


def one_to_one(pairs: np.ndarray, score: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Greedy best-first 1:1 assignment among accepted pairs (each record links at most once)."""
    order = np.argsort(-score[keep])
    cand = pairs[keep][order]
    used_a, used_b, out = set(), set(), []
    for i, j in cand:
        if i in used_a or j in used_b:
            continue
        used_a.add(int(i))
        used_b.add(int(j))
        out.append((int(i), int(j)))
    return np.array(out, dtype=np.int64).reshape(-1, 2)


# ---------------------------------------------------------------- evaluation
def quality(predicted: set[tuple[str, str]], truth: set[tuple[str, str]]) -> dict:
    tp = len(predicted & truth)
    p = tp / len(predicted) if predicted else 0.0
    r = tp / len(truth) if truth else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "links": len(predicted)}


def blocking_quality(pairs: np.ndarray, a_ids, b_ids, truth: set[tuple[str, str]], n_a: int, n_b: int) -> dict:
    cand = {(a_ids[i], b_ids[j]) for i, j in pairs}
    return {"candidate_pairs": len(pairs), "pairs_completeness": round(len(cand & truth) / len(truth), 4),
            "reduction_ratio": round(1 - len(pairs) / (n_a * n_b), 6)}
