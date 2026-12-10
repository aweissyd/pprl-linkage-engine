"""One linkage run: encode -> block -> compare -> classify (label-free) -> 1:1 -> score."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import FIELDS, LinkageData
from .encoding import Encoder, EncodingConfig, normalise, qgrams
from .linkage import (
    auto_lsh,
    best_scores,
    block_keys_plain,
    blocking_quality,
    compare,
    em_threshold,
    fellegi_sunter_em,
    one_to_one,
    quality,
)


@dataclass
class LinkResult:
    scheme: str
    params: dict
    links: set[tuple[str, str]]
    blocking: dict
    quality: dict
    threshold: float | None = None
    oracle: dict | None = None
    timings: dict = field(default_factory=dict)
    encodings: tuple[np.ndarray, np.ndarray] | None = None


def _oracle(pairs, score, a_ids, b_ids, truth, grid) -> dict:
    """Best achievable F1 for this score with a threshold chosen WITH labels (upper bound only)."""
    best = {"f1": -1.0}
    for t in grid:
        m = one_to_one(pairs, score, score >= t)
        q = quality({(a_ids[i], b_ids[j]) for i, j in m}, truth)
        if q["f1"] > best["f1"]:
            best = {**q, "threshold": round(float(t), 3)}
    return best


def link_encoded(data: LinkageData, cfg: EncodingConfig, secret: bytes, with_oracle: bool = True,
                 keep_encodings: bool = False) -> LinkResult:
    a_ids, b_ids = data.a["rec_id"].to_numpy(), data.b["rec_id"].to_numpy()
    t0 = time.perf_counter()
    enc = Encoder(secret, cfg)
    A, B = enc.encode(data.a), enc.encode(data.b)
    t_enc = time.perf_counter() - t0

    if cfg.scheme == "exact-hash":
        ka = {r.tobytes(): i for i, r in enumerate(A)}
        m = np.array([(ka[r.tobytes()], j) for j, r in enumerate(B) if r.tobytes() in ka], dtype=np.int64).reshape(-1, 2)
        links = {(a_ids[i], b_ids[j]) for i, j in m}
        return LinkResult(cfg.scheme, cfg.public(), links, {"method": "hash equality join"},
                          quality(links, data.true_links), timings={"encode_s": round(t_enc, 2)})

    t1 = time.perf_counter()
    lsh, pairs = auto_lsh(A, B)
    blocking = {"lsh_bands": lsh.bands, "lsh_rows": lsh.rows,
                **blocking_quality(pairs, a_ids, b_ids, data.true_links, len(A), len(B))}
    scores = compare(A, B, pairs, cfg)
    t2 = time.perf_counter()
    if cfg.scheme == "fbf":
        post, _ = fellegi_sunter_em(scores)
        score, keep, threshold = post, post >= 0.5, None
    else:
        score = scores[:, 0]
        threshold = em_threshold(best_scores(pairs, score))
        keep = score >= threshold
    m = one_to_one(pairs, score, keep)
    links = {(a_ids[i], b_ids[j]) for i, j in m}
    t3 = time.perf_counter()
    oracle = None
    if with_oracle:
        grid = np.linspace(0.05, 0.99, 95) if cfg.scheme == "fbf" else np.arange(0.40, 1.0, 0.01)
        oracle = _oracle(pairs, score, a_ids, b_ids, data.true_links, grid)
    return LinkResult(cfg.scheme, cfg.public(), links, blocking, quality(links, data.true_links),
                      threshold=None if threshold is None else round(threshold, 4), oracle=oracle,
                      timings={"encode_s": round(t_enc, 2), "block_compare_s": round(t2 - t1, 2),
                               "classify_s": round(t3 - t2, 2)},
                      encodings=(A, B) if keep_encodings else None)


def _plain_dice(x: str, y: str) -> float:
    gx, gy = set(qgrams(x)), set(qgrams(y))
    return 2 * len(gx & gy) / (len(gx) + len(gy)) if gx and gy else 0.0


def link_plaintext(data: LinkageData) -> LinkResult:
    """No-privacy reference: plaintext q-gram Dice per field + Fellegi-Sunter EM, with two-pass
    standard blocking (surname initial + birth year, OR given initial + ZIP)."""
    a, b = data.a, data.b
    t0 = time.perf_counter()
    keys_a = [block_keys_plain(a), [f"{(g or '?')[:1].upper()}{z}" for g, z in zip(a["given"], a["zip"], strict=True)]]
    keys_b = [block_keys_plain(b), [f"{(g or '?')[:1].upper()}{z}" for g, z in zip(b["given"], b["zip"], strict=True)]]
    pairs: set[tuple[int, int]] = set()
    for ka, kb in zip(keys_a, keys_b, strict=True):
        da = pd.DataFrame({"k": ka, "i": range(len(a))})
        db = pd.DataFrame({"k": kb, "j": range(len(b))})
        mm = da.merge(db, on="k")
        pairs.update(zip(mm["i"], mm["j"], strict=True))
    p = np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)
    ra, rb = a.to_dict("records"), b.to_dict("records")
    scores = np.array([[_plain_dice(normalise(f, ra[i][f]), normalise(f, rb[j][f])) for f in FIELDS] for i, j in p])
    post, _ = fellegi_sunter_em(scores)
    m = one_to_one(p, post, post >= 0.5)
    a_ids, b_ids = a["rec_id"].to_numpy(), b["rec_id"].to_numpy()
    links = {(a_ids[i], b_ids[j]) for i, j in m}
    return LinkResult("plaintext", {"blocking": "surname-initial+year | given-initial+zip"}, links,
                      blocking_quality(p, a_ids, b_ids, data.true_links, len(a), len(b)),
                      quality(links, data.true_links), timings={"total_s": round(time.perf_counter() - t0, 2)})
