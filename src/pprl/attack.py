"""Re-identification attacks the linkage unit (LU) itself could run.

The LU is "honest but curious": it holds the encodings and the public parameters, and it can
obtain a plaintext dataset covering much of the same population (a voter file, a data broker
list). Two attacks are implemented, each aimed at the weakness of a different scheme.

1. ``frequency_attack`` (field-level filters): an identical surname always produces an identical
   filter, so ranking distinct filters by frequency and aligning them with the public surname
   frequency ranking re-identifies the common names.

2. ``graph_matching_attack`` (record-level encodings; after Vidanage et al., CIKM 2020 /
   PoPETs 2026): any encoding useful for linkage must preserve similarity, so the similarity
   graph of the encodings and that of the plaintext records are near-isomorphic. Nodes are
   described by structural features (neighbour counts at several similarity quantiles, top
   neighbour similarities, two-hop degree) and aligned with a minimum-cost assignment.
   Similarities are quantile-normalised on each side, so the attacker needs no knowledge of
   the hashing secret, k, or the filter length.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment

from .data import FIELDS
from .encoding import EncodingConfig, field_slices, normalise, popcount, qgrams


def frequency_attack(enc_fbf: np.ndarray, cfg: EncodingConfig, true_family: list[str],
                     public_family: list[str], top: int = 50) -> dict:
    """Guess each record's surname from its FBF surname block. Returns the share of records
    whose surname is correctly inferred (among records whose filter is in the top-``top``)."""
    block = enc_fbf[:, field_slices(cfg)["family"]]
    keys = [b.tobytes() for b in block]
    enc_rank = [k for k, _ in Counter(keys).most_common(top)]
    pub_rank = [n.upper() for n, _ in Counter(normalise("family", x) for x in public_family).most_common(top)]
    guess = dict(zip(enc_rank, pub_rank, strict=False))
    attacked = [(guess[k], normalise("family", t)) for k, t in zip(keys, true_family, strict=True) if k in guess]
    correct = sum(g == t for g, t in attacked)
    return {"records_targeted": len(attacked), "records_reidentified": correct,
            "reid_rate_all_records": round(correct / len(keys), 4),
            "precision_on_targeted": round(correct / len(attacked), 4) if attacked else 0.0}


def _plain_similarity(df: pd.DataFrame, q: int = 2) -> np.ndarray:
    """Dice on the q-gram sets of all quasi-identifiers (what a CLK approximates)."""
    vocab: dict[str, int] = {}
    rows, cols = [], []
    for i, rec in enumerate(df.to_dict("records")):
        grams = {f"{f}:{g}" for f in FIELDS for g in qgrams(normalise(f, rec.get(f, "")), q)}
        for g in grams:
            rows.append(i)
            cols.append(vocab.setdefault(g, len(vocab)))
    x = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(df), len(vocab)))
    inter = (x @ x.T).toarray()
    size = np.asarray(x.sum(axis=1)).ravel()
    return 2 * inter / np.maximum(size[:, None] + size[None, :], 1)


def _encoded_similarity(packed: np.ndarray) -> np.ndarray:
    pc = popcount(packed)
    n = len(packed)
    sim = np.zeros((n, n))
    for i in range(n):
        inter = popcount(packed[i] & packed)
        sim[i] = 2 * inter / np.maximum(pc[i] + pc, 1)
    return sim


LEVELS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def _node_features(sim: np.ndarray, levels=LEVELS, top: int = 10) -> np.ndarray:
    """Structure of a node's neighbourhood on the raw similarity scale."""
    s = sim.copy()
    np.fill_diagonal(s, 0.0)
    feats = [np.log1p((s >= lv).sum(axis=1)) for lv in levels]
    nbrs = -np.sort(-s, axis=1)[:, :top]
    feats += [nbrs[:, i] for i in range(top)]
    adj = s >= 0.7
    deg = adj.sum(axis=1)
    feats.append(np.log1p((adj @ deg) / np.maximum(deg, 1)))  # mean degree of neighbours
    return np.stack(feats, axis=1)


def _assign(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Min-cost 1:1 assignment. Confidence is the *margin* over the row's next-best option
    (returned negated so that ascending order = most confident first): a low absolute cost
    means little when many candidates are equally cheap (common surnames)."""
    ri, ci = linear_sum_assignment(cost)
    part = np.partition(cost[ri], 1, axis=1)
    second = np.where(np.isclose(part[:, 0], cost[ri, ci]), part[:, 1], part[:, 0])
    return ri, ci, -(second - cost[ri, ci])


def graph_matching_attack(packed: np.ndarray, plain_public: pd.DataFrame, enc_person: list[str],
                          pub_person: list[str], public_cfg: EncodingConfig, rounds: int = 6,
                          seed_frac: float = 0.05, strong: float = 0.6) -> dict:
    """Align encoded records to public plaintext records; score against the true identities.

    Stage 1 matches nodes by structural features. Stages 2+ are seed-and-extend propagation
    (Narayanan & Shmatikov's social-network de-anonymisation): the most confident matches
    become seeds, and a candidate pair (e, p) is scored by how strongly e's neighbours and p's
    neighbours are already matched to each other. Each round grows the seed set.
    """
    # Kerckhoffs attacker: knows the scheme and its public parameters, not the key. Encoding its
    # own plaintext with a key of its choosing puts both similarity graphs on the same scale,
    # because Bloom-filter Dice depends on q-gram overlap, not on which key placed the bits.
    import secrets

    from .encoding import Encoder

    own = Encoder(secrets.token_bytes(32), public_cfg).encode(plain_public)
    q_enc = _encoded_similarity(packed)
    q_pub = _encoded_similarity(own)
    f_enc, f_pub = _node_features(q_enc), _node_features(q_pub)
    both = np.vstack([f_enc, f_pub])
    mu, sd = both.mean(0), both.std(0) + 1e-9
    f_enc, f_pub = (f_enc - mu) / sd, (f_pub - mu) / sd
    feat_cost = ((f_enc[:, None, :] - f_pub[None, :, :]) ** 2).sum(-1)
    feat_cost = feat_cost / feat_cost.std()

    def evaluate(ri, ci, conf) -> dict:
        order = np.argsort(conf)
        correct = np.array([enc_person[i] == pub_person[j] for i, j in zip(ri, ci, strict=True)])
        overlap = len(set(enc_person) & set(pub_person))
        out = {"reid_correct_total": int(correct.sum()), "reid_rate_overlap": round(float(correct.sum()) / max(overlap, 1), 4)}
        for frac in (0.01, 0.05, 0.10, 0.25):
            k = max(1, int(frac * len(order)))
            out[f"precision_top_{int(frac * 100)}pct"] = round(float(correct[order[:k]].mean()), 4)
        return out

    ri, ci, conf = _assign(feat_cost)
    history = [{"stage": "features", **evaluate(ri, ci, conf)}]
    # neighbour weights: only strong edges carry identity signal
    w_enc = np.where(q_enc >= strong, q_enc, 0.0)
    w_pub = np.where(q_pub >= strong, q_pub, 0.0)
    for r in range(rounds):
        n_seed = max(5, int(seed_frac * (r + 1) * len(ri)))
        seeds = np.argsort(conf)[:n_seed]
        s_e, s_p = ri[seeds], ci[seeds]
        # support[e, p] = sum over seed pairs (e', p') of w_enc[e, e'] * w_pub[p, p']
        support = w_enc[:, s_e] @ w_pub[:, s_p].T
        support = support / (support.std() + 1e-9)
        ri, ci, conf = _assign(feat_cost - 3.0 * support)
        history.append({"stage": f"propagation_{r + 1}", "seeds": n_seed, **evaluate(ri, ci, conf)})
    best = max(history, key=lambda h: h["precision_top_10pct"])
    overlap = len(set(enc_person) & set(pub_person))
    return {"encoded_records": len(packed), "public_records": len(plain_public), "true_overlap": overlap,
            "random_guess_precision": round(1 / len(plain_public), 5), **{k: v for k, v in history[-1].items() if k != "stage"},
            "best_stage": best["stage"], "history": history}
