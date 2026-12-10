"""Privacy/utility benchmark behind the README. Writes reports/bench.json.

* utility   - every scheme on the same two hospital extracts: label-free P/R/F1, oracle F1
              (upper bound, labels used), blocking pairs completeness / reduction ratio, timings
* privacy   - graph-matching attack on each record-level scheme; frequency attack on FBF
* scale     - Spark blocking + comparison on a larger CLK linkage
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .attack import frequency_attack, graph_matching_attack
from .data import generate
from .encoding import Encoder, EncodingConfig
from .linkage import best_scores, blocking_quality, em_threshold, one_to_one, quality
from .pipeline import link_encoded, link_plaintext

SECRET = b"benchmark-only-shared-secret-0001"
SCHEMES = [
    EncodingConfig("clk"),
    EncodingConfig("fbf", length=256),
    EncodingConfig("clk-blip", blip_p=0.01),
    EncodingConfig("clk-blip", blip_p=0.02),
    EncodingConfig("clk-blip", blip_p=0.05),
    EncodingConfig("clk-bad", bad_t=3),
    EncodingConfig("clk-salt"),
]


def _label(cfg: EncodingConfig) -> str:
    return f"{cfg.scheme}(p={cfg.blip_p})" if cfg.scheme == "clk-blip" else cfg.scheme


def utility(data) -> dict[str, Any]:
    out: dict[str, Any] = {}
    r = link_plaintext(data)
    out["plaintext (no privacy)"] = {"quality": r.quality, "blocking": r.blocking, "timings": r.timings}
    r = link_encoded(data, EncodingConfig("exact-hash"), SECRET)
    out["exact-hash"] = {"quality": r.quality, "timings": r.timings}
    for cfg in SCHEMES:
        r = link_encoded(data, cfg, SECRET)
        out[_label(cfg)] = {"quality": r.quality, "oracle_upper_bound": r.oracle, "threshold": r.threshold,
                            "blocking": r.blocking, "timings": r.timings, "params": r.params}
        if cfg.blip_p:
            out[_label(cfg)]["blip_epsilon_per_bit"] = round(cfg.blip_epsilon_per_bit, 3)
    return out


def privacy(data, n_attack: int = 1200, overlap: float = 0.7, seed: int = 1) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    pop = data.population.set_index("person_id")
    sample = data.a.iloc[:n_attack]
    enc_people = sample["person_id"].tolist()
    n_shared = int(overlap * n_attack)
    others = pop.index.difference(data.a["person_id"])
    pub_people = list(rng.choice(enc_people, n_shared, replace=False)) + list(rng.choice(others, n_attack - n_shared, replace=False))
    public = pop.loc[pub_people].reset_index()  # what the attacker can buy: clean plaintext, partly overlapping
    out: dict[str, Any] = {"attacker_public_records": len(public), "true_overlap": n_shared}
    for cfg in SCHEMES:
        packed = Encoder(SECRET, cfg).encode(sample)
        if cfg.scheme == "fbf":
            full = Encoder(SECRET, cfg).encode(data.a)
            out[_label(cfg)] = {"frequency_attack": frequency_attack(full, cfg, data.a["family"].tolist(),
                                                                     pop["family"].tolist())}
            continue
        att = graph_matching_attack(packed, public, enc_people, pub_people, cfg)
        out[_label(cfg)] = {"graph_matching_attack": {k: v for k, v in att.items() if k != "history"},
                            "attack_history": att["history"]}
    return out


def scale(n: int, seed: int = 23) -> dict[str, Any]:
    from .spark_link import get_spark, spark_candidates

    data = generate(n_people=4 * n, n_a=n, n_b=n, overlap=0.5, seed=seed)
    cfg = EncodingConfig("clk")
    t0 = time.perf_counter()
    enc = Encoder(SECRET, cfg)
    A, B = enc.encode(data.a), enc.encode(data.b)
    t_enc = time.perf_counter() - t0
    from .linkage import LSHConfig

    spark = get_spark()
    try:
        pairs, score, sstats = spark_candidates(spark, data.a.rec_id.tolist(), A, data.b.rec_id.tolist(), B,
                                                LSHConfig(rows=28))
    finally:
        spark.stop()
    t1 = time.perf_counter()
    th = em_threshold(best_scores(pairs, score))
    links = one_to_one(pairs, score, score >= th)
    a_ids, b_ids = data.a.rec_id.to_numpy(), data.b.rec_id.to_numpy()
    q = quality({(a_ids[i], b_ids[j]) for i, j in links}, data.true_links)
    return {"records_per_side": n, "full_comparison_space": n * n, "encode_seconds_both_sides": round(t_enc, 1),
            **sstats, **blocking_quality(pairs, a_ids, b_ids, data.true_links, n, n),
            "classify_assign_seconds": round(time.perf_counter() - t1, 2), "threshold": round(th, 4), "quality": q}


def main(n: int = 10_000, scale_n: int = 40_000, out: str = "reports/bench.json", skip_spark: bool = False) -> dict:
    t0 = time.perf_counter()
    data = generate(n_people=5 * n, n_a=n, n_b=n, overlap=0.5)
    report: dict[str, Any] = {"dataset": {"population": len(data.population), "hospital_a": len(data.a),
                                          "hospital_b": len(data.b), "true_links": len(data.true_links)}}
    report["utility"] = utility(data)
    report["privacy"] = privacy(data)
    if not skip_spark:
        report["scale"] = scale(scale_n)
    report["bench_seconds"] = round(time.perf_counter() - t0, 1)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2, default=str))
    return report
