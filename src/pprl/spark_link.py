"""Distributed blocking + comparison with Spark (the part that grows as n_a x n_b).

Encodings travel as binary columns. Band keys are computed per partition with the same code as
the single-node path (``_band_keys``), exploded to (band, key) rows, joined A x B on
(band, key) with an oversized-bucket guard, de-duplicated, then scored with vectorised Dice
inside ``mapInPandas``. Only the scored candidate pairs (a few per record) reach the driver,
where the label-free threshold and the 1:1 assignment run.
``tests/test_spark_link.py`` asserts the candidate set equals ``linkage.hamming_lsh_pairs``.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from .encoding import dice
from .linkage import LSHConfig, _band_keys


def get_spark(cores: int = 4):
    from pyspark.sql import SparkSession

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (SparkSession.builder.master(f"local[{cores}]").appName("pprl")
             .config("spark.sql.shuffle.partitions", str(cores * 4))
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false")
             .config("spark.driver.memory", "6g").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _frame(spark, ids, packed: np.ndarray):
    pdf = pd.DataFrame({"idx": np.arange(len(ids), dtype=np.int64), "rec_id": ids, "bits": [r.tobytes() for r in packed]})
    return spark.createDataFrame(pdf, "idx long, rec_id string, bits binary")


def _band_udf(cfg: LSHConfig):
    def run(batches):
        for pdf in batches:
            packed = np.stack([np.frombuffer(b, dtype=np.uint8) for b in pdf["bits"]])
            keys = _band_keys(packed, cfg)
            yield pd.DataFrame({"idx": np.repeat(pdf["idx"].to_numpy(), cfg.bands),
                                "band": np.tile(np.arange(cfg.bands, dtype=np.int64), len(pdf)),
                                "key": keys.ravel()})
    return run


def _dice_udf(batches):
    for pdf in batches:
        a = np.stack([np.frombuffer(b, dtype=np.uint8) for b in pdf["a_bits"]])
        b = np.stack([np.frombuffer(x, dtype=np.uint8) for x in pdf["b_bits"]])
        yield pd.DataFrame({"i": pdf["i"], "j": pdf["j"], "dice": dice(a, b)})


def spark_candidates(spark, a_ids, A: np.ndarray, b_ids, B: np.ndarray, cfg: LSHConfig,
                     max_bucket: int = 200) -> tuple[np.ndarray, np.ndarray, dict]:
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    t0 = time.perf_counter()
    fa, fb = _frame(spark, a_ids, A).cache(), _frame(spark, b_ids, B).cache()
    schema = "idx long, band long, key long"
    ka = fa.select("idx", "bits").mapInPandas(_band_udf(cfg), schema)
    kb = fb.select("idx", "bits").mapInPandas(_band_udf(cfg), schema)
    w = Window.partitionBy("band", "key")
    ka = ka.withColumn("n", F.count("*").over(w)).filter(F.col("n") <= max_bucket).drop("n")
    kb = kb.withColumn("n", F.count("*").over(w)).filter(F.col("n") <= max_bucket).drop("n")
    pairs = (ka.withColumnRenamed("idx", "i").join(kb.withColumnRenamed("idx", "j"), ["band", "key"])
             .select("i", "j").distinct())
    scored = (pairs.join(fa.select(F.col("idx").alias("i"), F.col("bits").alias("a_bits")), "i")
                   .join(fb.select(F.col("idx").alias("j"), F.col("bits").alias("b_bits")), "j")
                   .select("i", "j", "a_bits", "b_bits")
                   .mapInPandas(_dice_udf, "i long, j long, dice double"))
    out = scored.toPandas().sort_values(["i", "j"])
    fa.unpersist()
    fb.unpersist()
    elapsed = time.perf_counter() - t0
    p = out[["i", "j"]].to_numpy(np.int64)
    return p, out["dice"].to_numpy(), {"spark_seconds": round(elapsed, 2), "candidate_pairs": len(p),
                                         "pairs_per_second": round(len(p) / max(elapsed, 1e-9))}
