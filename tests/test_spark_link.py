import numpy as np
import pytest

from pprl.data import generate
from pprl.encoding import Encoder, EncodingConfig, dice
from pprl.linkage import LSHConfig, hamming_lsh_pairs

pytestmark = pytest.mark.spark


def test_spark_candidates_equal_single_node():
    from pprl.spark_link import get_spark, spark_candidates

    d = generate(n_people=4000, n_a=600, n_b=600, overlap=0.5, seed=3)
    enc = Encoder(b"x" * 32, EncodingConfig("clk"))
    A, B = enc.encode(d.a), enc.encode(d.b)
    cfg = LSHConfig(rows=24)
    spark = get_spark(cores=2)
    try:
        pairs, scores, _ = spark_candidates(spark, d.a.rec_id.tolist(), A, d.b.rec_id.tolist(), B, cfg)
    finally:
        spark.stop()
    local = hamming_lsh_pairs(A, B, cfg)
    assert {tuple(p) for p in pairs} == {tuple(p) for p in local}
    np.testing.assert_allclose(scores, dice(A[pairs[:, 0]], B[pairs[:, 1]]))
