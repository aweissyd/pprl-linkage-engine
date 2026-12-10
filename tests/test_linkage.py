import numpy as np
import pytest

from pprl.attack import frequency_attack, graph_matching_attack
from pprl.data import generate
from pprl.encoding import Encoder, EncodingConfig
from pprl.linkage import LSHConfig, best_scores, em_threshold, fellegi_sunter_em, hamming_lsh_pairs, one_to_one, quality
from pprl.pipeline import link_encoded, link_plaintext

SECRET = b"k" * 32


@pytest.fixture(scope="module")
def data():
    return generate(n_people=6000, n_a=1200, n_b=1200, overlap=0.5, seed=5)


def test_truth_is_consistent(data):
    assert len(data.true_links) == 600
    pa = dict(zip(data.a.rec_id, data.a.person_id, strict=True))
    pb = dict(zip(data.b.rec_id, data.b.person_id, strict=True))
    assert all(pa[a] == pb[b] for a, b in data.true_links)


def test_lsh_finds_identical_records():
    rng = np.random.default_rng(0)
    A = np.packbits(rng.random((200, 1024)) < 0.3, axis=1)
    pairs = hamming_lsh_pairs(A, A.copy(), LSHConfig(rows=28))
    assert {(i, i) for i in range(200)} <= {tuple(p) for p in pairs}


def test_em_threshold_handles_exact_match_spike():
    rng = np.random.default_rng(1)
    nonmatch = rng.normal(0.74, 0.04, 3000).clip(0, 1)
    imperfect = rng.normal(0.92, 0.03, 700).clip(0, 1)
    exact = np.ones(600)  # error-free records: the point mass that broke a 2-component fit
    t = em_threshold(np.concatenate([nonmatch, imperfect, exact]))
    assert 0.78 < t < 0.9


def test_fellegi_sunter_separates_agreement_patterns():
    rng = np.random.default_rng(2)
    match = rng.uniform(0.85, 1.0, (300, 5))
    non = rng.uniform(0.0, 0.6, (3000, 5))
    post, params = fellegi_sunter_em(np.vstack([match, non]))
    assert (post[:300] > 0.5).mean() > 0.98 and (post[300:] < 0.5).mean() > 0.98
    assert 0.05 < params["match_prior"] < 0.15


def test_one_to_one_keeps_best():
    pairs = np.array([[0, 0], [0, 1], [1, 1]])
    m = one_to_one(pairs, np.array([0.9, 0.95, 0.93]), np.array([True, True, True]))
    assert {tuple(x) for x in m} == {(0, 1)}  # (1, 1) loses: B-record 1 is already taken


def test_label_free_clk_and_fbf_link_well(data):
    clk = link_encoded(data, EncodingConfig("clk"), SECRET)
    fbf = link_encoded(data, EncodingConfig("fbf", length=256), SECRET)
    assert clk.quality["precision"] > 0.9 and clk.quality["f1"] > 0.8
    assert fbf.quality["f1"] > 0.9
    assert clk.oracle["f1"] >= clk.quality["f1"]  # the labelled threshold is only an upper bound


def test_plaintext_beats_exact_hash(data):
    plain = link_plaintext(data)
    exact = link_encoded(data, EncodingConfig("exact-hash"), SECRET)
    assert plain.quality["f1"] > 0.95 and exact.quality["recall"] < 0.6  # any single typo breaks a hash


def test_best_scores_one_per_record():
    pairs = np.array([[0, 0], [0, 1], [2, 1]])
    assert sorted(best_scores(pairs, np.array([0.2, 0.7, 0.4]))) == [0.4, 0.7]


def test_frequency_attack_recovers_common_surnames(data):
    cfg = EncodingConfig("fbf", length=256)
    packed = Encoder(SECRET, cfg).encode(data.a)
    res = frequency_attack(packed, cfg, data.a.family.tolist(), data.population.family.tolist(), top=20)
    assert res["precision_on_targeted"] > 0.4 and res["records_reidentified"] > 50


def test_graph_attack_beats_random(data):
    pop = data.population.set_index("person_id")
    sample = data.a.iloc[:400]
    people = sample.person_id.tolist()
    public = pop.loc[people].reset_index()
    cfg = EncodingConfig("clk")
    res = graph_matching_attack(Encoder(SECRET, cfg).encode(sample), public, people, people, cfg, rounds=2)
    assert res["reid_rate_overlap"] > 10 * res["random_guess_precision"]


def test_quality_metrics():
    q = quality({("a", "1"), ("b", "2")}, {("a", "1"), ("c", "3")})
    assert q == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "links": 2}
