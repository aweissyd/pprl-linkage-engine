import numpy as np
import pandas as pd
import pytest

from pprl.encoding import Encoder, EncodingConfig, dice, normalise, popcount, qgrams

REC = {"given": "Ava", "family": "Okafor", "dob": "19800102", "sex": "F", "zip": "30301"}
S1, S2 = b"s" * 32, b"t" * 32


def enc(cfg, secret=S1, rec=REC):
    return Encoder(secret, cfg).encode(pd.DataFrame([rec]))[0]


def test_qgrams_and_normalisation():
    assert qgrams("ANA") == ["_A", "AN", "NA", "A_"]
    assert normalise("family", "O'Brien-Smith ") == "OBRIENSMITH"
    assert normalise("dob", "1980-01-02") == "19800102"


def test_deterministic_and_keyed():
    a, b = enc(EncodingConfig("clk")), enc(EncodingConfig("clk"))
    assert (a == b).all()
    other = enc(EncodingConfig("clk"), secret=S2)
    assert dice(a[None], other[None])[0] < 0.7  # a different key scatters the same q-grams elsewhere


def test_similar_records_score_high_and_different_low():
    typo = {**REC, "family": "Okafr"}
    stranger = {"given": "Liam", "family": "Novak", "dob": "19551230", "sex": "M", "zip": "90210"}
    c = EncodingConfig("clk")
    assert dice(enc(c)[None], enc(c, rec=typo)[None])[0] > 0.85
    assert dice(enc(c)[None], enc(c, rec=stranger)[None])[0] < 0.6


def test_salt_isolates_birth_years():
    c = EncodingConfig("clk-salt")
    other_year = {**REC, "dob": "19810102"}
    assert dice(enc(c)[None], enc(c, rec=other_year)[None])[0] < 0.6  # same person, salt differs
    plain = EncodingConfig("clk")
    assert dice(enc(plain)[None], enc(plain, rec=other_year)[None])[0] > 0.9


def test_fbf_blocks_and_frequency_leak():
    c = EncodingConfig("fbf", length=256)
    x = enc(c)
    assert len(x) == 5 * 256 // 8
    same_surname = {**REC, "given": "Zoe", "dob": "20010101"}
    y = enc(c, rec=same_surname)
    sl = slice(32, 64)  # family block
    assert (x[sl] == y[sl]).all()  # identical surname -> identical filter: the leak FBF pays for EM


def test_bad_and_blip_change_bits_but_keep_shape():
    base = enc(EncodingConfig("clk"))
    for c in (EncodingConfig("clk-bad", bad_t=3), EncodingConfig("clk-blip", blip_p=0.05)):
        e = enc(c)
        assert e.shape == base.shape and not (e == base).all()
    assert EncodingConfig("clk-blip", blip_p=0.05).blip_epsilon_per_bit == pytest.approx(np.log(0.95 / 0.05))


def test_exact_hash_only_matches_identical():
    c = EncodingConfig("exact-hash")
    assert (enc(c) == enc(c)).all()
    assert not (enc(c) == enc(c, rec={**REC, "zip": "30302"})).all()


def test_short_secret_rejected():
    with pytest.raises(ValueError):
        Encoder(b"short", EncodingConfig())


def test_popcount():
    x = np.packbits(np.array([[1, 0, 1, 1, 0, 0, 0, 1]], dtype=np.uint8), axis=1)
    assert popcount(x)[0] == 4
