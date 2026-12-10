"""Privacy-preserving encodings, computed at each hospital with a shared secret.

The linkage unit (LU) only ever receives bit vectors. All hashing is keyed BLAKE2b (a PRF): a
q-gram's bit positions are unpredictable without the secret, and each field gets its own
derived key, so "AN" in a surname and "AN" in a given name set different bits.

Schemes
-------
* ``clk``       Cryptographic Long-term Key: every field's q-grams in ONE record-level filter.
* ``fbf``       field-level Bloom filters (one per field): needed for Fellegi-Sunter EM, but an
                identical surname always yields an identical filter (frequency leak).
* ``clk-blip``  CLK + BLIP randomised response: every bit flipped with probability p.
* ``clk-bad``   CLK + diffusion (BAD): output bit j = XOR of t secret-selected input bits.
* ``clk-salt``  CLK whose field keys are salted with birth year, so records from different
                years share no bits (fragments the similarity graph; costs recall on DOB typos).
* ``exact-hash`` keyed hash of the normalised concatenated identifiers (common practice).
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import FIELDS

# bits per q-gram (k) per field: rarer/more identifying fields get more weight
DEFAULT_K = {"given": 15, "family": 20, "dob": 10, "sex": 4, "zip": 8}


@dataclass(frozen=True)
class EncodingConfig:
    scheme: str = "clk"
    length: int = 1024             # CLK length in bits (FBF: per field)
    q: int = 2
    k: dict = field(default_factory=lambda: dict(DEFAULT_K))
    blip_p: float = 0.0            # flip probability for clk-blip
    bad_t: int = 3                 # inputs XORed per output bit for clk-bad

    def public(self) -> dict:
        """Parameters the LU may know (everything except the secret)."""
        return {"scheme": self.scheme, "length": self.length, "q": self.q, "k": self.k,
                "blip_p": self.blip_p, "bad_t": self.bad_t}

    @property
    def blip_epsilon_per_bit(self) -> float | None:
        return math.log((1 - self.blip_p) / self.blip_p) if 0 < self.blip_p < 0.5 else None


def normalise(field_name: str, value: str) -> str:
    value = (value or "").upper()
    if field_name in ("given", "family"):
        return re.sub(r"[^A-Z]", "", value)
    return re.sub(r"[^A-Z0-9]", "", value)


def qgrams(s: str, q: int = 2) -> list[str]:
    if not s:
        return []
    padded = f"_{s}_"
    return [padded[i:i + q] for i in range(len(padded) - q + 1)]


def _key(secret: bytes, *parts: str) -> bytes:
    return hashlib.blake2b("|".join(parts).encode(), key=secret, digest_size=32).digest()


def _positions(key: bytes, gram: str, k: int, length: int) -> list[int]:
    d = hashlib.blake2b(gram.encode(), key=key, digest_size=16).digest()
    h1, h2 = int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little") | 1
    return [(h1 + i * h2) % length for i in range(k)]


class Encoder:
    def __init__(self, secret: bytes, cfg: EncodingConfig | None = None):
        if len(secret) < 16:
            raise ValueError("secret must be at least 16 bytes")
        self.secret, self.cfg = secret, cfg or EncodingConfig()
        self._field_keys = {f: _key(secret, "field", f) for f in FIELDS}
        if self.cfg.scheme == "clk-bad":
            rng = np.random.default_rng(int.from_bytes(_key(secret, "bad-diffusion")[:8], "little"))
            self._bad_idx = rng.integers(0, self.cfg.length, size=(self.cfg.length, self.cfg.bad_t))
        self._blip_rng = np.random.default_rng(int.from_bytes(_key(secret, "blip")[:8], "little"))

    def _field_bits(self, f: str, value: str, length: int, salt: str = "") -> np.ndarray:
        bits = np.zeros(length, dtype=bool)
        key = self._field_keys[f] if not salt else _key(self.secret, "field", f, "salt", salt)
        for g in qgrams(normalise(f, value), self.cfg.q):
            bits[_positions(key, g, self.cfg.k.get(f, 10), length)] = True
        return bits

    def encode_record(self, rec: dict) -> np.ndarray:
        cfg = self.cfg
        if cfg.scheme == "fbf":
            return np.concatenate([self._field_bits(f, rec.get(f, ""), cfg.length) for f in FIELDS])
        salt = (rec.get("dob") or "")[:4] if cfg.scheme == "clk-salt" else ""
        bits = np.zeros(cfg.length, dtype=bool)
        for f in FIELDS:
            bits |= self._field_bits(f, rec.get(f, ""), cfg.length, salt)
        if cfg.scheme == "clk-bad":
            bits = np.logical_xor.reduce(bits[self._bad_idx], axis=1)
        elif cfg.scheme == "clk-blip" and cfg.blip_p > 0:
            bits ^= self._blip_rng.random(cfg.length) < cfg.blip_p
        return bits

    def encode(self, df: pd.DataFrame) -> np.ndarray:
        """Packed encodings, shape (n, bytes). For FBF the fields are concatenated blocks."""
        if self.cfg.scheme == "exact-hash":
            return np.array([np.frombuffer(_key(self.secret, *(normalise(f, r.get(f, "")) for f in FIELDS)), np.uint8)
                             for r in df.to_dict("records")])
        return np.packbits(np.array([self.encode_record(r) for r in df.to_dict("records")]), axis=1)


def popcount(packed: np.ndarray) -> np.ndarray:
    return np.bitwise_count(packed).sum(axis=-1, dtype=np.int64)


def dice(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Dice coefficient between packed bit arrays of equal shape."""
    inter = popcount(a & b)
    denom = popcount(a) + popcount(b)
    return np.where(denom > 0, 2.0 * inter / np.maximum(denom, 1), 0.0)


def field_slices(cfg: EncodingConfig) -> dict[str, slice]:
    """Byte ranges of each field block inside a packed FBF encoding."""
    nbytes = cfg.length // 8
    return {f: slice(i * nbytes, (i + 1) * nbytes) for i, f in enumerate(FIELDS)}
