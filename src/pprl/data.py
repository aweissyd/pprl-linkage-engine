"""Synthetic population and two hospital extracts with realistic identifier errors.

Name frequencies follow a Zipf law (a few very common surnames, a long tail), which is the
property frequency and graph attacks exploit. Linkage errors come from what really goes wrong
at registration desks: typos, nicknames, day/month swaps, married-name changes, house moves
and missing fields. The ground-truth link set is exact.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

FIELDS = ("given", "family", "dob", "sex", "zip")
_ONSET = ["b", "br", "c", "ch", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "sh", "st", "t",
          "th", "v", "w", "z", "gr", "kl", "tr"]
_VOWEL = ["a", "e", "i", "o", "u", "ai", "ei", "ou", "y"]
_CODA = ["", "n", "r", "s", "l", "m", "t", "nd", "rt", "ck", "ng", "ss"]
_SUFFIX = ["son", "ton", "er", "man", "ley", "ford", "berg", "ski", "ez", "ini", "wood", "ova"]


def _syllable(r: random.Random) -> str:
    return r.choice(_ONSET) + r.choice(_VOWEL) + r.choice(_CODA)


def _vocabulary(r: random.Random, n: int, suffix: bool) -> list[str]:
    seen: set[str] = set()
    while len(seen) < n:
        w = _syllable(r) + (_syllable(r) if r.random() < 0.6 else "")
        if suffix and r.random() < 0.45:
            w += r.choice(_SUFFIX)
        if 3 <= len(w) <= 12:
            seen.add(w.capitalize())
    return sorted(seen)


def _zipf_weights(n: int, s: float) -> np.ndarray:
    w = 1.0 / np.arange(1, n + 1) ** s
    return w / w.sum()


@dataclass
class LinkageData:
    population: pd.DataFrame
    a: pd.DataFrame          # hospital A extract: rec_id, person_id, FIELDS
    b: pd.DataFrame          # hospital B extract
    true_links: set[tuple[str, str]]


def _typo(r: random.Random, s: str) -> str:
    if len(s) < 3:
        return s
    i = r.randrange(1, len(s) - 1)
    op = r.choice(("sub", "ins", "del", "swap"))
    letters = "abcdefghijklmnopqrstuvwxyz"
    if op == "sub":
        return s[:i] + r.choice(letters) + s[i + 1:]
    if op == "ins":
        return s[:i] + r.choice(letters) + s[i:]
    if op == "del":
        return s[:i] + s[i + 1:]
    return s[:i - 1] + s[i] + s[i - 1] + s[i + 1:]


def corrupt(rec: dict, r: random.Random, surnames: list[str], rate: float = 1.0) -> dict:
    """Apply registration-desk errors; ``rate`` scales every probability."""
    rec = dict(rec)
    if r.random() < 0.08 * rate:
        rec["family"] = _typo(r, rec["family"])
    if r.random() < 0.06 * rate:
        rec["given"] = _typo(r, rec["given"])
    if r.random() < 0.05 * rate and len(rec["given"]) > 4:
        rec["given"] = rec["given"][: r.randint(3, 4)]  # nickname / short form
    if rec["sex"] == "F" and r.random() < 0.04 * rate:
        rec["family"] = r.choice(surnames)  # married name
    if r.random() < 0.03 * rate and int(rec["dob"][6:]) <= 12:
        rec["dob"] = rec["dob"][:4] + rec["dob"][6:] + rec["dob"][4:6]  # day/month swap
    elif r.random() < 0.02 * rate:
        i = r.randrange(0, 8)
        rec["dob"] = rec["dob"][:i] + str(r.randrange(10)) + rec["dob"][i + 1:]
    if r.random() < 0.10 * rate:
        rec["zip"] = f"{r.randint(10000, 99999)}"  # moved
    if r.random() < 0.05 * rate:
        rec["zip"] = ""
    if r.random() < 0.02 * rate:
        rec["sex"] = ""
    return rec


def generate(n_people: int = 40_000, n_a: int = 10_000, n_b: int = 10_000, overlap: float = 0.5,
             error_rate: float = 1.0, seed: int = 13) -> LinkageData:
    r = random.Random(seed)
    rng = np.random.default_rng(seed)
    surnames = _vocabulary(r, 3000, suffix=True)
    given_f = _vocabulary(r, 700, suffix=False)
    given_m = _vocabulary(r, 700, suffix=False)
    sw, gw = _zipf_weights(len(surnames), 1.05), _zipf_weights(len(given_f), 0.95)
    sex = rng.choice(["F", "M"], size=n_people)
    fam = rng.choice(surnames, size=n_people, p=sw)
    giv = np.where(sex == "F", rng.choice(given_f, size=n_people, p=gw), rng.choice(given_m, size=n_people, p=gw))
    years = rng.integers(1935, 2021, size=n_people)
    dob = [f"{y}{rng.integers(1, 13):02d}{rng.integers(1, 29):02d}" for y in years]
    zips = [f"{z}" for z in rng.integers(10000, 99999, size=n_people)]
    pop = pd.DataFrame({"person_id": [f"P{i:07d}" for i in range(n_people)], "given": giv, "family": fam,
                        "dob": dob, "sex": sex, "zip": zips})

    n_common = int(min(n_a, n_b) * overlap)
    idx = rng.permutation(n_people)
    common, only_a = idx[:n_common], idx[n_common:n_common + (n_a - n_common)]
    only_b = idx[n_common + (n_a - n_common): n_common + (n_a - n_common) + (n_b - n_common)]
    records = pop.to_dict("records")

    def extract(people: np.ndarray, prefix: str) -> pd.DataFrame:
        rows = []
        for j, p in enumerate(people):
            rec = corrupt(records[p], r, surnames, error_rate)
            rows.append({"rec_id": f"{prefix}{j:07d}", **rec})
        return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    a = extract(np.concatenate([common, only_a]), "A")
    b = extract(np.concatenate([common, only_b]), "B")
    pa = dict(zip(a["person_id"], a["rec_id"], strict=True))
    links = {(pa[pid], rid) for pid, rid in zip(b["person_id"], b["rec_id"], strict=True) if pid in pa}
    return LinkageData(pop, a, b, links)
