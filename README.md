# pprl-linkage-engine

Privacy-preserving record linkage (PPRL) between hospitals: link the same patient across two
institutions without either revealing identifiers. Both sides use keyed Bloom-filter encodings,
blocking and comparison scale out on Spark, and no labels are needed. The engine ships with the
**re-identification attacks** that measure how private each encoding actually is.

"We hash the identifiers" is the usual privacy argument in healthcare data sharing. Exact
hashing fails at linkage: any typo breaks it. Similarity-preserving encodings fix linkage, but
any encoding that keeps similar records similar can be attacked through that very similarity.
Recent work (PoPETs 2026) shows most standard encodings fall to graph-matching attacks. So the
encoding choice is a privacy/utility trade, and this repo measures both sides of it on the same
data.

## Results

Synthetic population of 50,000 with Zipf-distributed names. Two hospital extracts of 10,000
records each share 5,000 patients, with realistic registration errors (typos, nicknames,
day/month swaps, married names, moves, missing fields). **Every threshold is chosen without
labels.** The labelled optimum is shown only as an upper bound. Full output:
[`reports/bench.json`](reports/bench.json).

| Scheme | Precision | Recall | **F1 (label-free)** | F1 upper bound (labelled) | Re-identification by attack |
|---|---|---|---|---|---|
| Plaintext (no privacy, reference) | 0.993 | 0.979 | 0.986 | — | — |
| Exact keyed hash (common practice) | 1.000 | 0.458 | 0.628 | — | — |
| **Field-level Bloom filters + Fellegi–Sunter EM** | 0.999 | 0.922 | **0.959** | 0.959 | **35% of all records' surnames** (frequency attack, 68% precision) |
| **CLK** (record-level filter) | 0.867 | 0.909 | 0.887 | 0.919 | 6.6% of overlap; 25% precision on top 1% of guesses |
| CLK + BLIP p=0.01 (ε=4.6/bit) | 0.973 | 0.850 | 0.908 | 0.910 | 7.0% |
| CLK + BLIP p=0.02 (ε=3.9/bit) | 0.976 | 0.809 | 0.885 | 0.887 | 4.3% |
| CLK + BLIP p=0.05 (ε=2.9/bit) | 0.597 | 0.650 | 0.622 | 0.760 | 3.6% |
| CLK + diffusion (BAD, t=3) | 0.811 | 0.839 | 0.825 | 0.899 | **0.8%**, none in top 10% |
| CLK + birth-year salt | 0.758 | 0.946 | 0.842 | 0.949 | 1.3% |

Graph-matching attack setup: the linkage unit holds 1,200 encoded records and buys a 1,200-record
plaintext list, 840 of which are the same people. Random guessing would score 0.08%.

What the table says:

* **Field-level filters give the best encoded linkage, and leak the most.** An identical surname
  produces an identical filter, so ranking filters by frequency recovers the common surnames
  of 35% of all patients. Use them only inside a single trust boundary.
* **CLK resists frequency attacks but not graph matching.** The attack's most confident 1% of
  guesses are right 25% of the time, about 300× random.
* **Light BLIP noise (p ≤ 0.02) costs almost nothing** but barely moves the attack. Heavier noise
  hurts linkage before it helps privacy.
* **Diffusion (BAD) is the best trade measured here:** −6 F1 points vs CLK, and our attack drops
  to near random.
* **Unsupervised thresholds cost little** for most schemes (CLK 0.887 vs 0.919 labelled). They
  cost most where noise blurs the match boundary (BLIP p=0.05, salting).

Our attack is a **lower bound** on risk ([ADR 0002](docs/adr/0002-encoding-choice-is-a-privacy-utility-trade.md)):
a scheme it breaks is certainly unsafe, but one it doesn't break is not proven safe.

**Scale (Spark, `local[4]` on a laptop):** 40,000 × 40,000 records (a 1.6-billion-pair
comparison space) blocked to **1.05 M candidate pairs** (reduction ratio 0.99934, pairs
completeness 0.929), compared in **15.7 s** (67k pairs/s). Label-free F1 at that scale: 0.848.

## How it works

```
hospital A ──encode (shared secret)──┐                         ┌─► A gets {own id -> link id}
                                      ├─► linkage unit ──────────┤
hospital B ──encode (shared secret)──┘   LSH blocking           └─► B gets {own id -> link id}
                                          Dice comparison
                                          label-free EM threshold
                                          1:1 assignment
```

* **Encodings** ([`encoding.py`](src/pprl/encoding.py)): q-grams hashed with keyed BLAKE2b,
  double hashing, a separate derived key per field. The secret never leaves the hospitals.
* **Blocking:** Hamming LSH. The band size is calibrated per scheme from a candidate budget
  (no labels), so every encoding gets the same blocking effort.
* **Classification** ([ADR 0001](docs/adr/0001-threat-model-and-label-free-linkage.md)):
  Fellegi–Sunter EM for field-level filters. For record-level filters, a **three-component**
  mixture on each record's best score, because error-free records score exactly 1.0 and a
  two-component fit collapses onto that spike (it linked only perfect records, F1 0.62).
* **Attacks** ([`attack.py`](src/pprl/attack.py)): frequency alignment, and Kerckhoffs-style
  graph matching. The attacker encodes its own plaintext with a key of its choosing, matches
  structural node features, ranks by assignment margin, and extends from seeds.

## Run it

```bash
uv venv -p 3.12 .venv && uv pip install -e ".[spark,dev]"
nox -s lint tests        # encodings, LSH, EM, both attacks, API (~10 s)
nox -s spark             # Spark candidate set == single-node LSH
nox -s bench             # -> reports/bench.json (~4 min)
nox -s demo              # two hospitals encode locally; the LU links files it cannot read
pprl serve               # linkage-unit API on :8100
```

API flow: `POST /projects` (returns one token per hospital, shown once) →
`PUT /projects/{id}/encodings` (each hospital, base64 bit vectors) → `POST /projects/{id}/run` →
`GET /projects/{id}/links` (own ids only) and `GET /projects/{id}/audit`.

## Layout

```
src/pprl/data.py        population + hospital extracts with errors, exact truth
src/pprl/encoding.py    CLK, FBF, BLIP, BAD, salting, exact hash; vectorised Dice
src/pprl/linkage.py     LSH blocking, label-free EM, Fellegi-Sunter, 1:1 assignment
src/pprl/pipeline.py    end-to-end linkage runs (encoded and plaintext reference)
src/pprl/attack.py      frequency and graph-matching attacks
src/pprl/spark_link.py  distributed blocking and comparison
src/pprl/api.py         linkage-unit service
```

## Limits

* Synthetic names follow a Zipf law but are not a real census distribution. Real-world attack
  success depends on the public data an attacker can obtain.
* The graph-matching attack is simpler than the published state of the art (treat it as a lower bound).
* Secure multi-party alternatives (e.g. homomorphic comparison) are out of scope.
