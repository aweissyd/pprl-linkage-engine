# ADR 0001 — Threat model, and why classification is label-free

**Status:** accepted

## Threat model

* **Hospitals** hold identifiers and a secret shared between them. They encode locally.
* **The linkage unit (LU)** is honest but curious. It runs the protocol correctly, but it will
  try to learn identities from what it holds: encodings, public parameters (scheme, length, k, q)
  and any public dataset it can buy (a voter file). It never holds the secret.
* **Each party** learns only its own record ids mapped to opaque link ids, never the other
  party's ids (`GET /projects/{id}/links`).

Kerckhoffs's principle applies: everything except the secret is assumed public. The
graph-matching attack therefore encodes its own plaintext with a key of its choosing and the
published parameters.

## Why no supervised tuning

A real LU has no ground truth: that is the point of PPRL. Choosing a Dice threshold or an
m/u probability from labelled pairs would overstate what a deployment achieves. So:

* field-level filters use Fellegi–Sunter EM over per-field agreement levels;
* record-level filters use a three-component mixture in logit space, fitted on each record's
  *best* candidate score. Error-free records score exactly 1.0 and form a point mass. A
  two-component fit collapses onto it, and only perfect records then link (F1 0.62 for CLK in
  our first runs). Three components (non-match, imperfect match, exact match) avoid that;
* blocking strictness is calibrated per scheme from a candidate budget, with no labels.

Oracle (labelled) thresholds are still computed, but reported only as an **upper bound**
column, so the cost of not having labels is visible per scheme.
