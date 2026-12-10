# ADR 0002 — The encoding is a privacy/utility decision, measured rather than assumed

**Status:** accepted

## Context

Every useful PPRL encoding must keep similar records similar, and that is exactly what an
attacker exploits. "Use Bloom filters, they're hashed" is not a privacy argument. Each choice
moves along a curve, and the curve has to be measured.

## What we measured (see README for numbers)

| Choice | Utility effect | Privacy effect |
|---|---|---|
| **FBF** (one filter per field) | best encoded F1: Fellegi–Sunter can weight fields | identical surname → identical filter. The frequency attack reads common surnames off directly |
| **CLK** (one record-level filter) | slightly lower F1: one score, no per-field weights | no per-field frequency leak; still exposed to similarity-graph attacks |
| **BLIP** (random bit flips, p) | F1 falls as p rises; at p = 0.05 the unsupervised threshold loses the boundary | per-bit ε = ln((1−p)/p) gives a formal handle |
| **Diffusion (BAD)** | blocking needs looser bands; F1 drops a few points | XOR mixing breaks q-gram-to-bit structure |
| **Birth-year salt** | a DOB-year typo becomes an unrecoverable miss | fragments the similarity graph into per-year islands |

## Decision

* The default is **CLK** for general-purpose linkage between institutions whose LU is not
  fully trusted.
* **FBF** is allowed only when the LU is inside the same trust boundary as the data (e.g. one
  health system's own analytics). There, its frequency leak is not a cross-boundary exposure.
* The privacy CI gate fails a change that lowers CLK F1 below the floor, so a trade is always
  made on purpose.

## Caveat on attack strength

Our graph-matching attack is a **lower bound** on risk. Published attacks (Vidanage et al.,
CIKM 2020; PoPETs 2026) add stronger node embeddings and similarity calibration. A scheme
that resists *our* attack is not thereby "safe". A scheme our attack already breaks is
certainly not.
