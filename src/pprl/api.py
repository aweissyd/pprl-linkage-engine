"""Linkage-unit (LU) service.

Trust model: each hospital encodes locally with a secret shared between hospitals and never
sent here. The LU receives bit vectors, links them, and returns to each party *only its own*
record ids mapped to opaque link ids. Neither party learns the other's ids, and the LU never
sees an identifier. Every action is written to an audit log.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import threading
import time
import uuid
from typing import Annotated, Any

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from .encoding import EncodingConfig
from .linkage import auto_lsh, best_scores, compare, em_threshold, fellegi_sunter_em, one_to_one

app = FastAPI(title="pprl linkage unit", version="0.1.0")
_lock = threading.Lock()
_projects: dict[str, dict[str, Any]] = {}
PARTIES = ("A", "B")
SCHEMES = ("clk", "fbf", "clk-blip", "clk-bad", "clk-salt")


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    scheme: str = "clk"
    length: int = Field(1024, ge=128, le=8192)

    @field_validator("scheme")
    @classmethod
    def known_scheme(cls, v: str) -> str:
        if v not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}")
        return v

    @field_validator("length")
    @classmethod
    def byte_aligned(cls, v: int) -> int:
        if v % 64:
            raise ValueError("length must be a multiple of 64 bits")
        return v


class Record(BaseModel):
    id: str = Field(min_length=1, max_length=128)
    enc: str  # base64 of the packed bit vector


class Upload(BaseModel):
    records: list[Record] = Field(min_length=1, max_length=2_000_000)


def _audit(p: dict, actor: str, action: str, **detail: Any) -> None:
    p["audit"].append({"ts": round(time.time(), 3), "actor": actor, "action": action, **detail})


def _project(project_id: str) -> dict:
    p = _projects.get(project_id)
    if p is None:
        raise HTTPException(404, "unknown project")
    return p


def party_auth(project_id: str, authorization: Annotated[str | None, Header()] = None) -> tuple[dict, str]:
    p = _project(project_id)
    token = (authorization or "").removeprefix("Bearer ").strip()
    digest = hashlib.sha256(token.encode()).hexdigest()
    for party, h in p["token_hashes"].items():
        if secrets.compare_digest(h, digest):
            return p, party
    raise HTTPException(401, "invalid party token")


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "projects": len(_projects)}


@app.post("/projects", status_code=201)
def create_project(body: ProjectIn) -> dict:
    pid = uuid.uuid4().hex[:12]
    tokens = {party: secrets.token_urlsafe(24) for party in PARTIES}
    cfg = EncodingConfig(scheme=body.scheme, length=body.length)
    with _lock:
        _projects[pid] = {"name": body.name, "cfg": cfg, "uploads": {}, "result": None, "audit": [],
                          "token_hashes": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in tokens.items()}}
        _audit(_projects[pid], "admin", "create", scheme=body.scheme, length=body.length)
    # tokens are shown once; only their hashes are stored
    return {"project_id": pid, "public_parameters": cfg.public(), "party_tokens": tokens}


@app.put("/projects/{project_id}/encodings")
def upload(project_id: str, body: Upload, auth: tuple[dict, str] = Depends(party_auth)) -> dict:
    p, party = auth
    cfg: EncodingConfig = p["cfg"]
    width = cfg.length // 8 * (5 if cfg.scheme == "fbf" else 1)
    ids, rows = [], []
    for r in body.records:
        try:
            raw = base64.b64decode(r.enc, validate=True)
        except ValueError as exc:
            raise HTTPException(422, f"record {r.id}: not base64") from exc
        if len(raw) != width:
            raise HTTPException(422, f"record {r.id}: {len(raw)} bytes, project expects {width}")
        ids.append(r.id)
        rows.append(np.frombuffer(raw, dtype=np.uint8))
    if len(set(ids)) != len(ids):
        raise HTTPException(422, "duplicate record ids")
    with _lock:
        p["uploads"][party] = (ids, np.stack(rows))
        p["result"] = None
        _audit(p, party, "upload", records=len(ids))
    return {"party": party, "records": len(ids)}


@app.post("/projects/{project_id}/run")
def run(project_id: str, auth: tuple[dict, str] = Depends(party_auth)) -> dict:
    p, party = auth
    if set(p["uploads"]) != set(PARTIES):
        raise HTTPException(409, f"waiting for uploads from {sorted(set(PARTIES) - set(p['uploads']))}")
    cfg: EncodingConfig = p["cfg"]
    (a_ids, A), (b_ids, B) = p["uploads"]["A"], p["uploads"]["B"]
    t0 = time.perf_counter()
    lsh, pairs = auto_lsh(A, B)
    scores = compare(A, B, pairs, cfg)
    if cfg.scheme == "fbf":
        score, _ = fellegi_sunter_em(scores)
        keep, threshold = score >= 0.5, None
    else:
        score = scores[:, 0]
        threshold = em_threshold(best_scores(pairs, score)) if len(pairs) else 1.0
        keep = score >= threshold
    links = one_to_one(pairs, score, keep)
    link_ids = [uuid.uuid4().hex for _ in range(len(links))]
    with _lock:
        p["result"] = {
            "A": {a_ids[i]: lid for (i, _), lid in zip(links, link_ids, strict=True)},
            "B": {b_ids[j]: lid for (_, j), lid in zip(links, link_ids, strict=True)},
            "summary": {"candidate_pairs": int(len(pairs)), "links": int(len(links)), "lsh_rows": lsh.rows,
                        "threshold": None if threshold is None else round(threshold, 4),
                        "seconds": round(time.perf_counter() - t0, 3)},
        }
        _audit(p, party, "run", **p["result"]["summary"])
    return p["result"]["summary"]


@app.get("/projects/{project_id}/links")
def links(project_id: str, auth: tuple[dict, str] = Depends(party_auth)) -> dict:
    p, party = auth
    if p["result"] is None:
        raise HTTPException(409, "no linkage result yet")
    with _lock:
        _audit(p, party, "download_links", links=len(p["result"][party]))
    return {"party": party, "links": p["result"][party]}  # own ids only


@app.get("/projects/{project_id}/audit")
def audit(project_id: str, auth: tuple[dict, str] = Depends(party_auth)) -> list[dict]:
    return auth[0]["audit"]
