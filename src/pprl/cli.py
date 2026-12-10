"""pprl command line: generate | encode | link | bench | serve.

``encode`` runs at a hospital (needs the shared secret); ``link`` is what the linkage unit does
with two encoding files (no secret, no identifiers).
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path


def _generate(a) -> None:
    from .data import generate

    d = generate(n_people=a.people, n_a=a.n, n_b=a.n, overlap=a.overlap, seed=a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d.a.drop(columns=["person_id"]).to_csv(out / "hospital_a.csv", index=False)
    d.b.drop(columns=["person_id"]).to_csv(out / "hospital_b.csv", index=False)
    (out / "truth.json").write_text(json.dumps(sorted(d.true_links)))
    print(f"wrote {len(d.a)} + {len(d.b)} records, {len(d.true_links)} true links -> {out}")


def _encode(a) -> None:
    import pandas as pd

    from .encoding import Encoder, EncodingConfig

    secret = Path(a.secret_file).read_bytes().strip()
    df = pd.read_csv(a.input, dtype=str).fillna("")
    cfg = EncodingConfig(scheme=a.scheme, length=a.length, blip_p=a.blip_p)
    packed = Encoder(secret, cfg).encode(df)
    records = [{"id": rid, "enc": base64.b64encode(row.tobytes()).decode()} for rid, row in zip(df["rec_id"], packed, strict=True)]
    Path(a.out).write_text(json.dumps({"public_parameters": cfg.public(), "records": records}))
    print(f"encoded {len(records)} records with {cfg.scheme} -> {a.out} (no identifiers leave this file)")


def _link(a) -> None:
    import numpy as np

    from .encoding import EncodingConfig
    from .linkage import auto_lsh, best_scores, compare, em_threshold, fellegi_sunter_em, one_to_one

    fa, fb = json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text())
    if fa["public_parameters"] != fb["public_parameters"]:
        raise SystemExit("the two files were encoded with different public parameters")
    p = fa["public_parameters"]
    cfg = EncodingConfig(scheme=p["scheme"], length=p["length"], blip_p=p["blip_p"], bad_t=p["bad_t"])

    def load(f):
        return [r["id"] for r in f["records"]], np.stack([np.frombuffer(base64.b64decode(r["enc"]), np.uint8) for r in f["records"]])

    (ida, A), (idb, B) = load(fa), load(fb)
    lsh, pairs = auto_lsh(A, B)
    s = compare(A, B, pairs, cfg)
    if cfg.scheme == "fbf":
        score, _ = fellegi_sunter_em(s)
        keep = score >= 0.5
    else:
        score = s[:, 0]
        keep = score >= em_threshold(best_scores(pairs, score))
    m = one_to_one(pairs, score, keep)
    links = [[ida[i], idb[j], round(float(score[k]), 4)] for k, (i, j) in enumerate(m)]
    Path(a.out).write_text(json.dumps(links))
    print(f"{len(pairs)} candidate pairs (lsh rows={lsh.rows}) -> {len(links)} links -> {a.out}")
    if a.truth:
        from .linkage import quality

        truth = {tuple(x) for x in json.loads(Path(a.truth).read_text())}
        print(quality({(x, y) for x, y, _ in links}, truth))


def _bench(a) -> None:
    from .bench import main

    rep = main(n=a.n, scale_n=a.scale_n, out=a.out, skip_spark=a.skip_spark)
    print(json.dumps({k: rep[k] for k in ("dataset", "bench_seconds")}, indent=2))


def _serve(a) -> None:
    import uvicorn

    uvicorn.run("pprl.api:app", host=a.host, port=a.port)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pprl")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("generate")
    s.add_argument("--people", type=int, default=20000)
    s.add_argument("--n", type=int, default=4000)
    s.add_argument("--overlap", type=float, default=0.5)
    s.add_argument("--seed", type=int, default=13)
    s.add_argument("--out", default="data")
    s.set_defaults(fn=_generate)
    s = sub.add_parser("encode")
    s.add_argument("--input", required=True)
    s.add_argument("--secret-file", required=True)
    s.add_argument("--scheme", default="clk", choices=["clk", "fbf", "clk-blip", "clk-bad", "clk-salt", "exact-hash"])
    s.add_argument("--length", type=int, default=1024)
    s.add_argument("--blip-p", type=float, default=0.0)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_encode)
    s = sub.add_parser("link")
    s.add_argument("--a", required=True)
    s.add_argument("--b", required=True)
    s.add_argument("--out", default="links.json")
    s.add_argument("--truth")
    s.set_defaults(fn=_link)
    s = sub.add_parser("bench")
    s.add_argument("--n", type=int, default=10000)
    s.add_argument("--scale-n", type=int, default=40000)
    s.add_argument("--out", default="reports/bench.json")
    s.add_argument("--skip-spark", action="store_true")
    s.set_defaults(fn=_bench)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8100)
    s.set_defaults(fn=_serve)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
