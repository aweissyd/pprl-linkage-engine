import base64

from fastapi.testclient import TestClient

from pprl.api import app
from pprl.data import generate
from pprl.encoding import Encoder, EncodingConfig

client = TestClient(app)


def _records(df, packed):
    return [{"id": r, "enc": base64.b64encode(x.tobytes()).decode()} for r, x in zip(df.rec_id, packed, strict=True)]


def test_end_to_end_each_party_sees_only_its_own_ids():
    d = generate(n_people=3000, n_a=500, n_b=500, overlap=0.5, seed=9)
    proj = client.post("/projects", json={"name": "trial-registry", "scheme": "clk"}).json()
    pid, tok = proj["project_id"], proj["party_tokens"]
    assert "secret" not in str(proj["public_parameters"]).lower()
    enc = Encoder(b"shared-between-hospitals-only!!!", EncodingConfig("clk"))
    for party, df in (("A", d.a), ("B", d.b)):
        r = client.put(f"/projects/{pid}/encodings", json={"records": _records(df, enc.encode(df))},
                       headers={"Authorization": f"Bearer {tok[party]}"})
        assert r.status_code == 200
    summary = client.post(f"/projects/{pid}/run", headers={"Authorization": f"Bearer {tok['A']}"}).json()
    assert summary["links"] > 200
    la = client.get(f"/projects/{pid}/links", headers={"Authorization": f"Bearer {tok['A']}"}).json()["links"]
    lb = client.get(f"/projects/{pid}/links", headers={"Authorization": f"Bearer {tok['B']}"}).json()["links"]
    assert set(la) <= set(d.a.rec_id) and set(lb) <= set(d.b.rec_id)  # own ids only
    by_link_a = {v: k for k, v in la.items()}
    correct = sum((by_link_a[lid], rb) in d.true_links for rb, lid in lb.items())
    assert correct / len(lb) > 0.95
    actions = [e["action"] for e in client.get(f"/projects/{pid}/audit", headers={"Authorization": f"Bearer {tok['B']}"}).json()]
    assert actions[:4] == ["create", "upload", "upload", "run"]


def test_auth_and_validation():
    proj = client.post("/projects", json={"name": "x", "scheme": "clk", "length": 512}).json()
    pid, tok = proj["project_id"], proj["party_tokens"]
    assert client.put(f"/projects/{pid}/encodings", json={"records": [{"id": "1", "enc": "AA=="}]},
                      headers={"Authorization": "Bearer nope"}).status_code == 401
    bad_len = client.put(f"/projects/{pid}/encodings", json={"records": [{"id": "1", "enc": base64.b64encode(b"\x00" * 10).decode()}]},
                         headers={"Authorization": f"Bearer {tok['A']}"})
    assert bad_len.status_code == 422
    assert client.post(f"/projects/{pid}/run", headers={"Authorization": f"Bearer {tok['A']}"}).status_code == 409
    assert client.post("/projects", json={"name": "y", "scheme": "rot13"}).status_code == 422
