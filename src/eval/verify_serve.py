"""Exercise the published model through the same API routes as the workspace."""
import hashlib
from fastapi.testclient import TestClient
from src.serve.app import app

c = TestClient(app)
h = c.get("/health").json()
print("health:", h)
assert h["status"] == "ok" and h["model"] == "ProteinSolver"
w = c.get("/wt", params={"pdb": "1ubq"}).json()
assert w["len"] == 76
scored = c.post("/score", json={"pdb": "1ubq", "seq": w["seq"]}).json()
assert scored["model"] == "pretrained" and scored["id_to_wt"] == 100 and scored["score"] == w["score"]
mutant = "A" + w["seq"][1:]
mut_score = c.post("/score", json={"pdb": "1ubq", "seq": mutant}).json()["score"]
full = c.post("/mutate", json={"pdb": "1ubq", "muts": ["M1A"], "mode": "full"}).json()
assert abs(full["dscores"]["M1A"] - (mut_score - w["score"])) < 1e-6
site = c.post("/mutate", json={"muts": ["M1A", "M1M"]}).json()
assert site["model"] == "pretrained" and site["dscores"]["M1M"] == 0
assert c.post("/score", json={"seq": "X"}).status_code == 400
assert c.get("/wt", params={"pdb": "unknown"}).status_code == 404
assert c.post("/generate", json={"pdb": "1ubi", "num": 2}).json() == c.get("/pretrained/1ubi?count=2").json()
print("Published model scoring, substitutions, and generation passed.")

if h["pretrained_examples_ready"]:
    # Reference Net, independently constructed minimum-distance graphs, chain A.
    reference_digests = {
        "1ubq": "b6de3a6b9828101f5bcab15176ea8d3d31a91339b352ea0da7460d999bb2e563",
        "1crn": "2e8136de5c3161e2665ff5331c38fd430bd57ad6d2a58d04e41a5894f24c4a47",
        "1vii": "1ec086963d64f63a0451c255bffc0c700c13aded1b7beac04a20e5feac561cdd",
    }
    for pdb, expected in reference_digests.items():
        result = c.get(f"/pretrained/{pdb}")
        result.raise_for_status()
        sequence = result.json()["designs"][0]["seq"]
        assert hashlib.sha256(sequence.encode()).hexdigest() == expected, pdb
    print("All three pretrained examples match the reference.")

    native = c.get("/wt", params={"pdb": "1ubq"}).json()["seq"]
    selected = c.get("/pretrained/1ubq", params={"positions": "1, 5-8, 8, 76"}).json()
    sites = selected["redesign_positions"]
    assert sites == [1, 5, 6, 7, 8, 76] and selected["fixed_count"] == 70
    design = selected["designs"][0]
    assert len(design["seq"]) == len(native)
    assert all(letter == native[i-1] for i, letter in enumerate(design["seq"], 1) if i not in sites)
    matches = sum(design["seq"][i-1] == native[i-1] for i in sites)
    assert design["selected_identity"] == 100 * matches / len(sites)
    for invalid in ("", "0", "77", "8-5", "1,,3"):
        assert c.get("/pretrained/1ubq", params={"positions": invalid}).status_code == 400
    print(f"All 70 fixed ubiquitin positions preserved; {matches}/6 selected positions matched.")

    ranked = c.get("/pretrained/1ubq", params={"positions": "1, 5-8, 76", "count": 5}).json()["designs"]
    assert len({d["seq"] for d in ranked}) == 5
    assert [d["rank"] for d in ranked] == list(range(1, 6))
    assert ranked == sorted(ranked, key=lambda d: (-d["mean_probability"], -d["selected_identity"], d["seq"]))
    assert ranked[0] == design
    for d in ranked:
        assert all(letter == native[i-1] for i, letter in enumerate(d["seq"], 1) if i not in sites)
    for invalid_count in (0, 6):
        assert c.get("/pretrained/1ubq", params={"count": invalid_count}).status_code == 422
    print("Five distinct ranked candidates preserved all fixed positions.")
