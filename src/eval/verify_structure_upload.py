"""Exercise the structure-file demonstration through the same routes as the browser."""
from io import StringIO

import numpy as np
import torch
from biotite.structure.io import pdb, pdbx
from fastapi.testclient import TestClient

from src.serve.app import app
from src.serve.pretrained import DEMO_PDB


def cif_text(atoms):
    document = pdbx.CIFFile()
    pdbx.set_structure(document, atoms)
    stream = StringIO()
    document.write(stream)
    return stream.getvalue()


def main():
    torch.set_num_threads(2)
    client = TestClient(app)
    original = DEMO_PDB.read_bytes()
    info = client.post("/structure/inspect", content=original).json()
    assert info["reference"] == "1ubi" and len(info["trace"]) == 76
    run = client.post("/structure/design", content=original).json()
    expected = client.get("/pretrained/1ubi").json()["designs"][0]
    top = run["designs"][0]
    assert top["seq"] == expected["seq"] and np.isclose(top["mean_probability"], expected["mean_probability"])
    assert sum(a == b for a,b in zip(info["sequence"], top["seq"])) == 20
    print("1UBI native recovery 20/76. Contact pairs:", run["contact_pairs"])

    assert run["model"] == "pretrained"
    assert client.post("/structure/design?model=unsupported", content=original).status_code == 422

    atoms = pdb.PDBFile.read(DEMO_PDB).get_structure(model=1)
    atoms.chain_id[:] = "X"
    atoms.coord[:] = atoms.coord[:, (1, 2, 0)] + [2, 4, 6]
    converted = cif_text(atoms)
    assert client.post("/structure/inspect?chain=X", content=converted).json()["reference"] == "1ubi"
    # A small uniform expansion changes contacts, while remaining in the ubiquitin demonstration.
    atoms.coord[:] *= 1.005
    changed = cif_text(atoms)
    altered = client.post("/structure/design?chain=X", content=changed).json()
    assert altered["chain"] == "X" and altered["coordinate_source"] == "uploaded"
    assert altered["contact_pairs"] != run["contact_pairs"]
    ranked = client.post("/structure/design?chain=X&positions=1,5-8,76&count=5", content=changed).json()
    assert len({row["seq"] for row in ranked["designs"]}) == 5
    assert ranked["fixed_count"] == 70
    for row in ranked["designs"]:
        assert all(a == b for i, (a,b) in enumerate(zip(row["seq"], info["sequence"]), 1)
                   if i not in ranked["redesign_positions"])
    print("Uploaded conformer contact pairs:", altered["contact_pairs"], "· 70 fixed residues preserved.")
    different = cif_text(atoms[:32])
    assert client.post("/structure/inspect", content=different).json()["reference"] is None
    assert client.post("/structure/design", content=different).status_code == 400
    assert client.post("/structure/inspect?chain=B", content=original).status_code == 400
    assert client.post("/structure/inspect", content=b"not a structure").status_code == 400
    print("PDB, mmCIF, chain selection, coordinate-dependent inference and input validation passed.")


if __name__ == "__main__":
    main()
