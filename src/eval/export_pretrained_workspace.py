"""Package the verified reference network and the four workspace graphs."""
import argparse
import gzip
import hashlib
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import protein_letters_3to1
from scipy.spatial import cKDTree

from src.eval.eval_paper_reference import PAPER_MASK, load_paper_model, reference_graph
from src.serve.pretrained import BUNDLE, REFERENCES, WEIGHTS_SHA, reference_file


def chain_contacts(path, chain):
    """Extract the observed sequence and minimum heavy-atom distances (<= 12 A) for one chain."""
    residues, coords, owners = [], [], []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        model = PDBParser(QUIET=True).get_structure(path.stem, source)[0]
    if chain not in model:
        return None
    for residue in model[chain]:
        name = residue.resname
        letter = "M" if name == "MSE" else protein_letters_3to1.get(name)
        if not letter or "CA" not in residue:
            continue
        for atom in residue:
            if atom.element not in ("H", "D"):
                owners.append(len(residues))
                coords.append(atom.coord)
        residues.append(letter)
    seq = "".join(residues)
    coords_arr, owners_arr = np.asarray(coords), np.asarray(owners)
    a, b = cKDTree(coords_arr).query_pairs(12, output_type="ndarray").T
    keep = owners_arr[a] != owners_arr[b]
    a, b = a[keep], b[keep]
    code = np.minimum(owners_arr[a], owners_arr[b]) * len(seq) + np.maximum(owners_arr[a], owners_arr[b])
    order = np.argsort(code)
    code, first = np.unique(code[order], return_index=True)
    distance = np.minimum.reduceat(np.linalg.norm(coords_arr[a] - coords_arr[b], axis=1)[order], first)
    return seq, {
        "residue_idx_1_corrected": code // len(seq),
        "residue_idx_2_corrected": code % len(seq),
        "distances": distance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", required=True, type=Path, help="Trusted authors' Net definition")
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    if hashlib.sha256(args.ckpt.read_bytes()).hexdigest() != WEIGHTS_SHA:
        parser.error("The weights differ from the verified published checkpoint.")
    torch.set_num_threads(2)
    model = load_paper_model(args.model_file, args.ckpt)
    graphs = {}
    compiled = None
    with torch.no_grad():
        for pdb in REFERENCES:
            path = reference_file(pdb, args.raw_dir)
            seq, pairs = chain_contacts(path, "A")
            edges, features = reference_graph(pairs, len(seq))
            inputs = (torch.full((len(seq),), PAPER_MASK), edges, features)
            if compiled is None:
                compiled = torch.jit.freeze(torch.jit.trace(model, inputs).eval())
            expected, actual = model(*inputs), compiled(*inputs)
            torch.testing.assert_close(actual, expected)
            assert torch.equal(actual.argmax(-1), expected.argmax(-1))
            graphs[pdb] = {
                "sequence": seq,
                "edges": edges,
                "features": features,
                "pdb_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    stream = io.BytesIO()
    torch.jit.save(compiled, stream)
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=BUNDLE.parent, delete=False) as temp:
        name = Path(temp.name)
    try:
        torch.save({"model": stream.getvalue(), "graphs": graphs, "source_sha256": WEIGHTS_SHA}, name)
        os.replace(name, BUNDLE)
    finally:
        name.unlink(missing_ok=True)
    print(BUNDLE)


if __name__ == "__main__":
    main()
