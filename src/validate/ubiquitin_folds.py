"""Fold the five ranked ubiquitin examples and their native control on CPU."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from src.data.pdb_to_graph import parse_chain
from src.serve.pretrained import WEIGHTS_SHA, load_reference, predict_reference


ROOT = Path(__file__).resolve().parents[2]
DMPFOLD_COMMIT = "442049be01b7814f4e97b680128601c89f7770b0"
WEIGHT_HASHES = (
    "d90d87fc4f3fd05f8357cdceff4359deb77de8a212033ce406c30e02dfb8eff1",
    "a4e4763a97113281b59ebc0ff5868f2bb2d48d5379d36027a79a7380333aee47",
)


def aligned_rmsd(prediction, target):
    """Fit corresponding C-alpha atoms by translation and a proper rotation."""
    if prediction.shape != target.shape or not np.isfinite([prediction, target]).all():
        raise ValueError("Every target position must have one finite predicted C-alpha.")
    moving = prediction.astype(np.float64) - prediction.mean(axis=0, dtype=np.float64)
    fixed = target.astype(np.float64) - target.mean(axis=0, dtype=np.float64)
    u, _, vt = np.linalg.svd(moving.T @ fixed)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    residual = moving @ u @ vt - fixed
    return float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def run(checkout, output):
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if commit != DMPFOLD_COMMIT:
        raise ValueError(f"Use the DMPfold2 checkout at {DMPFOLD_COMMIT}.")
    for part, expected in enumerate(WEIGHT_HASHES, 1):
        weight = checkout / "dmpfold/trained_model" / f"FINAL_fullmap_e2e_model_part{part}.pt"
        if hashlib.sha256(weight.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected DMPfold2 weights in {weight.name}.")
    sys.path.insert(0, str(checkout.resolve()))
    from dmpfold import aln_to_coords

    torch.set_num_threads(4)
    torch.manual_seed(42)
    pdb_file = ROOT / "data/raw/1ubq.pdb"
    native, target, chain = parse_chain(pdb_file, chain_id="A")
    pdb_hash = hashlib.sha256(pdb_file.read_bytes()).hexdigest()
    graph = load_reference()[1]["1ubq"]
    if pdb_hash != graph["pdb_sha256"] or graph["sequence"] != native:
        raise ValueError("Experimental target differs from the bundled ubiquitin graph.")
    batch = predict_reference("1ubq", "1,5-8,76", count=5)
    sequences = {"native": native}
    sequences.update({f"rank-{item['rank']}": item["seq"] for item in batch["designs"]})
    report = {
        "pdb": "1ubq", "chain": chain, "target_sha256": pdb_hash, "design_weights_sha256": WEIGHTS_SHA,
        "positions": batch["redesign_positions"], "target_length": len(target),
        "predictor": "DMPfold2", "commit": commit, "weight_sha256": WEIGHT_HASHES,
        "inputs": "one sequence per run, no homologs or template",
        "iterations": 10, "minimization_steps": 100, "seed": 42, "cpu_threads": 4,
        "torch": str(torch.__version__), "numpy": np.__version__, "results": [],
    }
    coordinates = {}
    # The authors use symeig(eigenvectors=True), whose default reads the upper triangle.
    def symmetric_eigenvectors(matrix, eigenvectors):
        if not eigenvectors:
            raise ValueError("Expected the DMPfold2 eigenvector calculation.")
        return torch.linalg.eigh(matrix, UPLO="U")

    with TemporaryDirectory() as temp, patch.object(torch, "symeig", symmetric_eigenvectors, create=True):
        query = Path(temp) / "query.aln"
        for label, sequence in sequences.items():
            query.write_text(sequence + "\n", encoding="ascii")
            coords, confidence = aln_to_coords(str(query), device="cpu", iterations=10, minsteps=100)
            ca = coords[:, 1, :].numpy()
            confidence = confidence.numpy()
            if confidence.shape != (len(target),) or not np.all((0 <= confidence) & (confidence <= 1)):
                raise ValueError("Invalid per-residue DMPfold2 confidence.")
            rmsd = aligned_rmsd(ca, target)
            report["results"].append({
                "label": label, "sequence": sequence, "aligned_residues": len(ca),
                "ca_rmsd_angstrom": rmsd, "mean_folding_confidence": float(confidence.mean()),
            })
            coordinates[label] = ca
            coordinates[label + "_confidence"] = confidence
            print(f"{label:7s}  {rmsd:.2f} A  {len(ca)}/{len(target)} residues", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "predictions.npz", **coordinates)
    report["coordinates_sha256"] = hashlib.sha256((output / "predictions.npz").read_bytes()).hexdigest()
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dmpfold-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "src/serve/frontend/assets/validation/1ubq")
    args = parser.parse_args()
    run(args.dmpfold_dir, args.output)
