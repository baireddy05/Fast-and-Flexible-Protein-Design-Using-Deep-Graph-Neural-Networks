"""Recalculate the numbers shown in the presentation from the saved evidence."""
import hashlib
import json
from math import isclose

import numpy as np
import torch

from src.data.pdb_to_graph import parse_chain
from src.serve.pretrained import ROOT, WEIGHTS_SHA, predict_reference
from src.validate.ubiquitin_folds import aligned_rmsd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2)
    frontend = ROOT / "src/serve/frontend"
    cohort = json.loads((ROOT / "data/validation/ieee-cohort-breakdown.json").read_text(encoding="utf-8"))
    val_overall = cohort["validation"]["overall"]
    val_ref = val_overall["metrics"]["reference"]
    n_proteins = val_overall["n_proteins"]
    recovery = val_ref["mean_per_sequence"]
    correct = val_ref["correct"]
    residues = val_overall["total_residues"]
    for name in ("index.html", "evidence.html"):
        page = (frontend / name).read_text(encoding="utf-8")
        assert f"{recovery:.2%}" in page and f"{n_proteins:,} validation proteins" in page
    assert digest(ROOT / "docs/ProteinSolver-source.txt") == cohort["reference_code_sha256"]
    print(f"Recovery: {recovery:.2%} mean across {n_proteins:,} proteins. Pooled: {correct:,}/{residues:,}.")

    folder = frontend / "assets/validation/1ubq"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    target = ROOT / "data/raw/1ubq.pdb"
    assert digest(target) == report["target_sha256"]
    assert WEIGHTS_SHA == cohort["weights_sha256"] == report["design_weights_sha256"]
    assert digest(folder / "predictions.npz") == report["coordinates_sha256"]
    native, coordinates, _ = parse_chain(target, chain_id="A")
    sites = ",".join(map(str, report["positions"]))
    designs = predict_reference("1ubq", sites, count=5)["designs"]
    sequences = {"native": native, **{f"rank-{d['rank']}": d["seq"] for d in designs}}
    assert [row["label"] for row in report["results"]] == list(sequences)
    with np.load(folder / "predictions.npz", allow_pickle=False) as predictions:
        for row in report["results"]:
            label = row["label"]
            assert row["sequence"] == sequences[label]
            assert row["aligned_residues"] == len(coordinates) == report["target_length"]
            rmsd = aligned_rmsd(predictions[label], coordinates)
            assert isclose(rmsd, row["ca_rmsd_angstrom"], abs_tol=1e-5)
            assert isclose(float(predictions[label + "_confidence"].mean()), row["mean_folding_confidence"], abs_tol=1e-5)
            print(f"{label}: {rmsd:.2f} angstroms across {len(coordinates)} C-alpha atoms")


if __name__ == "__main__":
    main()
