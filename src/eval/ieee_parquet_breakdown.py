"""Compute CATH-class, length-bin, and Gene3D family-bootstrap breakdowns on published validation and test shards."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from src.eval.eval_paper_reference import COLUMNS, PAPER_AA, PAPER_MASK, load_paper_model, reference_graph


VALID_SHA = "082a87137ee3d058c7ca6af594d6b96129ee437106f7522712988b3d2343531e"
TEST_SHA = "807610f5f254c98001906ffe683c25a222e35844d05ccc7b4445c43d49e17529"
WEIGHTS_SHA = "1e8272f05ec19041394568c949bbdbf012ee72c1595be7157c4bb0324d0b5727"
AA_DISPLAY = "ACDEFGHIKLMNPQRSTVWY"

CATH_CLASSES = {
    "1": "Mainly Alpha",
    "2": "Mainly Beta",
    "3": "Alpha Beta",
    "4": "Few Secondary Structures",
    "6": "Special",
}


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cath_class(family: str) -> str:
    code = family.split(":")[1].split(".")[0] if ":" in family else "?"
    return CATH_CLASSES.get(code, "Other")


def length_bin(n: int) -> str:
    if n < 80:
        return "<80"
    if n < 150:
        return "80-149"
    if n < 250:
        return "150-249"
    return ">=250"


def family_bootstrap_ci(rows, metric_key: str, n_boot: int = 10000, seed: int = 42):
    """Cluster bootstrap over Gene3D superfamilies (95% percentile CI)."""
    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r["family"]].append(r[metric_key] / r["length"])
    fams = sorted(by_fam)
    fam_sums = np.array([sum(by_fam[f]) for f in fams], dtype=np.float64)
    fam_cnts = np.array([len(by_fam[f]) for f in fams], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(fams), size=(n_boot, len(fams)))
    means = fam_sums[idx].sum(axis=1) / fam_cnts[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(rows, model_keys):
    out = {
        "n_proteins": len(rows),
        "n_families": len({r["family"] for r in rows}),
        "total_residues": sum(r["length"] for r in rows),
        "metrics": {},
    }
    for key in model_keys:
        mean = sum(r[key] / r["length"] for r in rows) / len(rows)
        pooled = sum(r[key] for r in rows) / out["total_residues"]
        lo, hi = family_bootstrap_ci(rows, key)
        out["metrics"][key] = {
            "mean_per_sequence": mean,
            "pooled": pooled,
            "correct": sum(r[key] for r in rows),
            "ci95_low": lo,
            "ci95_high": hi,
        }
    return out


def stratified_summary(rows, model_keys):
    by_cath = defaultdict(list)
    by_len = defaultdict(list)
    for r in rows:
        by_cath[cath_class(r["family"])].append(r)
        by_len[length_bin(r["length"])].append(r)
    return {
        "overall": summarize(rows, model_keys),
        "by_cath_class": {
            k: summarize(by_cath[k], model_keys)
            for k in ("Mainly Alpha", "Mainly Beta", "Alpha Beta", "Few Secondary Structures")
            if k in by_cath
        },
        "by_length_bin": {
            k: summarize(by_len[k], model_keys)
            for k in ("<80", "80-149", "150-249", ">=250")
            if k in by_len
        },
    }


@torch.inference_mode()
def evaluate_shard(parquet_path: Path, ref_model, label: str):
    paper_to_display = torch.tensor([AA_DISPLAY.index(a) for a in PAPER_AA], dtype=torch.long)
    histograms = {k: torch.zeros(len(AA_DISPLAY), dtype=torch.long) for k in ("reference", "native")}
    rows = []
    skipped = 0
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=32, columns=COLUMNS + ["uniparc_id", "database_id"]):
        for raw in batch.to_pylist():
            seq = (raw["sequence"] or "").replace("-", "")
            if not seq or any(aa not in PAPER_AA for aa in seq):
                skipped += 1
                continue
            edges, features = reference_graph(raw, len(seq))
            target_display = torch.tensor([AA_DISPLAY.index(aa) for aa in seq], dtype=torch.long)
            masked = torch.full((len(seq),), PAPER_MASK, dtype=torch.long)
            ref_pred = paper_to_display[ref_model(masked, edges, features).argmax(-1)]
            histograms["reference"] += torch.bincount(ref_pred, minlength=len(AA_DISPLAY))
            histograms["native"] += torch.bincount(target_display, minlength=len(AA_DISPLAY))
            rows.append({
                "id": raw["uniparc_id"],
                "family": raw["database_id"],
                "length": len(seq),
                "reference": int((ref_pred == target_display).sum()),
                "always_l": seq.count("L"),
            })
            if len(rows) % 350 == 0:
                print(f"{label} shard scored {len(rows)} rows...", flush=True)
    return rows, skipped, {k: dict(zip(AA_DISPLAY, v.tolist())) for k, v in histograms.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--model-file", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/validation/ieee-cohort-breakdown.json"))
    args = parser.parse_args()

    torch.set_num_threads(4)
    assert sha256(args.validation) == VALID_SHA
    assert sha256(args.test) == TEST_SHA
    assert sha256(args.ckpt) == WEIGHTS_SHA

    ref_model = load_paper_model(args.model_file, args.ckpt)
    val_rows, val_skipped, val_hist = evaluate_shard(args.validation, ref_model, "Validation")
    test_rows, test_skipped, test_hist = evaluate_shard(args.test, ref_model, "Test")

    report = {
        "validation_sha256": VALID_SHA,
        "test_sha256": TEST_SHA,
        "weights_sha256": WEIGHTS_SHA,
        "reference_code_sha256": sha256(args.model_file),
        "validation_excluded": val_skipped,
        "test_excluded": test_skipped,
        "validation": stratified_summary(val_rows, ("reference", "always_l")),
        "test": stratified_summary(test_rows, ("reference", "always_l")),
        "validation_histograms": val_hist,
        "test_histograms": test_hist,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    print("Validation overall:", {k: round(v["mean_per_sequence"] * 100, 4) for k, v in report["validation"]["overall"]["metrics"].items()})
    print("Test overall:", {k: round(v["mean_per_sequence"] * 100, 4) for k, v in report["test"]["overall"]["metrics"].items()})


if __name__ == "__main__":
    main()
