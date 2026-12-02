"""Benchmark CPU latency, one-shot vs incremental decoding, site vs full mutation scoring, and multi-fold DMPfold2 RMSD."""
import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from biotite.structure import get_residue_starts
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr

from src.data.pdb_to_graph import RES3TO1, parse_chain
from src.eval.eval_paper_reference import PAPER_AA, PAPER_MASK, reference_graph
from src.generate.score import score_sequence
from src.serve.pretrained import load_reference, predict_reference, ranked_choices, selected_positions
from src.serve.structure_files import protein_atoms
from src.validate import metrics as M
from src.validate.ubiquitin_folds import DMPFOLD_COMMIT, WEIGHT_HASHES, aligned_rmsd


ROOT = Path(__file__).resolve().parents[2]
FOLDS = [
    ("1vii", "A", "Villin headpiece", "Mainly Alpha"),
    ("1crn", "A", "Crambin", "Alpha Beta"),
    ("1ubq", "A", "Ubiquitin", "Alpha Beta"),
    ("4z8j", "A", "Alanine racemase fragment", "Alpha Beta"),
    ("4unu", "A", "PDZ3 domain", "Mainly Beta"),
    ("1oc7", "A", "Immunoglobulin fold", "Alpha Beta"),
    ("1n5u", "A", "Serum albumin", "Mainly Alpha"),
]


def heavy_atom_graph(pdb_path: Path, chain_id: str = "A"):
    """Build the paper heavy-atom <= 12 A contact graph using Biotite + cKDTree."""
    atoms = protein_atoms(pdb_path.read_text(encoding="utf-8", errors="replace"))
    atoms = atoms[atoms.chain_id == chain_id]
    boundaries = get_residue_starts(atoms, add_exclusive_stop=True)
    residues, coords, owners = [], [], []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        group = atoms[start:end]
        letter = RES3TO1.get(str(group.res_name[0]).strip().upper())
        if not letter or not (group.atom_name == "CA").any():
            continue
        idx = len(residues)
        residues.append(letter)
        for pt in group.coord:
            owners.append(idx)
            coords.append(pt)
    seq = "".join(residues)
    coords_arr = np.asarray(coords, dtype=np.float64)
    owners_arr = np.asarray(owners, dtype=np.int64)
    pairs = cKDTree(coords_arr).query_pairs(12.0, output_type="ndarray")
    a, b = pairs[:, 0], pairs[:, 1]
    keep = owners_arr[a] != owners_arr[b]
    a, b = a[keep], b[keep]
    code = np.minimum(owners_arr[a], owners_arr[b]) * len(seq) + np.maximum(owners_arr[a], owners_arr[b])
    order = np.argsort(code)
    code, first = np.unique(code[order], return_index=True)
    dist = np.minimum.reduceat(np.linalg.norm(coords_arr[a] - coords_arr[b], axis=1)[order], first)
    row = {
        "residue_idx_1_corrected": code // len(seq),
        "residue_idx_2_corrected": code % len(seq),
        "distances": dist,
    }
    edges, features = reference_graph(row, len(seq))
    return {"sequence": seq, "edges": edges, "features": features}


def seq_metrics(model, graph, seq: str, compute_score: bool = True):
    native = graph["sequence"]
    sc = None
    if compute_score:
        labels = torch.tensor([PAPER_AA.index(a) for a in seq], dtype=torch.long)
        with torch.inference_mode():
            sc = score_sequence(model, labels, graph["edges"], graph["features"], "cpu")
    identity = 100.0 * sum(a == b for a, b in zip(seq, native)) / len(native)
    return {
        "seq": seq,
        "identity_pct": identity,
        "score": sc,
        "core_packing_r": M.core_packing_r(graph["edges"], len(native), seq),
        "charge_clashes": M.charge_clashes(graph["edges"], seq),
        "mean_kd": M.mean_kd(seq),
        "net_charge": M.net_charge(seq),
    }


@torch.inference_mode()
def decode_oneshot(model, graph, positions=None):
    native = graph["sequence"]
    n = len(native)
    sites = torch.tensor([p - 1 for p in positions], dtype=torch.long) if positions else torch.arange(n)
    labels = torch.tensor([PAPER_AA.index(a) for a in native], dtype=torch.long)
    labels[sites] = PAPER_MASK
    logits = model(labels, graph["edges"], graph["features"])
    probs = logits[sites, :len(PAPER_AA)].softmax(-1)
    pred_idx = probs.argmax(-1)
    seq_chars = list(native)
    for pos, idx in zip(sites.tolist(), pred_idx.tolist()):
        seq_chars[pos] = PAPER_AA[idx]
    mean_conf = float(probs[torch.arange(len(sites)), pred_idx].mean())
    return "".join(seq_chars), mean_conf


@torch.inference_mode()
def decode_incremental(model, graph):
    native = graph["sequence"]
    n = len(native)
    cur = torch.full((n,), PAPER_MASK, dtype=torch.long)
    confs = []
    for _ in range(n):
        logits = model(cur, graph["edges"], graph["features"])[:, :len(PAPER_AA)]
        probs = logits.softmax(-1)
        site_conf, site_aa = probs.max(-1)
        site_conf = site_conf.masked_fill(cur != PAPER_MASK, -1.0)
        best_site = int(site_conf.argmax())
        cur[best_site] = site_aa[best_site]
        confs.append(float(site_conf[best_site]))
    return "".join(PAPER_AA[i] for i in cur.tolist()), float(np.mean(confs))


def benchmark_folds(model, bundled_graphs):
    rows = []
    # Sanity verify Biotite contact builder matches bundled workspace.pt graphs exactly.
    for code in ("1vii", "1crn", "1ubq"):
        rebuilt = heavy_atom_graph(ROOT / f"data/raw/{code}.pdb", "A")
        assert rebuilt["sequence"] == bundled_graphs[code]["sequence"]
        torch.testing.assert_close(rebuilt["edges"], bundled_graphs[code]["edges"])
        torch.testing.assert_close(rebuilt["features"], bundled_graphs[code]["features"], atol=1e-5, rtol=1e-5)

    for code, chain, name, cath_cls in FOLDS:
        graph = bundled_graphs[code] if code in bundled_graphs else heavy_atom_graph(ROOT / f"data/raw/{code}.pdb", chain)
        n = len(graph["sequence"])
        edges, features = graph["edges"], graph["features"]
        masked = torch.full((n,), PAPER_MASK, dtype=torch.long)
        with torch.inference_mode():
            for _ in range(3):
                model(masked, edges, features)
            times = []
            for _ in range(15):
                t0 = time.perf_counter()
                model(masked, edges, features)
                times.append((time.perf_counter() - t0) * 1000.0)
        os_seq, os_conf = decode_oneshot(model, graph)
        os_stats = seq_metrics(model, graph, os_seq, compute_score=(n <= 150))
        wt_stats = seq_metrics(model, graph, graph["sequence"], compute_score=(n <= 150))

        entry = {
            "pdb": code.upper(),
            "name": name,
            "cath_class": cath_cls,
            "length": n,
            "directed_edges": int(edges.size(1)),
            "contact_pairs": int(edges.size(1) // 2),
            "oneshot_latency_ms_median": float(np.median(times)),
            "oneshot_latency_ms_mean": float(np.mean(times)),
            "wt": wt_stats,
            "oneshot": {**os_stats, "mean_confidence": os_conf},
        }
        if n <= 120:
            t0 = time.perf_counter()
            inc_seq, inc_conf = decode_incremental(model, graph)
            inc_ms = (time.perf_counter() - t0) * 1000.0
            inc_stats = seq_metrics(model, graph, inc_seq)
            entry["incremental"] = {**inc_stats, "mean_confidence": inc_conf, "latency_ms": inc_ms}
        print(f"[{code.upper()}] N={n} contacts={entry['contact_pairs']} "
              f"1shot={entry['oneshot_latency_ms_median']:.1f}ms id={os_stats['identity_pct']:.1f}%", flush=True)
        rows.append(entry)
    return rows


def benchmark_mutation_modes(model, bundled_graphs, n_muts=40):
    rng = random.Random(42)
    results = {}
    for code in ("1vii", "1crn", "1ubq"):
        graph = bundled_graphs[code]
        native = graph["sequence"]
        n = len(native)
        labels = torch.tensor([PAPER_AA.index(a) for a in native], dtype=torch.long)
        all_candidates = [
            (i, native[i], aa)
            for i in range(n)
            for aa in PAPER_AA
            if aa != native[i]
        ]
        sample = rng.sample(all_candidates, n_muts)

        t0 = time.perf_counter()
        site_scores = []
        with torch.inference_mode():
            for i, before, after in sample:
                x = labels.clone()
                x[i] = PAPER_MASK
                logits = model(x, graph["edges"], graph["features"])[i]
                site_scores.append(float(logits[PAPER_AA.index(after)] - logits[PAPER_AA.index(before)]))
        site_total_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        with torch.inference_mode():
            wt_score = score_sequence(model, labels, graph["edges"], graph["features"], "cpu")
            full_scores = []
            for i, before, after in sample:
                mut_labels = labels.clone()
                mut_labels[i] = PAPER_AA.index(after)
                full_scores.append(score_sequence(model, mut_labels, graph["edges"], graph["features"], "cpu") - wt_score)
        full_total_ms = (time.perf_counter() - t1) * 1000.0

        s_arr = np.asarray(site_scores)
        f_arr = np.asarray(full_scores)
        r_val, _ = pearsonr(s_arr, f_arr)
        rho_val, p_val = spearmanr(s_arr, f_arr)
        sign_agree = float(np.mean((s_arr >= 0) == (f_arr >= 0)) * 100.0)
        results[code.upper()] = {
            "length": n,
            "n_mutations": n_muts,
            "pearson_r": float(r_val),
            "spearman_rho": float(rho_val),
            "spearman_p": float(p_val),
            "sign_agreement_pct": sign_agree,
            "site_ms_per_mut": site_total_ms / n_muts,
            "full_ms_per_mut": full_total_ms / n_muts,
            "speedup": full_total_ms / site_total_ms,
            "site_scores": site_scores,
            "full_scores": full_scores,
        }
        print(f"[mut {code.upper()}] r={r_val:.3f} rho={rho_val:.3f} sign={sign_agree:.1f}% "
              f"site={site_total_ms/n_muts:.1f}ms vs full={full_total_ms/n_muts:.1f}ms ({full_total_ms/site_total_ms:.1f}x)", flush=True)
    return results


def benchmark_multifold_dmpfold(model, bundled_graphs, dmpfold_dir: Path):
    sys.path.insert(0, str(dmpfold_dir.resolve()))
    from dmpfold import aln_to_coords

    def symmetric_eigenvectors(matrix, eigenvectors):
        return torch.linalg.eigh(matrix, UPLO="U")

    specs = {
        "1vii": {"partial": "1,5-8,36"},
        "1crn": {"partial": "1,5-8,46"},
        "1ubq": {"partial": "1,5-8,76"},
    }
    saved_ubq = json.loads((ROOT / "src/serve/frontend/assets/validation/1ubq/report.json").read_text(encoding="utf-8"))

    out = {}
    with tempfile.TemporaryDirectory() as td, patch.object(torch, "symeig", symmetric_eigenvectors, create=True):
        query = Path(td) / "query.aln"
        for code, cfg in specs.items():
            pdb_path = ROOT / f"data/raw/{code}.pdb"
            native, target, _ = parse_chain(pdb_path, chain_id="A")
            graph = bundled_graphs[code]
            assert native == graph["sequence"]
            os_seq, _ = decode_oneshot(model, graph)
            inc_seq, _ = decode_incremental(model, graph)
            part_res = predict_reference(code, cfg["partial"], count=1)["designs"][0]["seq"]

            cases = [("oneshot", os_seq), ("incremental", inc_seq)]
            if code != "1ubq":
                cases = [("native", native), ("partial_6", part_res)] + cases

            fold_rows = []
            if code == "1ubq":
                for row in saved_ubq["results"]:
                    if row["label"] in ("native", "rank-1", "rank-4"):
                        fold_rows.append({
                            "label": row["label"],
                            "identity_pct": 100.0 * sum(a == b for a, b in zip(row["sequence"], native)) / len(native),
                            "ca_rmsd_angstrom": row["ca_rmsd_angstrom"],
                            "mean_folding_confidence": row["mean_folding_confidence"],
                            "source": "saved_1ubq_report",
                        })

            for label, seq in cases:
                torch.manual_seed(42)
                query.write_text(seq + "\n", encoding="ascii")
                coords, conf = aln_to_coords(str(query), device="cpu", iterations=10, minsteps=100)
                ca = coords[:, 1, :].numpy()
                rmsd = aligned_rmsd(ca, target)
                fold_rows.append({
                    "label": label,
                    "identity_pct": 100.0 * sum(a == b for a, b in zip(seq, native)) / len(native),
                    "ca_rmsd_angstrom": rmsd,
                    "mean_folding_confidence": float(conf.mean()),
                    "source": "dmpfold2_live_run",
                })
                print(f"[DMPfold2 {code.upper()} {label}] id={fold_rows[-1]['identity_pct']:.1f}% "
                      f"RMSD={rmsd:.3f} A conf={fold_rows[-1]['mean_folding_confidence']:.3f}", flush=True)
            out[code.upper()] = {"length": len(native), "partial_positions": cfg["partial"], "results": fold_rows}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dmpfold-dir", type=Path, default=ROOT / "tmp/folding/DMPfold2")
    parser.add_argument("--output", type=Path, default=ROOT / "data/validation/ieee-serving-benchmarks.json")
    args = parser.parse_args()

    torch.set_num_threads(2)
    model, bundled_graphs = load_reference()

    folds = benchmark_folds(model, bundled_graphs)
    mutations = benchmark_mutation_modes(model, bundled_graphs, n_muts=30)
    dmpfold = benchmark_multifold_dmpfold(model, bundled_graphs, args.dmpfold_dir)

    report = {
        "torch": str(torch.__version__),
        "cpu_threads": 2,
        "dmpfold_commit": DMPFOLD_COMMIT,
        "folds": folds,
        "mutation_mode_comparison": mutations,
        "multifold_dmpfold2": dmpfold,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
