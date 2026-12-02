"""Reproduce ProteinSolver Figure 2B one-shot recovery using a named Parquet shard."""
import argparse
import importlib.util
from pathlib import Path

import torch


# Published ProteinSolver amino-acid token order (20 standard amino acids + mask index 20).
PAPER_AA = "GVALICMFWPDESTYQNKRH"
PAPER_MASK = len(PAPER_AA)
COLUMNS = ["sequence", "residue_idx_1_corrected", "residue_idx_2_corrected", "distances"]


def reference_graph(row, length):
    # Each input pair occurs in one direction. The authors coalesce both
    # directions before appending signed sequence separation as a feature.
    i = torch.tensor(row["residue_idx_1_corrected"], dtype=torch.long)
    j = torch.tensor(row["residue_idx_2_corrected"], dtype=torch.long)
    distances = torch.tensor(row["distances"], dtype=torch.float32)
    if i.shape != j.shape or i.shape != distances.shape:
        raise ValueError("contact indices and distances must have the same length")
    if ((i < 0) | (j < 0) | (i >= length) | (j >= length)).any() or not distances.isfinite().all():
        raise ValueError("invalid contact index or distance in the input shard")
    keep = i != j
    i, j, distances = i[keep], j[keep], distances[keep]
    ij = torch.stack((torch.cat((i, j)), torch.cat((j, i))))
    contacts = torch.sparse_coo_tensor(
        ij, distances.repeat(2), (length, length), check_invariants=True
    ).coalesce()
    edges = contacts.indices()
    features = torch.stack(((contacts.values() - 6) / 12, (edges[1] - edges[0]) / 68.1319), dim=1)
    return edges, features


def load_paper_model(model_file, checkpoint):
    """Load the authors' trusted experiment definition and pretrained weights."""
    spec = importlib.util.spec_from_file_location("paper_model", model_file)
    if spec is None or spec.loader is None:
        raise ValueError("Expected a Python module defining the authors' network.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Net(x_input_size=21, adj_input_size=2, hidden_size=128, output_size=20)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", type=Path, required=True, help="Trusted experiment module defining Net")
    parser.add_argument("--ckpt", type=Path, required=True, help="Published ProteinSolver state dict")
    parser.add_argument("--parquet", type=Path, required=True, help="A single validation or test shard")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    import pyarrow.parquet as pq
    torch.set_num_threads(args.threads)

    model = load_paper_model(args.model_file, args.ckpt)

    shard = pq.ParquetFile(args.parquet)
    print(f"Evaluating {args.ckpt.name} on {args.parquet} ({shard.metadata.num_rows} rows)", flush=True)
    recovery_sum = 0.0
    used = skipped = total_correct = total_residues = 0
    with torch.inference_mode():
        for batch in shard.iter_batches(batch_size=32, columns=COLUMNS):
            for row in batch.to_pylist():
                sequence = row["sequence"].replace("-", "")
                if not sequence or any(aa not in PAPER_AA for aa in sequence):
                    skipped += 1
                    continue
                edges, features = reference_graph(row, len(sequence))
                masked = torch.full((len(sequence),), PAPER_MASK, dtype=torch.long)
                prediction = model(masked, edges, features).argmax(-1)
                target = torch.tensor([PAPER_AA.index(aa) for aa in sequence])
                correct = (prediction == target).sum().item()
                recovery_sum += correct / len(sequence)
                total_correct += correct
                total_residues += len(sequence)
                used += 1
    if not used:
        raise ValueError("the shard contains no evaluable sequences")
    print(f"{used} sequences scored, {skipped} excluded for empty or nonstandard sequences")
    print(f"mean per sequence {recovery_sum / used:.4%}")
    print(f"residue-weighted {total_correct / total_residues:.4%} ({total_correct}/{total_residues})")


if __name__ == "__main__":
    main()
