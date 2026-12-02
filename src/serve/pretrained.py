"""Published ProteinSolver inference for the workspace reference structures."""
import io
import re
from functools import lru_cache
from pathlib import Path

import torch

from src.eval.eval_paper_reference import PAPER_AA, PAPER_MASK


REFERENCES = ("1ubq", "1crn", "1vii", "1ubi")
DEMO_PDB = Path(__file__).with_name("frontend") / "assets/1ubi.pdb"


def reference_file(pdb, raw_dir):
    return DEMO_PDB if pdb == "1ubi" else Path(raw_dir) / f"{pdb}.pdb"


WEIGHTS_SHA = "1e8272f05ec19041394568c949bbdbf012ee72c1595be7157c4bb0324d0b5727"
BUNDLE = Path(__file__).resolve().parents[2] / "checkpoints/pretrained/workspace.pt"
ROOT = Path(__file__).resolve().parents[2]


class ModelUnavailable(RuntimeError):
    """The installed inference bundle could not be loaded."""


@lru_cache(maxsize=1)
def load_reference():
    import pickle
    try:
        artifact = torch.load(BUNDLE, map_location="cpu", weights_only=True)
        if artifact["source_sha256"] != WEIGHTS_SHA or set(artifact["graphs"]) != set(REFERENCES):
            raise ValueError("Unexpected model bundle metadata.")
        model = torch.jit.load(io.BytesIO(artifact["model"]), map_location="cpu").eval()
    except (OSError, EOFError, ValueError, KeyError, TypeError, RuntimeError, pickle.UnpicklingError) as exc:
        raise ModelUnavailable("The published model bundle is unavailable.") from exc
    return model, artifact["graphs"]


def selected_positions(expression, length):
    """Return unique one-based indices in the displayed chain sequence."""
    if expression is None:
        return list(range(1, length + 1))
    positions = set()
    for part in expression.split(","):
        match = re.fullmatch(r"([0-9]{1,3})(?:\s*-\s*([0-9]{1,3}))?", part.strip())
        if not match:
            raise ValueError("Enter sequence positions separated by commas, for example 1, 5-8.")
        first = int(match[1])
        last = int(match[2] or match[1])
        if not 1 <= first <= last <= length:
            raise ValueError(f"Use positions from 1 to {length} and increasing ranges.")
        positions.update(range(first, last + 1))
    return sorted(positions)


def ranked_choices(probabilities, native_letters, count, alphabet=PAPER_AA):
    """Keep the best k prefixes under the additive, single-pass confidence score."""
    prefixes = [(0.0, 0, "")]
    for row, native_letter in zip(probabilities.tolist(), native_letters):
        extensions = [(total + probability, matches + (letter == native_letter), prefix + letter)
                      for total, matches, prefix in prefixes
                      for letter, probability in zip(alphabet, row)]
        # Every prefix sees the same remaining site probabilities, so a prefix
        # outside this top k cannot subsequently outrank all k retained prefixes.
        extensions.sort(key=lambda item: (-item[0], -item[1], item[2]))
        prefixes = extensions[:count]
    return prefixes


@torch.inference_mode()
def predict_reference(pdb, expression=None, count=1):
    model, graphs = load_reference()
    return _rank_designs(model, graphs[pdb], pdb, expression, count)


@torch.inference_mode()
def _rank_designs(model, graph, pdb, expression, count):
    alphabet = PAPER_AA
    native = graph["sequence"]
    positions = selected_positions(expression, len(native))
    sites = torch.tensor(positions) - 1
    labels = torch.tensor([alphabet.index(letter) for letter in native])
    labels[sites] = PAPER_MASK
    logits = model(labels, graph["edges"], graph["features"])
    probabilities = logits[sites, :len(alphabet)].softmax(-1)
    native_letters = [native[p - 1] for p in positions]
    designs = []
    for rank, (total, matches, letters) in enumerate(ranked_choices(probabilities, native_letters, count, alphabet), 1):
        sequence = list(native)
        for p, letter in zip(positions, letters):
            sequence[p - 1] = letter
        fixed = len(native) - len(positions)
        designs.append({"rank": rank, "seq": "".join(sequence), "mean_probability": total / len(positions),
                        "selected_identity": 100 * matches / len(positions),
                        "id_to_wt": 100 * (fixed + matches) / len(native)})
    return {"pdb": pdb, "chain": "A", "model": "pretrained", "mode": "oneshot",
            "redesign_positions": positions, "fixed_count": len(native) - len(positions),
            "designs": designs}
